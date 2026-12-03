"""
b1_nbfnet.py -- block 1, X6: a path-based model (NBFNet, Zhu et al. 2021) under the E1 protocol.

The models of the thesis compute one embedding per node and score a triple with the DistMult decoder, so the
representation of a protein does not depend on which drug is asked about. NBFNet computes, for a query
(drug, DTI, ?), a representation of every node CONDITIONED ON THAT DRUG, by a generalised Bellman-Ford over
the typed graph: h^0_v = q if v is the drug else 0; h^t_v = LN(W [sum_r sum_{u -r-> v} h^{t-1}_u * w_r ; h^0_v])
-> ReLU, + h^{t-1}_v (shortcut); score(v) = MLP([h^T_v, q]). Messages are relational paths from the drug,
which is what the phase-A diagnostics point at (relatives confused by smoothing, A3; information several hops
away, A4) and what the thesis Discussion proposes as the 'distance' hypothesis. NBFNet uses no node embedding,
so it is fully inductive.

Same protocol as E1 wherever the model allows it, from the v1 code (train_and_eval.py, unchanged):
  data/split  train_and_eval.get_dataset with the E1 flags and split_seed 42 (same entity ids, same split);
              --split_file supported through b1_split.py;
  supervision train_and_eval.SupervisionSampler (disjoint supervision 0.3, reshuffled every epoch): the
              supervision edges are removed from the propagation graph of that epoch;
  negatives   train_and_eval.negative_sampling_filtered (type-constrained, filtered) for the AUROC/AUPRC
              negatives of val/test (seeds data_seed+1000 / +2000, as the v1 loop); for training, per positive
              and per direction, K = train_negative_rate negatives drawn from the same type pools, filtered;
  loss        v1: focal loss (alpha, gamma) on the positives (mean) + focal loss on the negatives weighted by
              softmax(alpha_adv * p) over the batch;
  selection   validation M = 0.2 AUROC + 0.4 AUPRC + 0.4 MRR, checkpoint at its best, early stopping;
  ranking     type-constrained pools (the heads / tails of the target relation), every known positive filtered,
              rank = #candidates with score >= the true score (ties against), MRR over both directions; a
              head-direction query is the inverse relation from the tail.
Deviations (declared in PREREG_X6.json): the optimiser and its settings are NBFNet's (Adam, lr 5e-3, no weight
decay, no L2 term), the budget is in epochs over the supervision edges (NBFNet converges in tens of epochs),
both directions are trained for every positive.

Resume: after every epoch the full loop state goes to <run_dir>/nbfnet_resume.pt (removed when the run ends); a
requeued job (node failure) continues from it and reproduces the uninterrupted run.
Output: <out_dir>/<run_name>/nbfnet_params.json, nbfnet_metrics.json (v1 format), nbfnet_run0.pt (git-ignored),
ranks/test_ranks_<TASK>_run0.csv (v1 rank-dump format: head, tail, rank_tail, rank_head, rr_mean, ...).
Usage (from the repository root, PYTHONHASHSEED=0):
    python experiments/block1/b1_nbfnet.py --tsv dataset/PKT_subgraphs/pkt_taskA_dti.tsv.zip --task DTI \
        --train_negative_rate 10 --seed_offset 0 --out_dir experiments/block1/results/X6_v1/runs --run_name dti_nbfnet_s00
"""
import argparse
import datetime
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)
RESULTS_ROOT = os.path.join("experiments", "block1", "results")


# ---------------------------------------------------------------------------------------------
# deterministic per-relation sum aggregation with precomputed segments
# ---------------------------------------------------------------------------------------------
class _Plan:
    """out[dst] += x[src] over the edges of one relation; segments sorted once per graph."""

    def __init__(self, src, dst, n):
        from src.deterministic_ops import _segments
        self.src, self.dst, self.n = src, dst, n
        self.perm_d, self.len_d = _segments(dst, n)
        self.perm_s, self.len_s = _segments(src, n)
        self.src_sorted = src[self.perm_d]
        self.dst_sorted = dst[self.perm_s]


class _SegSum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, plan):
        from src.deterministic_ops import _segment_sum
        ctx.plan = plan
        return _segment_sum(x.index_select(0, plan.src_sorted), plan.len_d)

    @staticmethod
    def backward(ctx, g):
        from src.deterministic_ops import _segment_sum
        p = ctx.plan
        return _segment_sum(g.index_select(0, p.dst_sorted), p.len_s), None


def build_plans(index, num_relations, n):
    """index: (E, 3) head, rel, tail; messages flow head -> tail along every (typed, directed) edge."""
    plans = []
    for r in range(num_relations):
        e = index[index[:, 1] == r]
        plans.append(_Plan(e[:, 0].contiguous(), e[:, 2].contiguous(), n) if e.size(0) else None)
    return plans


class NBFNet(nn.Module):
    def __init__(self, num_relations, dim=32, layers=6):
        super().__init__()
        self.dim, self.layers, self.R = dim, layers, num_relations
        self.query = nn.Embedding(2, dim)                         # 0: target relation, 1: its inverse
        self.rel = nn.ParameterList([nn.Parameter(torch.empty(2, num_relations, dim)) for _ in range(layers)])
        for p in self.rel:
            nn.init.normal_(p, 0.0, 1.0 / dim ** 0.5)
        self.lin = nn.ModuleList([nn.Linear(2 * dim, dim) for _ in range(layers)])
        self.norm = nn.ModuleList([nn.LayerNorm(dim) for _ in range(layers)])
        self.mlp = nn.Sequential(nn.Linear(2 * dim, 2 * dim), nn.ReLU(), nn.Linear(2 * dim, 1))

    def propagate(self, plans, n, sources, qdir):
        """Node states (n, B, d) for B queries (source node, direction)."""
        B, d = sources.numel(), self.dim
        q = self.query(qdir)                                       # (B, d)
        h0 = torch.zeros(n, B, d, device=q.device)
        h0[sources, torch.arange(B, device=q.device)] = q
        h = h0
        for t in range(self.layers):
            x = h.reshape(n, B * d)
            agg = torch.zeros(n, B * d, device=q.device)
            w = self.rel[t][qdir]                                  # (B, R, d)
            for r, plan in enumerate(self.plans_or(plans)):
                if plan is None:
                    continue
                agg = agg + _SegSum.apply(x * w[:, r, :].reshape(1, B * d), plan)
            z = torch.cat([agg.view(n, B, d), h0], dim=-1)
            h = torch.relu(self.norm[t](self.lin[t](z))) + h
        return h, q

    @staticmethod
    def plans_or(plans):
        return plans

    def score(self, h, q, cand):
        """cand: (B, C) node ids -> logits (B, C)."""
        B, C = cand.shape
        hv = h[cand, torch.arange(B, device=h.device)[:, None]]    # (B, C, d)
        return self.mlp(torch.cat([hv, q[:, None, :].expand(B, C, -1)], dim=-1)).squeeze(-1)

    def score_all(self, h, q, pool):
        """All candidates of `pool` for every query: (B, P)."""
        B = h.size(1)
        return self.score(h, q, pool[None, :].expand(B, -1))


# ---------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tsv", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--split_seed", type=int, default=42)
    ap.add_argument("--split_file", default=None)
    ap.add_argument("--validation_size", type=float, default=0.1)
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--seed_offset", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=6, help="epochs without improvement of validation M")
    ap.add_argument("--batch", type=int, default=4, help="positives per step (two queries each)")
    ap.add_argument("--eval_batch", type=int, default=32)
    ap.add_argument("--dim", type=int, default=32)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--train_negative_rate", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.25)
    ap.add_argument("--gamma", type=float, default=3.0)
    ap.add_argument("--alpha_adv", type=float, default=2.0)
    ap.add_argument("--disjoint_supervision", type=float, default=0.3)
    ap.add_argument("--max_steps_per_epoch", type=int, default=0, help="0 = all supervision edges")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--deterministic", action="store_true")
    ap.add_argument("--stop_after_epoch", type=int, default=0, help="test of the resume only: exit after this epoch")
    args = ap.parse_args()
    os.chdir(REPO)
    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit("[nbf] PYTHONHASHSEED=0 is required (entity ids as in E1)")
    out_dir = os.path.normpath(args.out_dir)
    if os.path.commonpath([os.path.abspath(out_dir), os.path.abspath(RESULTS_ROOT)]) != os.path.abspath(RESULTS_ROOT):
        sys.exit(f"[nbf] --out_dir must be inside {RESULTS_ROOT}/")
    run_dir = os.path.join(out_dir, args.run_name)
    if os.path.exists(os.path.join(run_dir, "nbfnet_metrics.json")):
        sys.exit(f"[nbf] {run_dir} already holds a finished run")
    os.makedirs(os.path.join(run_dir, "ranks"), exist_ok=True)
    if args.deterministic:
        os.environ["PKT_DETERMINISTIC"] = "1"
        from src.deterministic_ops import configure
        configure()

    import train_and_eval as tae
    from src.utils import set_seed
    if args.split_file:
        import b1_split
        b1_split.install(tae, args.split_file)
    dev = tae.device
    seed = tae.BASE_SEED + args.seed_offset
    data_seed = args.split_seed
    set_seed(seed)
    t0 = time.time()
    (in_ch, nodes_per_type, n, num_relations, train_t, train_index, feats, val_t, train_val_t, test_t,
     all_t, edge_index, ent2id, rel2id) = tae.get_dataset(args.tsv, args.task, args.validation_size, args.test_size,
                                                          True, data_seed, 1, 1.0)
    set_seed(seed)
    R = (num_relations - 1) // 2
    tgt = rel2id[args.task] if args.task in rel2id else int(torch.unique(train_t[:, 1])[0])
    inv = tgt + R
    print(f"[nbf] {args.run_name}: {n:,} nodes, {train_index.size(0):,} edges (with inverses and self loops), "
          f"{num_relations} relation ids, target {tgt} / inverse {inv}; train/val/test "
          f"{len(train_t)}/{len(val_t)}/{len(test_t)} ({time.time() - t0:.0f}s)", flush=True)

    train_index = train_index.to(dev)
    all_np = all_t.cpu().numpy()
    heads_pool = torch.unique(all_t[:, 0]).to(dev)
    tails_pool = torch.unique(all_t[:, 2]).to(dev)
    pos_tail, pos_head = {}, {}
    for h, _, t in all_np.tolist():
        pos_tail.setdefault(h, set()).add(t)
        pos_head.setdefault(t, set()).add(h)
    sampler = tae.SupervisionSampler(train_index, train_t, num_relations, args.disjoint_supervision, 1, seed)
    eval_plans = build_plans(train_index, num_relations, n)

    model = NBFNet(num_relations, args.dim, args.layers).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    rng = np.random.default_rng(seed)
    hp_np, tp_np = heads_pool.cpu().numpy(), tails_pool.cpu().numpy()

    def sample_neg(anchor, true_set, pool, k):
        out = []
        while len(out) < k:
            c = pool[rng.integers(0, len(pool), size=2 * k)]
            out += [int(x) for x in c if int(x) not in true_set][: k - len(out)]
        return out

    def loss_fn(pos_logits, neg_logits):
        from torch.nn.functional import binary_cross_entropy_with_logits as bce  # noqa: F401
        fp = tae.focal_loss(pos_logits, torch.ones_like(pos_logits), args.alpha, args.gamma, reduction="none")
        fn = tae.focal_loss(neg_logits, torch.zeros_like(neg_logits), args.alpha, args.gamma, reduction="none")
        w = torch.softmax(torch.sigmoid(neg_logits) * args.alpha_adv, dim=0)
        return fp.mean() + (w * fn).sum()

    @torch.no_grad()
    def scores_from(plans, anchors, qd, pool):
        """{anchor: score vector over pool} for the given direction."""
        out = {}
        for s in range(0, len(anchors), args.eval_batch):
            a = torch.tensor(anchors[s:s + args.eval_batch], device=dev)
            h, q = model.propagate(plans, n, a, torch.full_like(a, qd))
            sc = model.score_all(h, q, pool).float().cpu().numpy()
            for i, x in enumerate(a.tolist()):
                out[x] = sc[i]
        return out

    def ranks(trip, tail_scores, head_scores):
        tidx = {int(c): i for i, c in enumerate(tp_np)}
        hidx = {int(c): i for i, c in enumerate(hp_np)}
        rt, rh = [], []
        for h, _, t in trip.tolist():
            s = tail_scores[h].copy()
            tv = s[tidx[t]]
            for k in pos_tail.get(h, ()):
                if k != t and k in tidx:
                    s[tidx[k]] = -np.inf
            rt.append(int((s >= tv).sum()))
            s = head_scores[t].copy()
            hv = s[hidx[h]]
            for k in pos_head.get(t, ()):
                if k != h and k in hidx:
                    s[hidx[k]] = -np.inf
            rh.append(int((s >= hv).sum()))
        return np.array(rt), np.array(rh)

    def evaluate(trip, neg_seed):
        model.eval()
        trip = trip.cpu()
        ts = scores_from(eval_plans, sorted(set(trip[:, 0].tolist())), 0, tails_pool)
        hs = scores_from(eval_plans, sorted(set(trip[:, 2].tolist())), 1, heads_pool)
        rt, rh = ranks(trip, ts, hs)
        rr = np.r_[1.0 / rt, 1.0 / rh]
        negs, labels = tae.negative_sampling_filtered(trip, np.arange(n), 1, all_np, seed=neg_seed)
        negs, labels = negs.cpu().numpy(), labels.cpu().numpy()
        need = sorted(set(negs[:, 0].tolist()) - set(ts))
        ts.update(scores_from(eval_plans, need, 0, tails_pool))
        tidx = {int(c): i for i, c in enumerate(tp_np)}
        sc = np.array([ts[h][tidx[t]] if t in tidx else -1e9 for h, _, t in negs.tolist()])
        from sklearn.metrics import roc_auc_score, average_precision_score
        m = {"Auroc": float(roc_auc_score(labels, sc)), "Auprc": float(average_precision_score(labels, sc)),
             "MRR": float(rr.mean()), "Hits@1": float((np.r_[rt, rh] <= 1).mean()),
             "Hits@3": float((np.r_[rt, rh] <= 3).mean()), "Hits@10": float((np.r_[rt, rh] <= 10).mean())}
        return m, rt, rh

    best, best_epoch, bad, ckpt = -1.0, None, 0, os.path.join(run_dir, "nbfnet_run0.pt")
    # resume (node failures): the state after the last finished epoch, written atomically. Every source of
    # randomness of the loop is in it (negative-sampling generator, torch generators) or is a function of the
    # epoch (supervision sampler, step order), so a resumed run reproduces the uninterrupted one.
    resume_path, start_epoch, done_time = os.path.join(run_dir, "nbfnet_resume.pt"), 1, 0.0
    if os.path.exists(resume_path):
        st = torch.load(resume_path, map_location="cpu", weights_only=False)   # RNG states must stay CPU tensors
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        rng.bit_generator.state = st["rng"]
        torch.set_rng_state(st["torch_rng"].cpu())
        if st["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([t.cpu() for t in st["cuda_rng"]])
        best, best_epoch, bad, done_time = st["best"], st["best_epoch"], st["bad"], st["train_time"]
        start_epoch = st["epoch"] + 1
        print(f"[nbf] resumed after epoch {st['epoch']} (best M {best:.4f} at epoch {best_epoch}, bad {bad})", flush=True)
    t_start = time.time() - done_time
    for epoch in range(start_epoch, args.epochs + 1):
        if bad >= args.patience:
            break
        model.train()
        epoch_index, sup = sampler.sample(epoch)
        plans = build_plans(epoch_index.to(dev), num_relations, n)
        sup = sup.cpu().numpy()
        order = np.random.default_rng(seed * 1000 + epoch).permutation(len(sup))
        if args.max_steps_per_epoch:
            order = order[: args.max_steps_per_epoch * args.batch]
        tot, steps, te = 0.0, 0, time.time()
        for s in range(0, len(order), args.batch):
            P = sup[order[s:s + args.batch]]
            srcs = np.r_[P[:, 0], P[:, 2]]
            qd = np.r_[np.zeros(len(P), int), np.ones(len(P), int)]
            cands = []
            for (h, _, t) in P.tolist():
                cands.append([t] + sample_neg(h, pos_tail.get(h, ()), tp_np, args.train_negative_rate))
            for (h, _, t) in P.tolist():
                cands.append([h] + sample_neg(t, pos_head.get(t, ()), hp_np, args.train_negative_rate))
            a = torch.tensor(srcs, device=dev)
            h_, q = model.propagate(plans, n, a, torch.tensor(qd, device=dev))
            logits = model.score(h_, q, torch.tensor(cands, device=dev))
            loss = loss_fn(logits[:, 0], logits[:, 1:].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
            steps += 1
        m, _, _ = evaluate(val_t, data_seed + 1000)
        M = 0.2 * m["Auroc"] + 0.4 * m["Auprc"] + 0.4 * m["MRR"]
        print(f"[val] {time.strftime('%Y-%m-%d %H:%M:%S')} run 0 epoch {epoch} | loss {tot / max(steps, 1):.4f} | "
              f"AUROC {m['Auroc']:.4f} | AUPRC {m['Auprc']:.4f} | MRR {m['MRR']:.4f} | M {M:.4f} | "
              f"{steps} steps in {time.time() - te:.0f}s", flush=True)
        if M > best:
            best, best_epoch, bad = M, epoch, 0
            torch.save(model.state_dict(), ckpt + ".tmp")
            os.replace(ckpt + ".tmp", ckpt)
        else:
            bad += 1
        torch.save({"epoch": epoch, "model": model.state_dict(), "opt": opt.state_dict(), "rng": rng.bit_generator.state,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    "best": best, "best_epoch": best_epoch, "bad": bad, "train_time": time.time() - t_start},
                   resume_path + ".tmp")
        os.replace(resume_path + ".tmp", resume_path)
        if args.stop_after_epoch and epoch == args.stop_after_epoch:
            sys.exit(f"[nbf] stopped after epoch {epoch} (--stop_after_epoch, resume test)")
        if bad >= args.patience:
            print(f"[i] Early stopping at epoch {epoch} (patience {args.patience} epochs)", flush=True)
            break
    train_time = time.time() - t_start
    model.load_state_dict(torch.load(ckpt, map_location=dev))
    m, rt, rh = evaluate(test_t, data_seed + 2000)

    # cold start: an endpoint with no edge at all in the training graph (self loops excluded)
    ei = train_index[train_index[:, 1] != num_relations - 1].cpu()
    deg_all = torch.bincount(torch.cat([ei[:, 0], ei[:, 2]]), minlength=n).numpy()
    tdeg = np.bincount(np.r_[train_t[:, 0].cpu().numpy(), train_t[:, 2].cpu().numpy()], minlength=n)
    test_np = test_t.cpu().numpy()
    cold = (deg_all[test_np[:, 0]] == 0) | (deg_all[test_np[:, 2]] == 0)
    rr_mean = (1.0 / rt + 1.0 / rh) / 2
    m["warm_MRR"] = float(np.r_[1.0 / rt[~cold], 1.0 / rh[~cold]].mean()) if (~cold).any() else float("nan")
    m["cold_start_fraction"] = float(cold.mean())
    id2ent = {v: k for k, v in ent2id.items()}
    import pandas as pd
    pd.DataFrame({"head": [id2ent[x] for x in test_np[:, 0]], "tail": [id2ent[x] for x in test_np[:, 2]],
                  "rank_tail": rt, "rank_head": rh, "rr_mean": rr_mean,
                  "head_target_deg_train": tdeg[test_np[:, 0]], "tail_target_deg_train": tdeg[test_np[:, 2]],
                  "cold_start": cold}).to_csv(os.path.join(run_dir, "ranks", f"test_ranks_{args.task}_run0.csv"), index=False)
    run = dict(m, eval_mode="filtered", seed=seed, data_seed=data_seed, best_epoch=best_epoch,
               train_time_sec=round(train_time, 1))
    rec = dict(vars(args), model="nbfnet", b1={"script": "experiments/block1/b1_nbfnet.py",
                                               "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
                                               "date": f"{datetime.datetime.now():%F %T}"})
    with open(os.path.join(run_dir, "nbfnet_params.json"), "w") as f:
        json.dump(rec, f, indent=2)
    # the metrics file is the "finished" marker of bx_run.py: written last and atomically
    metrics_path = os.path.join(run_dir, "nbfnet_metrics.json")
    with open(metrics_path + ".tmp", "w") as f:
        json.dump({"protocol": vars(args), "individual_runs": [run], "average_metrics": m, "std_metrics": {}}, f, indent=2)
    os.replace(metrics_path + ".tmp", metrics_path)
    if os.path.exists(resume_path):
        os.remove(resume_path)
    print(f"[nbf] test MRR {m['MRR']:.4f} | AUROC {m['Auroc']:.4f} | Hits@10 {m['Hits@10']:.4f} | best epoch {best_epoch} "
          f"| {train_time / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
