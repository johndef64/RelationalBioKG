"""
ppr_baseline.py — personalised PageRank on Task A, with no learning, under the E1 protocol.

The walk starts from the anchor (drug or protein) and runs on the untyped, undirected training message-passing graph
(context edges + training target edges). Ranking as in E1: type-constrained candidates, known positives filtered,
rank = #candidates with score >= the true one, both directions. The restart alpha is chosen on validation.
Reports the MRR overall and on the drugs with context but no known target (thesis: 0.100, on CPU). Exploratory.
Some triples have candidates with theoretically equal scores: on a GPU, rounding breaks those ties at random and the value moves
between 0.100 and 0.102.

Usage (from the repository root): PYTHONHASHSEED=0 python experiments/controls/ppr_baseline.py
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)

TSV = "dataset/PKT_subgraphs/pkt_taskA_dti.tsv.zip"
E1 = "models/dti_pkt_taskA_dti.tsv_20260918_153101"
PPR_ALPHAS = (0.15, 0.3, 0.5, 0.7, 0.85, 0.95, 0.99)
PPR_ITERS = 30


def adjacency(train_index, n):
    """Untyped, undirected, binary adjacency of the training message-passing graph (no self-loops)."""
    import scipy.sparse as sp
    h, t = train_index[:, 0], train_index[:, 2]
    keep = h != t
    h, t = h[keep], t[keep]
    A = sp.coo_matrix((np.ones(2 * len(h), dtype=np.float32), (np.r_[h, t], np.r_[t, h])), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    A.eliminate_zeros()
    return A


def rank_block(S, true_idx, filt_rows, filt_cols):
    """Pessimistic (E1) and random-tie ranks of the true candidate in each row of S."""
    S = S.astype(np.float64, copy=True)
    tv = S[np.arange(len(S)), true_idx]
    if len(filt_rows):
        S[filt_rows, filt_cols] = -np.inf
    S[np.arange(len(S)), true_idx] = -np.inf  # the true one is counted separately
    greater = (S > tv[:, None]).sum(1)
    ties = (S == tv[:, None]).sum(1)
    return greater + ties + 1, greater + ties / 2.0 + 1.0


def evaluate(score_fn, triples, pools, positives, batch=256):
    """Ranks of every triple, tail then head direction; triples whose true node is not in the pool are skipped."""
    out = {}
    for mode in ("tail", "head"):
        pool = pools[mode]
        cidx = {c: i for i, c in enumerate(pool.tolist())}
        anchors = triples[:, 0] if mode == "tail" else triples[:, 2]
        truth = triples[:, 2] if mode == "tail" else triples[:, 0]
        pess = np.full(len(triples), np.nan)
        rand = np.full(len(triples), np.nan)
        uniq = np.unique(anchors)
        for s in range(0, len(uniq), batch):
            ub = uniq[s:s + batch]
            S = score_fn(mode, ub, pool)
            row_of = {a: i for i, a in enumerate(ub.tolist())}
            sel = np.where(np.isin(anchors, ub))[0]
            sel = np.array([i for i in sel if truth[i] in cidx])
            if not len(sel):
                continue
            rows = np.array([row_of[a] for a in anchors[sel]])
            Sb = S[rows]
            ti = np.array([cidx[x] for x in truth[sel]])
            fr, fc = [], []
            for b, i in enumerate(sel):
                for k in positives[mode].get(int(anchors[i]), ()):
                    j = cidx.get(k)
                    if j is not None and k != truth[i]:
                        fr.append(b)
                        fc.append(j)
            p, r = rank_block(Sb, ti, np.array(fr, dtype=int), np.array(fc, dtype=int))
            pess[sel], rand[sel] = p, r
        out[mode] = (pess, rand)
    return out


def mrr(ranks):
    both = np.r_[ranks["tail"], ranks["head"]]
    both = both[~np.isnan(both)]
    return float((1.0 / both).mean()) if len(both) else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val_max", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--out", default="experiments/controls/results/ppr_baseline.md")
    args = ap.parse_args()
    os.chdir(ROOT)
    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit("[!] PYTHONHASHSEED=0 is required: the split depends on the entity indexing of E1")
    import torch
    import drug_eval
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    with open(os.path.join(E1, "distmult_params.json"), encoding="utf-8") as f:
        p = json.load(f)
    out = drug_eval.get_dataset_for_drug_eval(TSV, "DTI", float(p["validation_size"]), float(p["test_size"]), True,
                                              int(p["split_seed"]), float(p["undersample_rate"]))
    n, train, index, val, test = out[2], out[4].numpy(), np.asarray(out[5]), out[7].numpy(), out[8].numpy()
    A = adjacency(index, n)
    deg = np.asarray(A.sum(1)).ravel()
    coo = A.tocoo()
    At = torch.sparse_coo_tensor(np.vstack([coo.row, coo.col]), coo.data, coo.shape, device=device).coalesce()
    inv_deg = torch.as_tensor(np.where(deg > 0, 1.0 / np.maximum(deg, 1), 0.0), dtype=torch.float32, device=device)

    allt = np.r_[train, val, test]
    pools = {"tail": np.unique(allt[:, 2]), "head": np.unique(allt[:, 0])}
    positives = {"tail": defaultdict(set), "head": defaultdict(set)}
    for h, _, t in allt.tolist():
        positives["tail"][h].add(t)
        positives["head"][t].add(h)

    def scorer(alpha):
        def f(mode, anchors, pool):
            X = torch.zeros((n, len(anchors)), dtype=torch.float32, device=device)
            X[torch.as_tensor(anchors, device=device), torch.arange(len(anchors), device=device)] = 1.0
            r = X.clone()
            for _ in range(PPR_ITERS):  # r = alpha x + (1 - alpha) A D^-1 r
                r = alpha * X + (1 - alpha) * torch.sparse.mm(At, r * inv_deg[:, None])
            return r[torch.as_tensor(pool, device=device)].T.cpu().numpy()
        return f

    rng = np.random.default_rng(0)
    v = val if len(val) <= args.val_max else val[rng.choice(len(val), args.val_max, replace=False)]
    vals = [mrr({k: x[0] for k, x in evaluate(scorer(a), v, pools, positives, args.batch).items()}) for a in PPR_ALPHAS]
    alpha = PPR_ALPHAS[int(np.argmax(vals))]
    r = evaluate(scorer(alpha), test, pools, positives, args.batch)
    rr = (1 / r["tail"][0] + 1 / r["head"][0]) / 2
    tdeg = Counter(train[:, 0].tolist())
    in_graph = deg > 0
    cold = np.array([not (in_graph[h] and in_graph[t]) for h, _, t in test.tolist()])
    regime = np.array([tdeg.get(h, 0) == 0 for h, _, _ in test.tolist()]) & ~cold
    L = ["# Personalised PageRank, Task A\n",
         f"alpha = {alpha} (validation MRR {max(vals):.4f}; grid {PPR_ALPHAS}); {len(test):,} test triples.\n",
         "| | n | MRR |", "|---|---:|---:|", f"| all | {len(test):,} | {rr.mean():.3f} |",
         f"| context but no known target | {int(regime.sum())} | {rr[regime].mean():.3f} |",
         f"| cold start | {int(cold.sum())} | {rr[cold].mean():.3f} |"]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
