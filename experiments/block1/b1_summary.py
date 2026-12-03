"""
b1_summary.py — B1 analysis, as pre-registered in experiments/block1/prereg/PREREG_B1.json.

Reads the 12-seed series of every B1 cell (results/B1_<v>/runs/<task>_<cell>_sNN/) and the E1
references (R-GCN, DistMult), then writes:
  - test metrics per cell (mean ± sd), the primary paired tests P1-P3 against E1 R-GCN (t-test as the
    decision test with Holm over P1-P3, Wilcoxon reported), the TOST equivalence tests E1-E2 (margin
    0.02 MRR) with 95% paired t intervals, and the 2 x 2 (gate x dimension) table;
  - the mechanism of every B1 checkpoint, from one forward pass: learned alpha, effective rank of
    z = e*r over the candidate tails / dimension, Dirichlet energy on PPI (definitions of X0b). The
    E1 values are read from X0b (results/X0b_v2/summary/x0b_<task>_per_seed.csv), not recomputed.

Usage (from the repository root, PYTHONHASHSEED=0; a GPU speeds the forward passes up):
    python experiments/block1/b1_summary.py --task TREATS --out_dir experiments/block1/results/B1_v1 --check
    python experiments/block1/b1_summary.py --task TREATS --out_dir experiments/block1/results/B1_v1
Job: experiments/block1/slurm/b1_summary.sbatch
"""
import argparse
import datetime
import json
import os
import socket
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from b1_run import CELL_ORDER, CELLS, N_SEEDS  # noqa: E402
from x0a_distance_curve import E1, Checks, git_state  # noqa: E402

PREREG = os.path.join(HERE, "prereg", "PREREG_B1.json")
X0B = os.path.join(HERE, "results", "X0b_v2", "summary", "x0b_{task}_per_seed.csv")
METRICS = ["MRR", "Auroc", "Auprc", "Hits@1", "Hits@3", "Hits@10", "warm_MRR"]
MECH = ["alpha", "effective rank of z / dimension | pool", "Dirichlet energy | PPI", "sanity_auroc"]
N_SANITY = 4000


def runs_of(path, model):
    with open(os.path.join(path, f"{model}_metrics.json"), encoding="utf-8") as f:
        return json.load(f)["individual_runs"]


def load_series(task, out_dir, chk):
    """{cell: DataFrame of 12 runs sorted by seed}, including E1_rgcn and E1_distmult."""
    series = {}
    for label, model, key in (("E1_rgcn", "rgcn", "R-GCN"), ("E1_distmult", "distmult", "DistMult")):
        runs = runs_of(E1[task]["models"][key], model)
        series[label] = pd.DataFrame(runs).sort_values("seed").reset_index(drop=True)
    for cell in CELL_ORDER:
        model = CELLS[cell][0]
        rows, missing = [], []
        for k in range(N_SEEDS):
            d = os.path.join(out_dir, "runs", f"{task.lower()}_{cell}_s{k:02d}")
            if os.path.exists(os.path.join(d, f"{model}_metrics.json")):
                r = runs_of(d, model)[0]
                r["run_dir"] = d
                rows.append(r)
            else:
                missing.append(k)
        chk.add(f"{cell}: {N_SEEDS} finished seeds", not missing, f"missing seed indices {missing}" if missing else "")
        if rows:
            series[cell] = pd.DataFrame(rows).sort_values("seed").reset_index(drop=True)
    for label, df in series.items():
        ok = list(df["seed"]) == list(range(42, 42 + len(df)))
        chk.add(f"{label}: seeds 42.. in order (pairing)", ok, str(list(df["seed"])) if not ok else "")
    return series


def paired_stats(a, b, alternative="two-sided", margin=None):
    from scipy import stats
    d = np.asarray(b, float) - np.asarray(a, float)
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    tq = stats.t.ppf(0.975, n - 1)
    out = {"delta": d.mean(), "ci_low": d.mean() - tq * se, "ci_high": d.mean() + tq * se,
           "p_t": stats.ttest_rel(b, a, alternative=alternative).pvalue,
           "p_w": stats.wilcoxon(b, a, alternative=alternative).pvalue if np.any(d != 0) else 1.0}
    if margin is not None:
        p_low = stats.t.sf((d.mean() + margin) / se, n - 1)       # H0: delta <= -margin
        p_high = stats.t.cdf((d.mean() - margin) / se, n - 1)     # H0: delta >= +margin
        out["p_tost"] = max(p_low, p_high)
    return out


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


# ---------------------------------------------------------------------------------------------
def mechanism(task, series, chk):
    """alpha, effective rank of z / dim, Dirichlet energy on PPI for every B1 checkpoint."""
    import torch
    import drug_eval
    import b1_models
    from x0b_embedding_smoothing import dirichlet, eff_rank

    p0 = json.load(open(os.path.join(E1[task]["models"]["R-GCN"], "rgcn_params.json")))
    out = drug_eval.get_dataset_for_drug_eval(E1[task]["tsv"], task, float(p0["validation_size"]),
                                              float(p0["test_size"]), True, int(p0["split_seed"]),
                                              float(p0["undersample_rate"]))
    (in_ch, nnpt, n_ent, n_rel, train_t, train_index, feats, val_t, test_t, _, ent2id, rel2id, _) = out
    rel_id = [rid for rn, rid in rel2id.items() if rn.lower() == task.lower()][0]
    allt = torch.cat([train_t, val_t, test_t]).numpy()
    pool = np.unique(allt[:, 2])
    g = pd.read_csv(E1[task]["tsv"], sep="\t", dtype=str, usecols=[0, 1, 2], compression="zip")
    g.columns = ["head", "interaction", "tail"]
    ppi = g[g.interaction == "PPI"]
    ppi = np.array([(ent2id[a], ent2id[b]) for a, b in zip(ppi["head"], ppi["tail"]) if a != b])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feats = {k: (v.to(dev) if v is not None else None) for k, v in feats.items()}
    tidx = train_index.to(dev)
    rng_tails = torch.unique(torch.as_tensor(allt[:, 2])).to(dev)

    rows = []
    for cell in CELL_ORDER:
        if cell not in series:
            continue
        for _, run in series[cell].iterrows():
            t0 = time.time()
            rd = run["run_dir"]
            prm = json.load(open(os.path.join(rd, f"{CELLS[cell][0]}_params.json")))
            p = json.load(open(os.path.join(rd, "b1_hparams.json")))[prm["config"]][prm["model"]]
            build = (b1_models.REGISTRY[prm["model"]].build if prm["model"] in b1_models.REGISTRY
                     else b1_models._build_rgcn_v1)
            model = build(p, in_ch, nnpt, n_ent, n_rel, dev)
            model.load_state_dict(torch.load(os.path.join(rd, f"{prm['model']}_run0.pt"), map_location="cpu"))
            model = model.to(dev).eval()
            model.device = dev
            with torch.no_grad():
                emb = model(feats, tidx)
                r = model.relation_embedding[rel_id]
                rng = np.random.default_rng(int(run["seed"]))
                test = test_t.to(dev)
                idx = torch.as_tensor(rng.choice(len(test), min(N_SANITY, len(test)), replace=False), device=dev)
                pos = test[idx]
                neg = pos.clone()
                neg[:, 2] = rng_tails[torch.as_tensor(rng.integers(0, len(rng_tails), len(neg)), device=dev)]
                s = torch.cat([model.distmult(emb, pos), model.distmult(emb, neg)]).detach().cpu().numpy()
            y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
            rk = np.empty(len(s))
            rk[s.argsort()] = np.arange(1, len(s) + 1)
            auroc = (rk[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
            E = emb.detach().cpu().numpy().astype(np.float32)
            Zp = E[pool] * r.detach().cpu().numpy().astype(np.float32)
            alpha = float(model.conv_layers[0].alpha.item()) if hasattr(model.conv_layers[0], "alpha") else float("nan")
            rows.append({"cell": cell, "seed": int(run["seed"]), "alpha": alpha,
                         "effective rank of z / dimension | pool": eff_rank(Zp) / Zp.shape[1],
                         "Dirichlet energy | PPI": dirichlet(E, ppi), "sanity_auroc": float(auroc),
                         "dimension": Zp.shape[1]})
            print(f"[b1] {cell} seed {int(run['seed'])}: alpha {alpha:+.4f}, eff.rank/dim "
                  f"{rows[-1]['effective rank of z / dimension | pool']:.3f}, E_PPI {rows[-1]['Dirichlet energy | PPI']:.3f}, "
                  f"AUROC {auroc:.3f} ({time.time() - t0:.0f}s)", flush=True)
            if auroc < 0.6:
                chk.add(f"{cell} seed {int(run['seed'])}: sanity AUROC >= 0.6", False, f"{auroc:.3f}")
            del model, emb
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    mech = pd.DataFrame(rows)
    x0b = X0B.format(task=task)
    if os.path.exists(x0b):
        e = pd.read_csv(x0b)
        for label, key in (("E1_rgcn", "R-GCN"), ("E1_distmult", "DistMult")):
            sub = e[e.model == key]
            mech = pd.concat([mech, pd.DataFrame({"cell": label, "seed": 42 + sub["seed"].values, "alpha": np.nan,
                                                  "effective rank of z / dimension | pool": sub["effective rank of z / dimension | pool"].values,
                                                  "Dirichlet energy | PPI": sub["Dirichlet energy | PPI"].values,
                                                  "sanity_auroc": sub["sanity_auroc"].values})], ignore_index=True)
    else:
        chk.add("X0b v2 per-seed values for the E1 cells", False, f"{x0b} missing (E1 mechanism left blank)")
    return mech


def fmt(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    return "" if len(v) == 0 else (f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else f"{v[0]:.3f}")


def fp(p):
    return "" if p is None or np.isnan(p) else (f"{p:.1e}" if p < 1e-3 else f"{p:.3f}")


def main():
    ap = argparse.ArgumentParser(description="B1 summary (pre-registered analysis).")
    ap.add_argument("--task", required=True, choices=sorted(E1))
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--skip_mechanism", action="store_true")
    args = ap.parse_args()
    os.chdir(ROOT)
    task, t0 = args.task, time.time()
    chk = Checks()
    chk.add("PYTHONHASHSEED=0", os.environ.get("PYTHONHASHSEED") == "0", os.environ.get("PYTHONHASHSEED", "unset"))
    chk.add("pre-registration", os.path.exists(PREREG), PREREG)
    series = load_series(task, args.out_dir, chk)
    if args.check:
        print(f"[b1] CHECK {task}: {'ALL OK' if chk.ok else 'FAILED'}")
        sys.exit(0 if chk.ok else 1)
    if not chk.ok:
        sys.exit("[b1] requirements not met (FAIL above): nothing written")
    prereg = json.load(open(PREREG))

    L = [f"# B1 — R-GCN 2 × 2 (ReZero gate × dimension) — {task}\n",
         f"Pre-registration: `experiments/block1/prereg/PREREG_B1.json` (written before any B1 training). "
         f"12 seeds per cell (42–53), fixed E1 split, E1 flags and config; paired by seed with E1. "
         f"Generated by `experiments/block1/b1_summary.py`.\n",
         "## Test metrics (mean ± sd over seeds)\n",
         "| cell | " + " | ".join(METRICS) + " | best epoch |", "|" + "---|" * (len(METRICS) + 2)]
    order = ["E1_rgcn"] + [c for c in CELL_ORDER if c in series] + ["E1_distmult"]
    for c in order:
        df = series[c]
        L.append(f"| {c} | " + " | ".join(fmt(df[m]) if m in df else "" for m in METRICS) +
                 f" | {df['best_epoch'].mean():.0f} |")

    # ---- primary ----
    L += ["\n## Primary tests (MRR, paired by seed, Holm over P1–P3)\n",
          "| id | variant − reference | alternative | Δ [95% CI] | p t | p t Holm | p Wilcoxon | verdict |",
          "|---|---|---|---|---|---|---|---|"]
    prim = prereg["primary"]["comparisons"]
    st = [paired_stats(series[c["reference"]]["MRR"], series[c["variant"]]["MRR"], c["alternative"]) for c in prim]
    adj = holm([s["p_t"] for s in st])
    results = {}
    for c, s, a in zip(prim, st, adj):
        verdict = "confirmed" if a < prereg["primary"]["alpha_level"] else "not confirmed"
        results[c["id"]] = dict(s, p_t_holm=a, verdict=verdict, **c)
        L.append(f"| {c['id']} | {c['variant']} − {c['reference']} | {c['alternative']} | {s['delta']:+.3f} "
                 f"[{s['ci_low']:+.3f}, {s['ci_high']:+.3f}] | {fp(s['p_t'])} | {fp(a)} | {fp(s['p_w'])} | {verdict} |")

    # ---- equivalence ----
    m = prereg["equivalence"]["margin"]["MRR"]
    L += [f"\n## Equivalence (TOST, margin ±{m} MRR)\n",
          "| id | variant − reference | Δ [95% CI] | p TOST | equivalent? |", "|---|---|---|---|---|"]
    for c in prereg["equivalence"]["comparisons"]:
        ref = {"E1_rgcn": "E1_rgcn", "E1_distmult": "E1_distmult"}[c["reference"]]
        s = paired_stats(series[ref]["MRR"], series[c["variant"]]["MRR"], margin=m)
        results[c["id"]] = dict(s, **c)
        L.append(f"| {c['id']} | {c['variant']} − {ref} | {s['delta']:+.3f} [{s['ci_low']:+.3f}, {s['ci_high']:+.3f}] | "
                 f"{fp(s['p_tost'])} | {'yes' if s['p_tost'] < 0.05 else 'not shown'} |")

    # ---- 2 x 2 ----
    mean = {c: series[c]["MRR"].mean() for c in order}
    L += ["\n## 2 × 2 on MRR (descriptive)\n", "| | E1 dimensions (200→128) | 400 / 400 |", "|---|---|---|",
          f"| no gate | {mean['E1_rgcn']:.3f} (E1) | {mean.get('rgcn_d400', float('nan')):.3f} |",
          f"| ReZero gate | {mean.get('gate_e1dim', float('nan')):.3f} | {mean.get('gate_d400', float('nan')):.3f} |"]
    if all(c in series for c in CELL_ORDER):
        inter = (series["gate_d400"]["MRR"].values - series["rgcn_d400"]["MRR"].values
                 - series["gate_e1dim"]["MRR"].values + series["E1_rgcn"]["MRR"].values)
        from scipy import stats
        se = inter.std(ddof=1) / np.sqrt(len(inter))
        L.append(f"\nInteraction (gate effect at 400 − gate effect at E1 dims): {inter.mean():+.3f} "
                 f"[{inter.mean() - stats.t.ppf(.975, len(inter) - 1) * se:+.3f}, "
                 f"{inter.mean() + stats.t.ppf(.975, len(inter) - 1) * se:+.3f}]. "
                 f"E1 DistMult (dim 400, no encoder): {mean['E1_distmult']:.3f}.")

    # ---- mechanism ----
    mech = None
    if not args.skip_mechanism:
        mech = mechanism(task, series, chk)
        L += ["\n## Mechanism (one forward pass per checkpoint; E1 values from X0b v2)\n",
              "| cell | " + " | ".join(MECH) + " |", "|" + "---|" * (len(MECH) + 1)]
        for c in order:
            sub = mech[mech.cell == c]
            L.append(f"| {c} | " + " | ".join(fmt(sub[k]) if k in sub else "" for k in MECH) + " |")

    L += ["\n## Pre-registered predictions (verbatim, for comparison)\n"]
    L += [f"- **{k}**: {v}" for k, v in prereg["predictions"].items()]
    L += ["\n## Checks\n"] + [f"- [{'PASS' if p else 'FAIL'}] {n}" + (f" — {d}" if d else "") for n, p, d in chk.rows]

    out = os.path.join(args.out_dir, "summary")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"b1_{task}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    pd.concat([df.assign(cell=c) for c, df in series.items()], ignore_index=True).drop(
        columns=["run_dir"], errors="ignore").to_csv(os.path.join(out, f"b1_{task}_per_seed.csv"), index=False)
    if mech is not None:
        mech.to_csv(os.path.join(out, f"b1_{task}_mechanism_per_seed.csv"), index=False)
    commit, dirty = git_state()
    with open(os.path.join(out, f"b1_{task}_provenance.json"), "w") as f:
        json.dump({"experiment": "B1", "task": task, "finished": f"{datetime.datetime.now():%F %T}",
                   "seconds": round(time.time() - t0), "host": socket.gethostname(),
                   "slurm_job": os.environ.get("SLURM_JOB_ID"), "git_commit": commit, "git_dirty_tracked": dirty,
                   "results": {k: {kk: (float(vv) if isinstance(vv, (float, np.floating)) else vv) for kk, vv in v.items()}
                               for k, v in results.items()},
                   "checks": [dict(item=i, ok=o, detail=d) for i, o, d in chk.rows]}, f, indent=2, default=str)
    print(f"[b1] summary written to {out} ({'all checks passed' if chk.ok else 'SOME CHECKS FAILED'})")
    sys.exit(0 if chk.ok else 1)


if __name__ == "__main__":
    main()
