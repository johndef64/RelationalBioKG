"""
controls_summary.py — 12-seed summary of a control experiment run by run_controls.py.

Test metrics per cell (mean ± sd) and, against the E1 run of the same task and base model, the paired difference in
MRR: 95% t interval, paired t and Wilcoxon p (two-sided), TOST at ±0.02 MRR. The lineage split has its own test set,
so its comparison with E1 is unpaired (Welch). The pre-registered tests, with their Holm families, are the ones of
the archived summaries (results/<experiment>/), which also hold cells not rerun here.

Usage (from the repository root): python experiments/controls/controls_summary.py --exp context_loss
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import control_models  # noqa: E402
from run_controls import E1_FOLDERS, EXPERIMENTS, N_SEEDS, RUNS  # noqa: E402

METRICS = ["MRR", "Auroc", "Auprc", "Hits@1", "Hits@3", "Hits@10", "warm_MRR"]


def runs_of(folder, model):
    with open(os.path.join(folder, f"{model}_metrics.json"), encoding="utf-8") as f:
        return json.load(f)["individual_runs"]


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


def fmt(v):
    return f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}"


def main():
    ap = argparse.ArgumentParser(description="Summary of a control experiment.")
    ap.add_argument("--exp", required=True, choices=sorted(EXPERIMENTS))
    args = ap.parse_args()
    from scipy import stats
    L = [f"# {args.exp}\n", "| cell | seeds | " + " | ".join(METRICS) + " | best epoch |", "|" + "---|" * (len(METRICS) + 3)]
    T = ["\n| cell − E1 reference | Δ MRR [95% CI] | p t | p Wilcoxon | p TOST (±0.02) |", "|---|---|---|---|---|"]
    for task, cell, model, extra in EXPERIMENTS[args.exp]:
        rows = []
        for k in range(N_SEEDS):
            d = os.path.join(RUNS, args.exp, f"{task.lower()}_{cell}_s{k:02d}")
            if os.path.exists(os.path.join(d, f"{model}_metrics.json")):
                rows += runs_of(d, model)
        if not rows:
            L.append(f"| {task} {cell} | 0 |" + " |" * (len(METRICS) + 1))
            continue
        df = pd.DataFrame(rows).sort_values("seed").reset_index(drop=True)
        L.append(f"| {task} {cell} | {len(df)} | " + " | ".join(fmt(df[m]) if len(df) > 1 else f"{df[m].iloc[0]:.3f}" for m in METRICS) + f" | {df['best_epoch'].mean():.0f} |")
        base = control_models.REGISTRY[model].base if model in control_models.REGISTRY else model
        e1 = pd.DataFrame(runs_of(E1_FOLDERS[(task, base)], base)).sort_values("seed")
        if len(df) < 2:
            continue
        if "--split_file" in extra:
            t = stats.ttest_ind(df["MRR"], e1["MRR"], equal_var=False)
            ci = t.confidence_interval()
            T.append(f"| {task} {cell} − E1 {base} (unpaired) | {df['MRR'].mean() - e1['MRR'].mean():+.3f} [{ci.low:+.3f}, {ci.high:+.3f}] | {t.pvalue:.1e} | | |")
        else:
            ref = e1.set_index("seed").loc[df["seed"], "MRR"].values
            s = paired_stats(ref, df["MRR"].values, margin=0.02)
            T.append(f"| {task} {cell} − E1 {base} | {s['delta']:+.3f} [{s['ci_low']:+.3f}, {s['ci_high']:+.3f}] | {s['p_t']:.1e} | {s['p_w']:.1e} | {s['p_tost']:.1e} |")
    text = "\n".join(L + T) + "\n"
    out = os.path.join(RUNS, args.exp, "summary.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
