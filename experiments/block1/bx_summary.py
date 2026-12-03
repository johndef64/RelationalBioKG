"""
bx_summary.py — pre-registered analysis of a block-1 training series run by bx_run.py (RF, B2, ...).

For experiment EXP it reads experiments/block1/prereg/PREREG_<EXP>.json, the 12-seed series of every
cell (results/<EXP>_<v>/runs/<task>_<cell>_sNN/) and the E1 run of the same task and model, then
writes summary/<exp>_summary.md (+ per-seed CSV, provenance JSON):
  - test metrics per cell and E1 references (mean ± sd);
  - primary tests: paired t (decision; Holm over the primaries when there are several) and Wilcoxon;
  - TOST equivalence (margin from the pre-registration), 95% paired t intervals;
  - MRR by supervision regime (x0a_distance_curve.regime: has known / context but no known / cold
    start), from per-triple rank dumps (experiments/dump_test_ranks.py --run all, written into each
    run folder's ranks/ by the summary job), next to E1 DistMult / R-GCN dumps (models/<E1>/ranks/).

Usage (from the repository root, PYTHONHASHSEED=0):
    python experiments/block1/bx_summary.py --exp B2 --out_dir experiments/block1/results/B2_v1 [--check]
Job: experiments/block1/slurm/bx_summary.sbatch (dumps the ranks first)
"""
import argparse
import datetime
import glob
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

from bx_run import E1_FOLDERS, EXPERIMENTS, N_SEEDS  # noqa: E402
from b1_summary import fmt, fp, holm, paired_stats  # noqa: E402
from x0a_distance_curve import E1, REG_COLD, REG_NONE, Checks, git_state, regime  # noqa: E402

METRICS = ["MRR", "Auroc", "Auprc", "Hits@1", "Hits@3", "Hits@10", "warm_MRR"]


def welch_stats(a, b, alternative="two-sided"):
    """Two-sample (Welch) difference b - a, for series evaluated on DIFFERENT test sets (X7 splits)."""
    from scipy import stats
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    tq = stats.t.ppf(0.975, df)
    d = b.mean() - a.mean()
    return {"delta": d, "ci_low": d - tq * se, "ci_high": d + tq * se,
            "p_t": stats.ttest_ind(b, a, equal_var=False, alternative=alternative).pvalue,
            "p_w": stats.mannwhitneyu(b, a, alternative=alternative).pvalue, "test": "welch"}


def runs_of(folder, model):
    with open(os.path.join(folder, f"{model}_metrics.json"), encoding="utf-8") as f:
        return json.load(f)["individual_runs"]


def rank_files(folder, task):
    return sorted(glob.glob(os.path.join(folder, "ranks", f"test_ranks_{task}_run*.csv")))


def main():
    ap = argparse.ArgumentParser(description="Pre-registered summary of a bx_run.py series.")
    ap.add_argument("--exp", required=True, choices=sorted(EXPERIMENTS))
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    os.chdir(ROOT)
    t0 = time.time()
    chk = Checks()
    chk.add("PYTHONHASHSEED=0", os.environ.get("PYTHONHASHSEED") == "0", os.environ.get("PYTHONHASHSEED", "unset"))
    prereg_path = os.path.join(HERE, "prereg", f"PREREG_{args.exp}.json")
    chk.add("pre-registration", os.path.exists(prereg_path), prereg_path)
    if not chk.ok:
        sys.exit(1)
    prereg = json.load(open(prereg_path))

    # ---- series ----
    series, refs = {}, {}
    for task, cell, model, _, _ in EXPERIMENTS[args.exp]["series"]:
        rows, missing = [], []
        n_seeds = EXPERIMENTS[args.exp].get("n_seeds", {}).get((task, cell), N_SEEDS)
        for k in range(n_seeds):
            d = os.path.join(args.out_dir, "runs", f"{task.lower()}_{cell}_s{k:02d}")
            if os.path.exists(os.path.join(d, f"{model}_metrics.json")):
                r = runs_of(d, model)[0]
                r["run_dir"] = d
                rows.append(r)
            else:
                missing.append(k)
        chk.add(f"{task} {cell}: {n_seeds} finished seeds", not missing, f"missing {missing}" if missing else "")
        if rows:
            series[(task, cell)] = pd.DataFrame(rows).sort_values("seed").reset_index(drop=True)
        for m in ("rgcn", "distmult"):
            if (task, m) not in refs:
                refs[(task, m)] = pd.DataFrame(runs_of(E1_FOLDERS[(task, m)], m)).sort_values("seed").reset_index(drop=True)
    for key, df in list(series.items()) + list(refs.items()):
        ok = list(df["seed"]) == list(range(42, 42 + len(df)))
        chk.add(f"{key}: seeds 42.. in order (pairing)", ok, "" if ok else str(list(df["seed"])))
    if args.check:
        print(f"[bx] CHECK {args.exp}: {'ALL OK' if chk.ok else 'FAILED'}")
        sys.exit(0 if chk.ok else 1)
    if not chk.ok:
        sys.exit("[bx] requirements not met: nothing written")

    def ref_of(task, name):
        if name in ("E1_rgcn", "E1_distmult"):
            return refs[(task, {"E1_rgcn": "rgcn", "E1_distmult": "distmult"}[name])]
        # "EXP:cell" = a cell of another block-1 series (version v1), e.g. "B2:distmult_ctx4"
        exp, cell = name.split(":")
        model = next(m for t, c, m, _, _ in EXPERIMENTS[exp]["series"] if t == task and c == cell)
        rows = []
        for k in range(N_SEEDS):
            d = os.path.join(HERE, "results", f"{exp}_v1", "runs", f"{task.lower()}_{cell}_s{k:02d}")
            rows.append(runs_of(d, model)[0])
        return pd.DataFrame(rows).sort_values("seed").reset_index(drop=True)

    tasks = sorted({t for t, _ in series})
    few = EXPERIMENTS[args.exp].get("n_seeds", {})
    few = f" except {', '.join(f'{t} {c}: {n} (exploratory)' for (t, c), n in few.items())}; deviations from E1 in the pre-registration" if few else ""
    L = [f"# {prereg['experiment']}\n",
         f"Pre-registration: `experiments/block1/prereg/PREREG_{args.exp}.json` (written {prereg['written']}). "
         f"12 seeds per cell (42–53){few}, fixed E1 split, E1 flags; paired by seed with the E1 references. "
         f"Generated by `experiments/block1/bx_summary.py`.\n"]

    # ---- metrics ----
    for task in tasks:
        L += [f"## {task}: test metrics (mean ± sd over seeds)\n",
              "| cell | " + " | ".join(METRICS) + " | best epoch |", "|" + "---|" * (len(METRICS) + 2)]
        rows = [("E1 R-GCN", refs[(task, "rgcn")]), ("E1 DistMult", refs[(task, "distmult")])]
        rows += [(c, df) for (t, c), df in series.items() if t == task]
        for name, df in rows:
            L.append(f"| {name} | " + " | ".join(fmt(df[m]) if m in df else "" for m in METRICS)
                     + f" | {df['best_epoch'].mean():.0f} |")
        L.append("")

    # ---- primary ----
    prim = prereg["primary"].get("comparisons") or [prereg["primary"]["comparison"]]
    default_task = tasks[0]
    st = []
    for c in prim:
        task = c.get("task", default_task)
        a, b = ref_of(task, c["reference"])["MRR"], series[(task, c["variant"])]["MRR"]
        st.append(welch_stats(a, b, c["alternative"]) if c.get("test") == "welch" else paired_stats(a, b, c["alternative"]))
    adj = holm([s["p_t"] for s in st]) if len(st) > 1 else [s["p_t"] for s in st]
    alpha = prereg["primary"].get("alpha_level", 0.05)
    L += [f"## Primary tests (MRR, paired by seed{', Holm over ' + str(len(st)) if len(st) > 1 else ''})\n",
          "| id | task | variant − reference | alternative | Δ [95% CI] | p t | p t (Holm) | p Wilcoxon | verdict |",
          "|---|---|---|---|---|---|---|---|---|"]
    results = {}
    for c, s, a in zip(prim, st, adj):
        task = c.get("task", default_task)
        verdict = "confirmed" if a < alpha else "not confirmed"
        results[c["id"]] = dict(s, p_t_adj=a, verdict=verdict, **c)
        L.append(f"| {c['id']} | {task} | {c['variant']} − {c['reference']} | {c['alternative']}{' (Welch; Mann-Whitney in the Wilcoxon column)' if s.get('test') == 'welch' else ''} | {s['delta']:+.3f} "
                 f"[{s['ci_low']:+.3f}, {s['ci_high']:+.3f}] | {fp(s['p_t'])} | {fp(a)} | {fp(s['p_w'])} | {verdict} |")

    # ---- equivalence ----
    margin = prereg.get("equivalence", {}).get("margin", {}).get("MRR")
    if margin:
        L += [f"\n## Equivalence (TOST, margin ±{margin} MRR)\n", "| id | Δ | p TOST | equivalent? |", "|---|---|---|---|"]
        for c in prim:
            task = c.get("task", default_task)
            if c.get("test") == "welch":
                continue
            s = paired_stats(ref_of(task, c["reference"])["MRR"], series[(task, c["variant"])]["MRR"], margin=margin)
            L.append(f"| {c['id']} | {s['delta']:+.3f} | {fp(s['p_tost'])} | {'yes' if s['p_tost'] < 0.05 else 'not shown'} |")

    # ---- strata from rank dumps ----
    strata_rows = []
    for task in tasks:
        what = E1[task]["what"]
        sources = {"E1 R-GCN": E1_FOLDERS[(task, "rgcn")], "E1 DistMult": E1_FOLDERS[(task, "distmult")]}
        cells = {c: df for (t, c), df in series.items() if t == task}
        ref_files = rank_files(sources["E1 DistMult"], task)
        if len(ref_files) != N_SEEDS:
            chk.add(f"{task}: E1 DistMult rank dumps", False, f"{len(ref_files)} files")
            continue
        reg = regime(pd.read_csv(ref_files[0]), what)
        keys = pd.read_csv(ref_files[0])[["head", "tail"]].astype(str).agg("|".join, axis=1)
        per = {}
        for name, folder in sources.items():
            per[name] = [pd.read_csv(f) for f in rank_files(folder, task)]
        v1_models = {"rgcn", "distmult", "compgcn", "rgat"}
        for c, df in cells.items():
            cell_model, cell_extra = next((m, x) for t, cc, m, _, x in EXPERIMENTS[args.exp]["series"] if t == task and cc == c)
            if "--split_file" in cell_extra:
                L.append(f"\n_{task} {c}: trained on its own split (`--split_file`); per-triple strata of the E1 split do not apply._")
                continue
            dumps = [rank_files(d, task) for d in df["run_dir"]]
            if cell_model not in v1_models and not all(len(x) == 1 for x in dumps):
                L.append(f"\n_{task} {c}: block-1 model `{cell_model}` without per-triple ranks "
                         f"(b1_dump_ranks.py did not run); strata not available for this cell._")
                continue
            if not all(len(x) == 1 for x in dumps):
                chk.add(f"{task} {c}: one rank dump per run", False, "missing dumps: strata skipped")
                continue
            per[c] = [pd.read_csv(x[0]) for x in dumps]
        L += [f"\n## {task}: MRR by supervision regime (per-triple rank dumps; mean ± sd over seeds)\n",
              "| regime | n | " + " | ".join(per) + " |", "|" + "---|" * (len(per) + 2)]
        for rg in ["has known", REG_NONE.format(what=what), REG_COLD]:
            mask = (reg == rg).values
            cells_txt = []
            for name, dfs in per.items():
                vals = []
                for d in dfs:
                    k2 = d[["head", "tail"]].astype(str).agg("|".join, axis=1)
                    if not k2.equals(keys):
                        d = d.set_index(k2).loc[keys.values].reset_index(drop=True)
                    vals.append(d["rr_mean"].values[mask].mean() if mask.any() else np.nan)
                cells_txt.append(fmt(vals))
                strata_rows.append({"task": task, "regime": rg, "model": name, "n": int(mask.sum()),
                                    "mean": float(np.nanmean(vals)), "sd": float(np.nanstd(vals, ddof=1))})
            L.append(f"| {rg} | {int(mask.sum())} | " + " | ".join(cells_txt) + " |")

    L += ["\n## Pre-registered predictions (verbatim)\n"] + [f"- **{k}**: {v}" for k, v in prereg["predictions"].items()]
    L += ["\n## Checks\n"] + [f"- [{'PASS' if p else 'FAIL'}] {n}" + (f" — {d}" if d else "") for n, p, d in chk.rows]

    out = os.path.join(args.out_dir, "summary")
    os.makedirs(out, exist_ok=True)
    stem = os.path.join(out, f"{args.exp.lower()}_summary")
    with open(stem + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    pd.concat([df.assign(task=t, cell=c) for (t, c), df in series.items()], ignore_index=True).drop(
        columns=["run_dir"], errors="ignore").to_csv(stem + "_per_seed.csv", index=False)
    if strata_rows:
        pd.DataFrame(strata_rows).to_csv(stem + "_strata.csv", index=False)
    commit, dirty = git_state()
    with open(stem + "_provenance.json", "w") as f:
        json.dump({"experiment": args.exp, "finished": f"{datetime.datetime.now():%F %T}", "seconds": round(time.time() - t0),
                   "host": socket.gethostname(), "slurm_job": os.environ.get("SLURM_JOB_ID"), "git_commit": commit,
                   "git_dirty_tracked": dirty, "results": results,
                   "checks": [dict(item=i, ok=o, detail=d) for i, o, d in chk.rows]}, f, indent=2, default=float)
    print(f"[bx] {args.exp} summary -> {stem}.md ({'all checks passed' if chk.ok else 'SOME CHECKS FAILED'})")
    sys.exit(0 if chk.ok else 1)


if __name__ == "__main__":
    main()
