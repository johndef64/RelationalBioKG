"""
x7_heuristics.py -- block 1, X7 follow-up (exploratory): non-learned reference levels on the X7 splits.

X7 retrained DistMult and R-GCN on disease-group splits read from file (x7a: lineage split, diseases kept
warm; x7b: whole new diseases). To read their MRR one needs the floor of each split under the same ranking
rules. This script computes it with the ranking code of x0c_heuristics.py (the E1 rules, which X0c checked
against experiments/baseline_popularity.py): type-constrained pools (heads / tails of the target relation over
all splits), every known positive filtered out, rank = #candidates with score >= the true score (ties against,
"pess"), plus the expected rank under random tie-breaking ("rand"); MRR = mean over both directions.

Scores use the TRAINING target edges of the split only (no context graph, so no model input is used):
  popularity  training target degree of the candidate;
  CF-drug     score(d, t) = sum over other drugs d' of cos(d, d') T[d', t];
  CF-target   score(d, t) = sum over other targets t' of T[d, t'] cos(t', t).
On x7b a test disease has no training edge, so every score that reads it is 0 and ties with every other
unseen disease: these baselines say how much of a model's MRR could come from the drug side alone.

CPU only. Usage (from the repository root):
    python experiments/block1/x7_heuristics.py --out_dir experiments/block1/results/X7heur_v1
"""
import argparse
import datetime
import json
import os
import socket
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from x0c_heuristics import rank_block  # noqa: E402  (same ranking rule as X0c / E1)

SPLITS = {"x7a": "experiments/block1/splits/x7a_TREATS.tsv.gz",
          "x7b": "experiments/block1/splits/x7b_TREATS.tsv.gz"}


def evaluate(score_fn, test, pools, positives, batch=256):
    out = {}
    for mode in ("tail", "head"):
        pool = pools[mode]
        cidx = {c: i for i, c in enumerate(pool)}
        anchors = test[:, 0] if mode == "tail" else test[:, 1]
        truth = test[:, 1] if mode == "tail" else test[:, 0]
        pess = np.full(len(test), np.nan)
        rand = np.full(len(test), np.nan)
        uniq = np.unique(anchors)
        for s in range(0, len(uniq), batch):
            ub = uniq[s:s + batch]
            S = score_fn(mode, ub)
            row_of = {a: i for i, a in enumerate(ub.tolist())}
            sel = np.where(np.isin(anchors, ub))[0]
            sel = np.array([i for i in sel if truth[i] in cidx], dtype=int)
            if not len(sel):
                continue
            Sb = S[np.array([row_of[a] for a in anchors[sel]])]
            ti = np.array([cidx[x] for x in truth[sel]])
            fr, fc = [], []
            for b, i in enumerate(sel):
                for k in positives[mode].get(anchors[i], ()):
                    j = cidx.get(k)
                    if j is not None and k != truth[i]:
                        fr.append(b)
                        fc.append(j)
            p, r = rank_block(Sb, ti, np.array(fr, dtype=int), np.array(fc, dtype=int))
            pess[sel], rand[sel] = p, r
        out[mode] = (pess, rand)
    return out


def mrr(a, b=None):
    x = a if b is None else np.r_[a, b]
    x = x[~np.isnan(x)]
    return float((1.0 / x).mean()) if len(x) else float("nan")


def run_split(name, path):
    df = pd.read_csv(ROOT / path, sep="\t")
    heads = np.array(sorted(df["head"].unique()), dtype=object)
    tails = np.array(sorted(df["tail"].unique()), dtype=object)
    hpos = {h: i for i, h in enumerate(heads)}
    tpos = {t: i for i, t in enumerate(tails)}
    tr = df[df.split == "train"]
    te = df[df.split == "test"][["head", "tail"]].to_numpy(dtype=object)
    T = np.zeros((len(heads), len(tails)), dtype=np.float32)
    T[[hpos[h] for h in tr["head"]], [tpos[t] for t in tr["tail"]]] = 1.0
    positives = {"tail": defaultdict(set), "head": defaultdict(set)}
    for h, t in df[["head", "tail"]].itertuples(index=False):
        positives["tail"][h].add(t)
        positives["head"][t].add(h)
    deg_t, deg_h = T.sum(0), T.sum(1)
    nr = np.linalg.norm(T, axis=1, keepdims=True)
    Tn = T / np.where(nr > 0, nr, 1.0)
    S_drug = Tn @ Tn.T
    np.fill_diagonal(S_drug, 0.0)
    nc = np.linalg.norm(T, axis=0, keepdims=True)
    Tc = T / np.where(nc > 0, nc, 1.0)
    S_tgt = Tc.T @ Tc
    np.fill_diagonal(S_tgt, 0.0)
    CFd = S_drug @ T
    CFt = T @ S_tgt
    del S_tgt
    pools = {"tail": tails.tolist(), "head": heads.tolist()}

    def fn(kind):
        def f(mode, anchors):
            if kind == "popularity":
                d = deg_t if mode == "tail" else deg_h
                return np.tile(d, (len(anchors), 1))
            M = CFd if kind == "CF-drug" else CFt
            if mode == "tail":
                return M[[hpos[a] for a in anchors]]
            return M[:, [tpos[a] for a in anchors]].T
        return f

    test_tail_unseen = float(np.mean(deg_t[[tpos[t] for t in te[:, 1]]] == 0))
    res = {"split": name, "file": path, "n_train": int(len(tr)), "n_test": int(len(te)),
           "n_heads": int(len(heads)), "n_tails": int(len(tails)),
           "test_diseases_without_training_edge": test_tail_unseen, "heuristics": {}}
    for kind in ("popularity", "CF-drug", "CF-target"):
        r = evaluate(fn(kind), te, pools, positives)
        res["heuristics"][kind] = {
            "MRR_pess": mrr(r["tail"][0], r["head"][0]), "MRR_rand": mrr(r["tail"][1], r["head"][1]),
            "MRR_tail_pess": mrr(r["tail"][0]), "MRR_head_pess": mrr(r["head"][0]),
            "MRR_tail_rand": mrr(r["tail"][1]), "MRR_head_rand": mrr(r["head"][1])}
        print(f"[x7h] {name} {kind}: {res['heuristics'][kind]}", flush=True)
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_dir", required=True)
    a = p.parse_args()
    os.chdir(ROOT)
    out = Path(a.out_dir)
    if (out / "COMPLETE").exists():
        raise SystemExit(f"[x7h] {out} is COMPLETE: use a new version")
    (out / "summary").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[x7h] {datetime.datetime.now():%F %T} on {socket.gethostname()}", flush=True)
    allres = [run_split(k, v) for k, v in SPLITS.items()]
    (out / "summary" / "x7_heuristics.json").write_text(json.dumps(allres, indent=2))
    lines = ["# X7 follow-up: non-learned reference levels on the X7 splits (exploratory)", "",
             "Ranking rules of X0c / E1 (type-constrained pools, filtered, ties against = `pess`; random ties = `rand`).",
             "Scores read only the training target edges of each split. Not pre-registered.", "",
             "| split | heuristic | MRR (pess) | MRR (rand) | tail (pess) | head (pess) |", "|---|---|---|---|---|---|"]
    for r in allres:
        for k, v in r["heuristics"].items():
            lines.append(f"| {r['split']} | {k} | {v['MRR_pess']:.3f} | {v['MRR_rand']:.3f} | "
                         f"{v['MRR_tail_pess']:.3f} | {v['MRR_head_pess']:.3f} |")
    lines += ["", "| split | train | test | heads | tails | test diseases with no training edge |", "|---|---|---|---|---|---|"]
    for r in allres:
        lines.append(f"| {r['split']} | {r['n_train']:,} | {r['n_test']:,} | {r['n_heads']:,} | {r['n_tails']:,} | "
                     f"{r['test_diseases_without_training_edge']:.1%} |")
    (out / "summary" / "x7_heuristics.md").write_text("\n".join(lines) + "\n")
    (out / "MANIFEST.md").write_text(f"# X7heur v1\n\n- {datetime.datetime.now():%F %T} on {socket.gethostname()}, "
                                     f"{time.time() - t0:.0f}s\n- code: experiments/block1/x7_heuristics.py\n")
    (out / "COMPLETE").write_text("")
    print(f"[x7h] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
