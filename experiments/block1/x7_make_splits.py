"""
x7_make_splits.py — X7: Task B splits by disease group, written as files (CPU only, no training).

Phase A (X0a) measured that 25.5% of the E1 test indications are a Mondo parent or child of an
indication the same drug has in training, and 46.9% lie within 2 steps. X7 asks how much of Task B
is memory of the disease hierarchy, by retraining on splits that remove it:

  (a) lineage split (diseases kept warm, as in E1): for every drug, its indications are grouped into lineage components (two
      indications are linked when one is a Mondo ancestor of the other, transitively), and whole
      components go to train, validation or test. No test indication then has an ancestor or a
      descendant among the training indications of the same drug. Siblings (common ancestor only)
      may still be split, as in the "collateral" stratum of X0a.
  (b) disease split: whole diseases, with all their indications, go to train, validation or test
      (the case of a new disease: a test disease has no training indication at all).

Groups are shuffled with seed 42 and filled greedily up to the E1 proportions (validation 10%, test
20% of the target edges). Output, one row per unique (drug, disease) pair:
    experiments/block1/splits/x7{a,b}_TREATS.tsv.gz   columns head, tail, split (train/val/test)
    experiments/block1/splits/x7_TREATS_report.md     sizes, leakage checks, cold drugs/diseases
Pairs are written by entity NAME, not by id, so the files do not depend on the entity indexing.
Reading them in training needs a --split_file option in train_b1.py (to be added; not used yet).

Usage (from the repository root): python experiments/block1/x7_make_splits.py [--check]
Needs: the Task B graph and the Mondo cache of X0a (experiments/block1/cache/mondo_rdf_type_edges.tsv).
"""
import argparse
import datetime
import os
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from x0a_distance_curve import E1, MONDO_CACHE, Checks, Hierarchy, sha256  # noqa: E402

TASK = "TREATS"
SEED = 42
VAL, TEST = 0.1, 0.2
OUT = os.path.join(HERE, "splits")


def mid(e):
    return e.split("::", 1)[-1]


def assign(groups, sizes, rng):
    """groups: list of lists of pair indices. Greedy fill of test, then val, the rest train."""
    order = rng.permutation(len(groups))
    total = sum(sizes)
    target = {"test": TEST * total, "val": VAL * total}
    filled = {"test": 0, "val": 0}
    split = {}
    for gi in order:
        n = len(groups[gi])
        dest = "train"
        for s in ("test", "val"):
            if filled[s] + n <= target[s] * 1.001:
                dest = s
                break
        filled[dest] = filled.get(dest, 0) + n
        for i in groups[gi]:
            split[i] = dest
    return [split[i] for i in range(len(sizes))]


def union_find(n):
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return find, union


def main():
    ap = argparse.ArgumentParser(description="X7 split files for Task B.")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    os.chdir(ROOT)
    t0 = time.time()
    chk = Checks()
    tsv = E1[TASK]["tsv"]
    chk.add("task graph", os.path.exists(tsv), tsv)
    chk.add("Mondo cache of X0a", os.path.exists(MONDO_CACHE), MONDO_CACHE)
    if args.check or not chk.ok:
        print(f"[x7] CHECK: {'ALL OK' if chk.ok else 'FAILED'}")
        sys.exit(0 if chk.ok else 1)

    g = pd.read_csv(tsv, sep="\t", dtype=str, usecols=[0, 1, 2], compression="zip")
    g.columns = ["head", "interaction", "tail"]
    t = g[g.interaction == TASK][["head", "tail"]]
    n_raw = len(t)
    pairs = t.drop_duplicates().sort_values(["head", "tail"]).reset_index(drop=True)
    print(f"[x7] {n_raw:,} {TASK} edges, {len(pairs):,} unique pairs, {pairs['head'].nunique():,} drugs, "
          f"{pairs['tail'].nunique():,} diseases", flush=True)
    H = Hierarchy(pd.read_csv(MONDO_CACHE, sep="\t", dtype=str))

    def lineal(a, b):
        return a in H and b in H and (b in H.up(a) or a in H.up(b))

    # ---- (a) lineage components per drug ----
    groups_a = []
    for drug, idx in pairs.groupby("head").indices.items():
        idx = list(idx)
        dis = [mid(pairs.at[i, "tail"]) for i in idx]
        find, union = union_find(len(idx))
        for x in range(len(idx)):
            for y in range(x + 1, len(idx)):
                if lineal(dis[x], dis[y]):
                    union(x, y)
        comp = defaultdict(list)
        for x in range(len(idx)):
            comp[find(x)].append(idx[x])
        groups_a += sorted(comp.values())
    # ---- (b) whole diseases ----
    groups_b = [sorted(v) for _, v in sorted(pairs.groupby("tail").indices.items())]

    lines = [f"# X7 split files — {TASK}\n",
             f"Generated {datetime.datetime.now():%F %T} by `experiments/block1/x7_make_splits.py` (seed {SEED}, "
             f"target proportions val {VAL}, test {TEST}). Task graph `{tsv}` (sha256 {sha256(tsv)[:16]}…); "
             f"{n_raw:,} edges, {len(pairs):,} unique (drug, disease) pairs. Mondo: {H.stats}.\n",
             "| split | groups | train | val | test | test pairs with a lineal relative in train (same drug) | "
             "test drugs with no train indication | test diseases with no train indication |",
             "|---|---|---|---|---|---|---|---|"]
    os.makedirs(OUT, exist_ok=True)
    for name, groups in (("x7a", groups_a), ("x7b", groups_b)):
        rng = np.random.default_rng(SEED)
        split = assign(groups, [1] * len(pairs), rng)
        moved = 0
        if name == "x7a":
            # As in the E1 split (src/utils.triple_sampling, stratified by tail), every disease keeps at
            # least one indication in train: otherwise (a) would mix the hierarchy question with unseen
            # diseases, which is the question of (b). For a disease with no training pair, the smallest
            # group that contains it moves to train (whole group, so the lineage constraint still holds).
            group_of = {i: gi for gi, g in enumerate(groups) for i in g}
            tails = pairs["tail"].values
            while True:
                in_train = {tails[i] for i in range(len(pairs)) if split[i] == "train"}
                cold = sorted({tails[i] for i in range(len(pairs)) if split[i] != "train"} - in_train)
                if not cold:
                    break
                for d in cold:
                    cand = sorted({group_of[i] for i in range(len(pairs)) if tails[i] == d and split[i] != "train"},
                                  key=lambda gi: (len(groups[gi]), gi))
                    if not cand:          # already moved with the group of another cold disease
                        continue
                    for i in groups[cand[0]]:
                        if split[i] != "train":
                            split[i] = "train"
                            moved += 1
            print(f"[x7] x7a: {moved} pairs moved to train so that every disease keeps a training indication", flush=True)
        df = pairs.assign(split=split)
        tr = df[df.split == "train"]
        te = df[df.split == "test"]
        train_by_drug = tr.groupby("head")["tail"].apply(lambda s: {mid(x) for x in s}).to_dict()
        leak = sum(any(lineal(mid(d), k) for k in train_by_drug.get(h, ())) for h, d in zip(te["head"], te["tail"]))
        cold_drugs = len(set(te["head"]) - set(tr["head"]))
        cold_dis = len(set(te["tail"]) - set(tr["tail"]))
        counts = df.split.value_counts()
        lines.append(f"| {name} | {len(groups):,} | {counts.get('train', 0):,} | {counts.get('val', 0):,} | "
                     f"{counts.get('test', 0):,} | {leak:,} ({leak / max(1, len(te)):.1%}) | "
                     f"{cold_drugs:,} of {te['head'].nunique():,} | {cold_dis:,} of {te['tail'].nunique():,} |")
        if name == "x7a":
            chk.add("x7a: no test pair has a lineal relative in train for the same drug", leak == 0, f"{leak}")
            chk.add("x7a: every test disease has a training indication (as in E1)", cold_dis == 0, f"{cold_dis}; {moved} pairs moved to train")
        if name == "x7b":
            chk.add("x7b: every test disease is absent from train", cold_dis == te["tail"].nunique(), "")
        path = os.path.join(OUT, f"{name}_{TASK}.tsv.gz")
        df.to_csv(path, sep="\t", index=False, compression="gzip")
        print(f"[x7] {name}: {dict(counts)} -> {path} (leak {leak}, cold drugs {cold_drugs}, cold diseases {cold_dis})", flush=True)
    lines += ["", "Reference (E1 random edge split, X0a v1): 25.5% of the test pairs are a Mondo parent/child of a "
              "training indication of the same drug, 46.9% within 2 steps.", "",
              "## Checks", ""] + [f"- [{'PASS' if p else 'FAIL'}] {n}" + (f" — {d}" if d else "") for n, p, d in chk.rows]
    with open(os.path.join(OUT, f"x7_{TASK}_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[x7] done in {time.time() - t0:.0f}s ({'all checks passed' if chk.ok else 'SOME CHECKS FAILED'})")
    sys.exit(0 if chk.ok else 1)


if __name__ == "__main__":
    main()
