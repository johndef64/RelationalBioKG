"""
lineage_split.py — Task B split that removes the disease hierarchy from training (CPU only).

For every drug, its indications are grouped into lineage components (two indications are linked when one is a Mondo
ancestor of the other, transitively), and whole components go to train, validation or test. No test indication then
has an ancestor or a descendant among the training indications of the same drug; siblings may still be split. Every
disease keeps at least one training indication, as in the E1 split. Groups are shuffled with seed 42 and filled up to
the E1 proportions (validation 10%, test 20%).

Output: experiments/controls/splits/lineage_TREATS.tsv.gz (head, tail, split; entities by name). Not distributed:
regenerate it with this script.
Usage (from the repository root): python experiments/controls/lineage_split.py
"""
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from mondo import EDGES_ZIP, MONDO_CACHE, Hierarchy, extract_mondo, mondo_id as mid  # noqa: E402

TASK = "TREATS"
TSV = "dataset/PKT_subgraphs/pkt_taskB_treats.tsv.zip"
SEED = 42
VAL, TEST = 0.1, 0.2
OUT = os.path.join("experiments", "controls", "splits")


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
    os.chdir(ROOT)
    g = pd.read_csv(TSV, sep="\t", dtype=str, usecols=[0, 1, 2], compression="zip")
    g.columns = ["head", "interaction", "tail"]
    pairs = g[g.interaction == TASK][["head", "tail"]].drop_duplicates().sort_values(["head", "tail"]).reset_index(drop=True)
    H = Hierarchy(extract_mondo(EDGES_ZIP, MONDO_CACHE))

    def lineal(a, b):
        return a in H and b in H and (b in H.up(a) or a in H.up(b))

    groups = []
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
        groups += sorted(comp.values())
    split = assign(groups, [1] * len(pairs), np.random.default_rng(SEED))
    # every disease keeps a training indication: the smallest group that contains it moves to train
    moved = 0
    group_of = {i: gi for gi, gr in enumerate(groups) for i in gr}
    tails = pairs["tail"].values
    while True:
        in_train = {tails[i] for i in range(len(pairs)) if split[i] == "train"}
        cold = sorted({tails[i] for i in range(len(pairs)) if split[i] != "train"} - in_train)
        if not cold:
            break
        for d in cold:
            cand = sorted({group_of[i] for i in range(len(pairs)) if tails[i] == d and split[i] != "train"},
                          key=lambda gi: (len(groups[gi]), gi))
            if not cand:
                continue
            for i in groups[cand[0]]:
                if split[i] != "train":
                    split[i] = "train"
                    moved += 1
    df = pairs.assign(split=split)
    tr, te = df[df.split == "train"], df[df.split == "test"]
    train_by_drug = tr.groupby("head")["tail"].apply(lambda s: {mid(x) for x in s}).to_dict()
    leak = sum(any(lineal(mid(d), k) for k in train_by_drug.get(h, ())) for h, d in zip(te["head"], te["tail"]))
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"lineage_{TASK}.tsv.gz")
    df.to_csv(path, sep="\t", index=False, compression="gzip")
    print(f"[lineage] {dict(df.split.value_counts())}; {moved} pairs moved to train; test pairs with a lineal relative "
          f"in train: {leak}; cold test diseases: {len(set(te['tail']) - set(tr['tail']))} -> {path}")
    if leak:
        sys.exit("[lineage] FAILED: the split leaks")


if __name__ == "__main__":
    main()
