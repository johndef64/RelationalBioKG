"""
redundancy_mondo.py — how close are the Task B test indications to the training indications of the same drug?

For every test pair of the E1 split, the distance in the Mondo hierarchy (transitive reduction of the rdf:type DAG)
between the test disease and the nearest training indication of the same drug. A connection through a common
ancestor counts only if that ancestor has at most --max_lca_desc descendants, so that top-level groupings do not
connect everything. Reports the share of ALL test pairs within k steps (thesis: 25.5% within 1, 46.9% within 2).

Input: a Task B rank dump (pairs and cold-start flags of the test set) and the E1 parameters of the same run.
Usage (from the repository root): PYTHONHASHSEED=0 python experiments/controls/redundancy_mondo.py
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
from mondo import EDGES_ZIP, MONDO_CACHE, Hierarchy, extract_mondo, mondo_id  # noqa: E402

TSV = "dataset/PKT_subgraphs/pkt_taskB_treats.tsv.zip"
E1 = "models/treats_pkt_taskB_treats.tsv_distmult_20260920_212827"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max_lca_desc", type=int, default=250)
    ap.add_argument("--out", default="experiments/controls/results/redundancy_mondo.md")
    args = ap.parse_args()
    os.chdir(ROOT)
    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit("[!] PYTHONHASHSEED=0 is required: the split depends on the entity indexing of E1")
    import drug_eval
    with open(os.path.join(E1, "distmult_params.json"), encoding="utf-8") as f:
        p = json.load(f)
    out = drug_eval.get_dataset_for_drug_eval(TSV, "TREATS", float(p["validation_size"]), float(p["test_size"]), True,
                                              int(p["split_seed"]), float(p["undersample_rate"]))
    id2ent = {v: k for k, v in out[10].items()}
    known = defaultdict(set)
    deg = Counter()
    for h, _, t in out[4].tolist():
        known[id2ent[h]].add(mondo_id(id2ent[t]))
        deg[id2ent[h]] += 1
    test = [(id2ent[h], id2ent[t]) for h, _, t in out[8].tolist()]
    ref = pd.read_csv(os.path.join(E1, "ranks", "test_ranks_TREATS_run0.csv"), usecols=["head", "tail", "cold_start"])
    if Counter(test) != Counter(zip(ref["head"], ref["tail"])):
        sys.exit("[!] the rebuilt test set is not the one of the rank dump")
    cold = dict(zip(zip(ref["head"], ref["tail"]), ref["cold_start"].astype(str).str.lower().eq("true")))
    H = Hierarchy(extract_mondo(EDGES_ZIP, MONDO_CACHE))
    d = []
    for h, t in test:
        m = mondo_id(t)
        usable = not cold[(h, t)] and deg[h] > 0 and m in H
        d.append(H.distance(m, known.get(h, ()), args.max_lca_desc)[0] if usable else -1)
    d = np.array(d)
    L = [f"# Distance of the Task B test indications from the training indications of the same drug\n",
         f"{len(test):,} test pairs, E1 split; common ancestors with at most {args.max_lca_desc} descendants.\n",
         "| steps | test pairs | share |", "|---|---:|---:|"]
    for k in (1, 2, 3, 4, 6):
        n = int(((d > 0) & (d <= k)).sum())
        L.append(f"| <= {k} | {n:,} | {n / len(test):.1%} |")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
