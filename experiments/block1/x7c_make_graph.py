"""
x7c_make_graph.py -- block 1, X7c: the Task B graph plus the Mondo disease hierarchy as context.

X7 (split x7b, whole new diseases) found that no model predicts the indications of a disease never seen in
training, although 83.1% of those test pairs have a Mondo parent/child among the same drug's training
indications: the Task B graph has phenotypes and genes of the diseases but no disease-disease edge. X7c adds
the hierarchy as context and asks whether a new disease becomes predictable.

Edges added (relation DISEASE_ISA, child -> ancestor): for every Disease node of the Task B graph, an edge
to each of its NEAREST Mondo ancestors that is itself a Disease node of the graph (a BFS up the transitively
reduced Mondo DAG of X0a that stops at the first graph disease on each path). This is the transitive
reduction of the hierarchy induced on the graph's diseases, so a disease is one hop from its closest known
relative even when the Mondo classes in between are not in the graph. The target relation (TREATS) and every
other edge are copied unchanged; the split is still read from experiments/block1/splits/x7b_TREATS.tsv.gz
by entity name, so train/val/test pairs are exactly those of X7.

Output (git-ignored cache): experiments/block1/cache/pkt_taskB_treats_mondo.tsv.zip + a report .md
Usage (from the repository root):
    python experiments/block1/x7c_make_graph.py            # build
    python experiments/block1/x7c_make_graph.py --check    # requirements only
"""
import argparse
import datetime
import os
import sys
import time
import zipfile
from collections import deque

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from x0a_distance_curve import E1, MONDO_CACHE, ROOT, Checks, Hierarchy, sha256  # noqa: E402

TASK = "TREATS"
OUT = "experiments/block1/cache/pkt_taskB_treats_mondo.tsv.zip"
REPORT = "experiments/block1/cache/pkt_taskB_treats_mondo_report.md"
REL = "DISEASE_ISA"
PREFIX = "Disease::"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    os.chdir(ROOT)
    t0 = time.time()
    chk = Checks()
    tsv = E1[TASK]["tsv"]
    chk.add("task graph", os.path.exists(tsv), tsv)
    chk.add("Mondo cache of X0a", os.path.exists(MONDO_CACHE), MONDO_CACHE)
    if args.check or not chk.ok:
        print(f"[x7c] CHECK: {'ALL OK' if chk.ok else 'FAILED'}")
        sys.exit(0 if chk.ok else 1)

    g = pd.read_csv(tsv, sep="\t", dtype=str, compression="zip")
    cols = list(g.columns)
    if REL in set(g[cols[1]]):
        sys.exit(f"[x7c] the task graph already has a {REL} relation")
    nodes = pd.unique(pd.concat([g[cols[0]], g[cols[2]]]))
    dis = sorted(n for n in nodes if n.startswith(PREFIX))
    mid = {d: d[len(PREFIX):] for d in dis}
    in_graph = set(mid.values())
    H = Hierarchy(pd.read_csv(MONDO_CACHE, sep="\t", dtype=str))
    G = H.g

    edges = []
    for d in dis:
        m = mid[d]
        if m not in G:
            continue
        seen, q = {m}, deque(G.successors(m))   # successors = parents (edges child -> ancestor)
        while q:
            a = q.popleft()
            if a in seen:
                continue
            seen.add(a)
            if a in in_graph:
                edges.append((d, PREFIX + a))
                continue                          # stop: anything above is reachable through a
            q.extend(G.successors(a))
    new = pd.DataFrame(edges, columns=[cols[0], cols[2]]).drop_duplicates()
    new[cols[1]] = REL
    for c in cols[3:]:
        new[c] = {"source": "Mondo (X0a cache)", "type": "Disease-Disease"}.get(c, "")
    new = new[cols]
    out = pd.concat([g, new], ignore_index=True)

    treats = g[g[cols[1]] == TASK]
    t_dis = set(treats[cols[2]])
    x7b = pd.read_csv("experiments/block1/splits/x7b_TREATS.tsv.gz", sep="\t", dtype=str)
    test_dis = set(x7b[x7b.split == "test"]["tail"])
    linked = set(new[cols[0]]) | set(new[cols[2]])
    deg = pd.concat([new[cols[0]], new[cols[2]]]).value_counts()

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tmp = OUT[:-4]
    out.to_csv(tmp, sep="\t", index=False)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(tmp, arcname=os.path.basename(tmp))
    os.remove(tmp)
    stats = {
        "graph diseases": len(dis), "graph diseases in Mondo": sum(m in G for m in mid.values()),
        f"{REL} edges added": len(new), "diseases with at least one ISA edge": len(linked),
        "TREATS diseases with an ISA edge": f"{len(t_dis & linked):,} of {len(t_dis):,}",
        "x7b test diseases with an ISA edge": f"{len(test_dis & linked):,} of {len(test_dis):,}",
        "median ISA degree (linked diseases)": float(deg.median()),
        "edges: original -> new": f"{len(g):,} -> {len(out):,}",
    }
    lines = [f"# X7c graph: Task B + Mondo hierarchy ({REL})", "",
             f"Generated {datetime.datetime.now():%F %T} by `experiments/block1/x7c_make_graph.py`.", "",
             f"- source graph: `{tsv}` (sha256 {sha256(tsv)[:16]}...)",
             f"- Mondo: X0a cache `{MONDO_CACHE}`, transitive reduction {H.stats}",
             f"- output: `{OUT}` (sha256 {sha256(OUT)})", "", "| quantity | value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in stats.items()]
    open(REPORT, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    print(f"[x7c] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
