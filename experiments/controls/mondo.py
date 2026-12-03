"""
mondo.py — the Mondo disease hierarchy of the PheKnowLator release (rdf:type edges between Mondo classes).

Extracted once from dataset/PKT/edges.zip (analysis/pkt_source.py downloads it) into a local cache.
"""
import os
import time

import pandas as pd

EDGES_ZIP = "dataset/PKT/edges.zip"
MONDO_CACHE = "experiments/controls/cache/mondo_rdf_type_edges.tsv"
RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"


def extract_mondo(edges_zip, cache):
    """Stream the raw graph once; keep rdf:type edges between two Mondo classes (child, ancestor)."""
    if os.path.isfile(cache):
        e = pd.read_csv(cache, sep="\t", dtype=str)
        print(f"[i] Mondo hierarchy from cache {cache}: {len(e):,} edges", flush=True)
        return e
    import ijson
    import zipfile
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    z = zipfile.ZipFile(edges_zip)
    name = [n for n in z.namelist() if n.endswith(".json")][0]
    rows, n, t0 = [], 0, time.time()
    with z.open(name) as f:
        for e in ijson.items(f, "item"):
            n += 1
            if n % 1_000_000 == 0:
                print(f"[i]   {n / 1e6:.0f}M edges read, {len(rows):,} Mondo rdf:type kept "
                      f"({time.time() - t0:.0f}s)", flush=True)
            if e.get("predicate_uri") != RDF_TYPE:
                continue
            s, t = e["source_uri"], e["target_uri"]
            if "/MONDO_" in s and "/MONDO_" in t:
                rows.append((s.rsplit("/", 1)[-1], t.rsplit("/", 1)[-1]))
    e = pd.DataFrame(rows, columns=["child", "ancestor"]).drop_duplicates()
    e.to_csv(cache + ".part", sep="\t", index=False)
    os.replace(cache + ".part", cache)
    print(f"[i] Mondo hierarchy: {n:,} edges read, {len(e):,} kept -> {cache}", flush=True)
    return e


class Hierarchy:
    """Transitive reduction of the Mondo rdf:type DAG, with up-distances and descendant counts."""

    def __init__(self, edges):
        import networkx as nx
        self.nx = nx
        g = nx.DiGraph()
        g.add_edges_from((c, a) for c, a in zip(edges["child"], edges["ancestor"]) if c != a)
        self.stats = {"Mondo classes": g.number_of_nodes(), "rdf:type edges (raw)": g.number_of_edges()}
        cyc = [c for c in nx.strongly_connected_components(g) if len(c) > 1]
        if cyc:  # declared, not silently fixed: members of a cycle are made incomparable
            members = set().union(*cyc)
            g.remove_edges_from([(u, v) for u, v in list(g.edges()) if u in members and v in members
                                 and any(u in c and v in c for c in cyc)])
        self.stats["cycles removed (SCCs > 1)"] = len(cyc)
        t0 = time.time()
        self.g = nx.transitive_reduction(g)
        self.stats["edges after transitive reduction"] = self.g.number_of_edges()
        print(f"[i] Mondo DAG: {self.stats} ({time.time() - t0:.0f}s)", flush=True)
        self._up, self._ndesc = {}, {}

    def __contains__(self, x):
        return x in self.g

    def up(self, x):
        """{ancestor (self included): fewest steps up}."""
        if x not in self._up:
            self._up[x] = self.nx.single_source_shortest_path_length(self.g, x)
        return self._up[x]

    def ndesc(self, a):
        if a not in self._ndesc:
            self._ndesc[a] = len(self.nx.ancestors(self.g, a))  # edges child -> ancestor
        return self._ndesc[a]

    def distance(self, m, others, max_lca_desc):
        """(capped distance, kind, nearest known, lca, lca descendants, uncapped distance)."""
        um = self.up(m)
        best, best_any = None, None
        for k in others:
            if k not in self.g:
                continue
            uk = self.up(k)
            for a in um.keys() & uk.keys():
                d = um[a] + uk[a]
                lineal = a == m or a == k
                if best_any is None or d < best_any:
                    best_any = d
                if not lineal and self.ndesc(a) > max_lca_desc:
                    continue
                kind = ("descendant of a known indication" if a == k else
                        "ancestor of a known indication" if a == m else "collateral (common ancestor)")
                cand = (d, 0 if lineal else 1, kind, k, a)
                if best is None or cand[:2] < best[:2]:
                    best = cand
        if best is None:
            return -1, "no connection", "", "", -1, -1 if best_any is None else best_any
        return best[0], best[2], best[3], best[4], self.ndesc(best[4]), best_any


def mondo_id(e):
    """Disease::MONDO_0000727 -> MONDO_0000727"""
    return e.split("::", 1)[-1]
