"""
b1_split.py — train / validation / test split of the target relation read from a file (X7).

In the v1 loop the split is made by src.utils.triple_sampling (stratified by tail, seed
--split_seed) inside train_and_eval.get_dataset. Installed by train_b1.py --split_file PATH, this
module replaces it, from outside, with the assignment written in PATH (TSV with columns head, tail,
split in {train, val, test}, entities by NAME, as written by x7_make_splits.py):
  - train_and_eval.entities2id_offset is wrapped only to keep the id -> name map of the run;
  - train_and_eval.triple_sampling is replaced: every target triple is looked up by (head name,
    tail name) and goes to the split the file gives. The input order is kept inside each split. A
    target triple missing from the file, or a file pair missing from the graph, stops the run.
Everything else (graph, negatives, evaluation, selection) is the v1 code. The rest of the protocol
uses --split_seed as before (validation / test negatives), so a run differs from E1 only in the split.

The v1 tools that rebuild the split (drug_eval.get_dataset_for_drug_eval, so dump_test_ranks.py)
do not know the file: per-triple ranks of these runs need a block-1 dump (not written yet).
"""
import pandas as pd


def install(tae, path):
    df = pd.read_csv(path, sep="\t", dtype=str)
    if not {"head", "tail", "split"} <= set(df.columns) or not set(df["split"]) <= {"train", "val", "test"}:
        raise SystemExit(f"[split_file] {path}: expected columns head, tail, split in train/val/test")
    label = dict(zip(zip(df["head"], df["tail"]), df["split"]))
    v1_e2i = tae.entities2id_offset
    state = {}

    def entities2id_offset(edge_index, node_features_per_type, quiet=False):
        ent2id, nodes = v1_e2i(edge_index, node_features_per_type, quiet)
        state["id2ent"] = {v: k for k, v in ent2id.items()}
        return ent2id, nodes

    def triple_sampling(target_triplet, val_size, test_size, quiet=True, seed=42):
        id2ent = state["id2ent"]
        parts = {"train": [], "val": [], "test": []}
        missing, seen = [], set()
        for row in list(target_triplet):
            key = (id2ent[int(row[0])], id2ent[int(row[2])])
            s = label.get(key)
            if s is None:
                missing.append(key)
                continue
            seen.add(key)
            parts[s].append(row)
        extra = len(label) - len(seen)
        if missing or extra:
            raise SystemExit(f"[split_file] {path}: {len(missing)} target triples not in the file "
                             f"(e.g. {missing[:2]}), {extra} file pairs not among the target triples")
        print(f"[split_file] {path}: train {len(parts['train']):,}, val {len(parts['val']):,}, "
              f"test {len(parts['test']):,} (the --validation_size / --test_size / seed of the v1 split are not used)",
              flush=True)
        return parts["train"], parts["val"], parts["test"]

    tae.entities2id_offset = entities2id_offset
    tae.triple_sampling = triple_sampling
