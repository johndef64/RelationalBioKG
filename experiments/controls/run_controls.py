"""
run_controls.py — launcher of the control experiments: one (cell, seed) per call.

Every cell starts from the flags of an E1 run (model + task) and changes only what the cell names, so each
series is paired seed by seed (42..53, fixed split) with its E1 reference.

  context_loss    encoder-free model with 1 or 4 context triples per target edge in the loss (PREREG_B2)
  no_neighbours   R-GCN with the neighbour term removed, Task B (PREREG_B3, first cell)
  long_training   R-GCN and encoder-free model, Task B, 3000 epochs and patience 300 (PREREG_X2, E1 recipes)
  no_focal        R-GCN without the focal loss, Task B (PREREG_RF)
  lineage_split   R-GCN and encoder-free model retrained on the lineage split of Task B (PREREG_X7, split a;
                  first run lineage_split.py)

Index i of an experiment -> series[i // 12], seed index i % 12.

Usage (from the repository root):
    python experiments/controls/run_controls.py --exp context_loss --list
    PYTHONHASHSEED=0 python experiments/controls/run_controls.py --exp context_loss --index 0
    ... --epochs 5     # quick check, written under experiments/controls/runs/_pilot/
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

N_SEEDS = 12
RUNS = os.path.join("experiments", "controls", "runs")
LINEAGE = "experiments/controls/splits/lineage_TREATS.tsv.gz"
E1_FOLDERS = {
    ("DTI", "rgcn"): "models/dti_pkt_taskA_dti.tsv_20260918_130755",
    ("DTI", "distmult"): "models/dti_pkt_taskA_dti.tsv_20260918_153101",
    ("TREATS", "rgcn"): "models/treats_pkt_taskB_treats.tsv_20260918_151621",
    ("TREATS", "distmult"): "models/treats_pkt_taskB_treats.tsv_distmult_20260920_212827",
}
# E1 flags passed on unchanged.
CARRY = ["tsv", "task", "config", "epochs", "patience", "early_stopping", "min_delta",
         "validation_size", "test_size", "quiet", "evaluate_every", "negative_sampling", "negative_rate",
         "oversample_rate", "undersample_rate", "alpha", "gamma", "alpha_adv", "split_seed",
         "select_metric", "train_negative_rate", "train_negative_rate_default", "disjoint_supervision",
         "learning_rate", "dedup_eval", "warm_eval", "eval_filtered"]
# E1 flags train_control.py does not expose: they must have the value it fixes.
FIXED = {"pretrain_epochs": 0, "freeze_base": False, "dry_run": False, "rank_after_train": False,
         "detect_anomaly": False}
LONG = ["--epochs", "3000", "--patience", "300"]
# series: (task, cell name, model, extra flags appended after the E1 flags)
EXPERIMENTS = {
    "context_loss": [
        ("DTI", "distmult_ctx1", "distmult", ["--context_loss", "1"]),
        ("DTI", "distmult_ctx4", "distmult", ["--context_loss", "4"]),
        ("TREATS", "distmult_ctx1", "distmult", ["--context_loss", "1"]),
        ("TREATS", "distmult_ctx4", "distmult", ["--context_loss", "4"]),
    ],
    "no_neighbours": [("TREATS", "rgcn_selfonly", "rgcn_selfonly", [])],
    "long_training": [
        ("TREATS", "rgcn_long", "rgcn", LONG),
        ("TREATS", "distmult_long", "distmult", LONG),
    ],
    "no_focal": [("TREATS", "rgcn_nofocal", "rgcn", ["--alpha", "1.0", "--gamma", "0.0"])],
    "lineage_split": [
        ("TREATS", "distmult_lineage", "distmult", ["--split_file", LINEAGE]),
        ("TREATS", "rgcn_lineage", "rgcn", ["--split_file", LINEAGE]),
    ],
}


def e1_flags(task, model):
    with open(os.path.join(E1_FOLDERS[(task, model)], f"{model}_params.json"), encoding="utf-8") as f:
        params = json.load(f)
    bad = {k: params.get(k) for k, v in FIXED.items() if params.get(k, v) != v}
    if bad:
        sys.exit(f"[controls] E1 params use flags train_control.py does not support: {bad}")
    flags = []
    for key in CARRY:
        value = params.get(key)
        if value is None or value is False:
            continue
        flags += [f"--{key}"] if value is True else [f"--{key}", str(value)]
    return flags


def main():
    ap = argparse.ArgumentParser(description="Control experiments: one (cell, seed).")
    ap.add_argument("--exp", required=True, choices=sorted(EXPERIMENTS))
    ap.add_argument("--index", type=int)
    ap.add_argument("--epochs", type=int, default=None, help="quick check only (runs/_pilot/)")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    series = EXPERIMENTS[args.exp]
    if args.list:
        for j, (task, cell, model, extra) in enumerate(series):
            print(f"indices {j * N_SEEDS:3d}-{(j + 1) * N_SEEDS - 1:3d}: {task} {cell} ({model} {' '.join(extra)})")
        return
    if args.index is None or not 0 <= args.index < len(series) * N_SEEDS:
        ap.error(f"give --index (0..{len(series) * N_SEEDS - 1})")
    task, cell, model, extra = series[args.index // N_SEEDS]
    k = args.index % N_SEEDS
    out_dir = os.path.join(RUNS, "_pilot" if args.epochs is not None else args.exp)
    run_name = f"{task.lower()}_{cell}_s{k:02d}"
    metrics = os.path.join(out_dir, run_name, f"{model}_metrics.json")
    if os.path.exists(metrics):
        print(f"[controls] {run_name}: already finished ({metrics}), nothing to do")
        return
    import control_models
    base = control_models.REGISTRY[model].base if model in control_models.REGISTRY else model
    cmd = ([sys.executable, "-u", "experiments/controls/train_control.py", "--model", model] + e1_flags(task, base)
           + extra + ["--runs", "1", "--seed_offset", str(k), "--out_dir", out_dir, "--run_name", run_name,
                      "--deterministic"])
    if args.epochs is not None:
        cmd += ["--epochs", str(args.epochs)]
    print(f"[controls] {args.exp} {run_name}: {' '.join(cmd)}", flush=True)
    rc = subprocess.run(cmd, env=dict(os.environ, PYTHONHASHSEED="0")).returncode
    sys.exit(128 - rc if rc < 0 else rc)


if __name__ == "__main__":
    main()
