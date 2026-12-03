"""
b1_run.py — B1: one cell x one seed of the R-GCN 2 x 2 (gate x dimension), with the E1 flags.

Plan: future_works/04_TODO_blocco1.md, section 4 (B1). Pre-registration:
experiments/block1/prereg/PREREG_B1.json (written before any B1 result).

Cells (the fourth, no gate at the E1 dimensions, is E1 R-GCN itself, not retrained):
    rgcn_d400   v1 R-GCN, embedding and output at 400 (as the E1 DistMult)
    gate_e1dim  R-GCN with the ReZero gate (b1_models.rgcn_gate), E1 dimensions (input 200, output 128)
    gate_d400   R-GCN with the ReZero gate, 400 / 400

Every flag except the model and the overrides is read from the E1 R-GCN params of the task, so a
cell differs from E1 only in what the cell names. The seed index k (0..11) gives seed 42 + k on the
fixed E1 split (train_b1.py --runs 1 --seed_offset k), so the series is paired seed by seed with E1.

Usage (from the repository root, PYTHONHASHSEED=0):
    python experiments/block1/b1_run.py --task TREATS --cell gate_d400 --seed_index 0 --out_dir experiments/block1/results/B1_v1
    ... --index 26        # Slurm array: cell = CELLS[index // 12], seed index = index % 12
    ... --epochs 10       # pilot (memory / speed), only into results/_pilot_B1 (git-ignored)
Job: experiments/block1/slurm/b1_train.sbatch
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_equivalence import CARRY, E1_RGCN, FIXED  # noqa: E402

N_SEEDS = 12
D400 = {"mlp_out_layer": 400, "layer_0": 400}
CELLS = {
    "rgcn_d400": ("rgcn", D400),
    "gate_e1dim": ("rgcn_gate", {}),
    "gate_d400": ("rgcn_gate", D400),
}
CELL_ORDER = list(CELLS)


def e1_flags(task, epochs=None):
    with open(os.path.join(E1_RGCN[task], "rgcn_params.json"), encoding="utf-8") as f:
        params = json.load(f)
    bad = {k: params.get(k) for k, v in FIXED.items() if params.get(k, v) != v}
    if bad:
        sys.exit(f"[b1] E1 params use flags train_b1.py does not support: {bad}")
    flags = []
    for key in CARRY:
        if key == "model":
            continue
        value = epochs if (key == "epochs" and epochs is not None) else params.get(key)
        if value is None or value is False:
            continue
        flags += [f"--{key}"] if value is True else [f"--{key}", str(value)]
    return flags


def main():
    ap = argparse.ArgumentParser(description="B1: one cell x one seed.")
    ap.add_argument("--task", required=True, choices=sorted(E1_RGCN))
    ap.add_argument("--cell", choices=CELL_ORDER)
    ap.add_argument("--seed_index", type=int)
    ap.add_argument("--index", type=int, help="array index: cell = CELLS[index // 12], seed = index % 12")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--epochs", type=int, default=None, help="pilot only")
    ap.add_argument("--no_deterministic", action="store_true")
    args = ap.parse_args()
    if args.index is not None:
        args.cell, args.seed_index = CELL_ORDER[args.index // N_SEEDS], args.index % N_SEEDS
    if args.cell is None or args.seed_index is None or not 0 <= args.seed_index < N_SEEDS:
        ap.error("give --cell and --seed_index (0..11), or --index (0..35)")
    if args.epochs is not None and "_pilot" not in args.out_dir:
        ap.error("--epochs is for pilots: use an out_dir under experiments/block1/results/_pilot_B1")

    model, overrides = CELLS[args.cell]
    run_name = f"{args.task.lower()}_{args.cell}_s{args.seed_index:02d}"
    runs_dir = os.path.join(args.out_dir, "runs")
    metrics = os.path.join(runs_dir, run_name, f"{model}_metrics.json")
    if os.path.exists(metrics):
        print(f"[b1] {run_name}: already finished ({metrics}), nothing to do")
        return
    cmd = ([sys.executable, "-u", "experiments/block1/train_b1.py", "--model", model] + e1_flags(args.task, args.epochs)
           + ["--runs", "1", "--seed_offset", str(args.seed_index), "--out_dir", runs_dir, "--run_name", run_name]
           + ([] if args.no_deterministic else ["--deterministic"]))
    for k, v in overrides.items():
        cmd += ["--override", f"{k}={json.dumps(v)}"]
    # a run interrupted by preemption leaves a folder without metrics: train_b1.py accepts it and
    # retrains the seed from the start (the v1 loop has no mid-run resume)
    print(f"[b1] {run_name}: {' '.join(cmd)}", flush=True)
    rc = subprocess.run(cmd, env=dict(os.environ, PYTHONHASHSEED="0")).returncode
    sys.exit(rc)


if __name__ == "__main__":
    main()
