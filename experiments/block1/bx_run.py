"""
bx_run.py — launcher of the block-1 training series after B1: one (task, cell, seed) per Slurm array task.

Every cell starts from the flags of an E1 run (model + task) and changes only what the cell names, so
each series is paired seed by seed (42..53, fixed split) with its E1 reference.

Experiments (pre-registrations in experiments/block1/prereg/):
  RF  replication of the Task B focal-loss finding of the thesis (E3 TREATS_v1, comp_no_focal, 5 seeds,
      exploratory): R-GCN with --alpha 1.0 --gamma 0.0 (plain cross-entropy weighting, as E3), 12 seeds.
  B2  context as supervision for the encoder-free model (b1_context.py): E1 DistMult + context triples
      in the loss, RATIO 1 and 4, on Task A and Task B.

Array index i -> EXPERIMENTS[exp]["series"][i // 12], seed index i % 12.

Usage (from the repository root, PYTHONHASHSEED=0):
    python experiments/block1/bx_run.py --exp B2 --list                       # the array layout
    python experiments/block1/bx_run.py --exp B2 --index 5 --out_dir experiments/block1/results/B2_v1
    python experiments/block1/bx_run.py --exp B2 --index 0 --epochs 10 --out_dir experiments/block1/results/_pilot_B2
Job: experiments/block1/slurm/bx_train.sbatch
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_equivalence import CARRY, FIXED  # noqa: E402

N_SEEDS = 12
E1_FOLDERS = {   # the E1 runs (as in x0a_distance_curve.E1)
    ("DTI", "rgcn"): "models/dti_pkt_taskA_dti.tsv_20260918_130755",
    ("DTI", "distmult"): "models/dti_pkt_taskA_dti.tsv_20260918_153101",
    ("TREATS", "rgcn"): "models/treats_pkt_taskB_treats.tsv_20260918_151621",
    ("TREATS", "distmult"): "models/treats_pkt_taskB_treats.tsv_distmult_20260920_212827",
}
# series: (task, cell name, model, overrides, extra flags appended after the E1 flags)
EXPERIMENTS = {
    "RF": {"series": [
        ("TREATS", "rgcn_nofocal", "rgcn", {}, ["--alpha", "1.0", "--gamma", "0.0"]),
    ]},
    "B2": {"series": [
        ("DTI", "distmult_ctx1", "distmult", {}, ["--context_loss", "1"]),
        ("DTI", "distmult_ctx4", "distmult", {}, ["--context_loss", "4"]),
        ("TREATS", "distmult_ctx1", "distmult", {}, ["--context_loss", "1"]),
        ("TREATS", "distmult_ctx4", "distmult", {}, ["--context_loss", "4"]),
    ]},
    # B3 (Task B): neighbour term (kept / removed) x optimisation recipe (E1 R-GCN / E1 DistMult), at the
    # E1 R-GCN dimensions; the fourth cell (kept, R-GCN recipe) is E1 R-GCN. DMOPT = the optimisation
    # hyperparameters of the E1 DistMult block of PKT-TREATS-best-v2b (weight decay 0.05 is the same).
    "B3": {"series": [
        ("TREATS", "rgcn_selfonly", "rgcn_selfonly", {}, []),
        ("TREATS", "rgcn_dmopt", "rgcn", {"learning_rate": 0.03, "regularization": 0.001, "grad_norm": 1,
                                          "scheduler_gamma": 0.997}, []),
        ("TREATS", "rgcn_selfonly_dmopt", "rgcn_selfonly", {"learning_rate": 0.03, "regularization": 0.001,
                                                            "grad_norm": 1, "scheduler_gamma": 0.997}, []),
    ]},
    # X7 (Task B): the thesis models retrained on the disease-group splits of x7_make_splits.py
    "X7": {"series": [
        ("TREATS", "distmult_x7a", "distmult", {}, ["--split_file", "experiments/block1/splits/x7a_TREATS.tsv.gz"]),
        ("TREATS", "rgcn_x7a", "rgcn", {}, ["--split_file", "experiments/block1/splits/x7a_TREATS.tsv.gz"]),
        ("TREATS", "distmult_x7b", "distmult", {}, ["--split_file", "experiments/block1/splits/x7b_TREATS.tsv.gz"]),
        ("TREATS", "rgcn_x7b", "rgcn", {}, ["--split_file", "experiments/block1/splits/x7b_TREATS.tsv.gz"]),
    ]},
    # X7c (Task B, split x7b): the Mondo hierarchy as context (graph from x7c_make_graph.py).
    "X7c": {"series": [
        ("TREATS", "rgcn_x7b_mondo", "rgcn", {}, ["--split_file", "experiments/block1/splits/x7b_TREATS.tsv.gz",
                                                   "--tsv", "experiments/block1/cache/pkt_taskB_treats_mondo.tsv.zip"]),
        ("TREATS", "distmult_x7b_ctx4", "distmult", {}, ["--split_file", "experiments/block1/splits/x7b_TREATS.tsv.gz",
                                                          "--context_loss", "4"]),
        ("TREATS", "distmult_x7b_mondo_ctx4", "distmult", {}, [
            "--split_file", "experiments/block1/splits/x7b_TREATS.tsv.gz",
            "--tsv", "experiments/block1/cache/pkt_taskB_treats_mondo.tsv.zip", "--context_loss", "4"]),
    ]},
    # X2 revised (Task B): the B3 cells and DistMult with a budget that does not truncate.
    "X2": {"series": [
        ("TREATS", "rgcn_long", "rgcn", {}, ["--epochs", "3000", "--patience", "300"]),
        ("TREATS", "rgcn_dmopt_long", "rgcn", {"learning_rate": 0.03, "regularization": 0.001, "grad_norm": 1,
                                               "scheduler_gamma": 0.997}, ["--epochs", "3000", "--patience", "300"]),
        ("TREATS", "rgcn_selfonly_dmopt_long", "rgcn_selfonly", {"learning_rate": 0.03, "regularization": 0.001,
                                                                 "grad_norm": 1, "scheduler_gamma": 0.997},
         ["--epochs", "3000", "--patience", "300"]),
        ("TREATS", "distmult_long", "distmult", {}, ["--epochs", "3000", "--patience", "300"]),
    ]},
    # X3: hybrid z = f + g(n) * normalised neighbour term (b1_models.HybridRGCN), g dosed by the training
    # degree (kappa) or constant (const). Task A: E1 R-GCN recipe, patience 150. Task B: the DistMult recipe
    # of B3 and the long budget of X2 (the R-GCN recipe and patience 50 truncate on Task B: B3, X2).
    "X3": {"series": [
        ("DTI", "hybrid_kappa", "hybrid_kappa", {}, ["--patience", "150"]),
        ("DTI", "hybrid_const", "hybrid_const", {}, ["--patience", "150"]),
        ("TREATS", "hybrid_kappa", "hybrid_kappa", {"learning_rate": 0.03, "regularization": 0.001, "grad_norm": 1,
                                                    "scheduler_gamma": 0.997}, ["--epochs", "3000", "--patience", "300"]),
        ("TREATS", "hybrid_const", "hybrid_const", {"learning_rate": 0.03, "regularization": 0.001, "grad_norm": 1,
                                                    "scheduler_gamma": 0.997}, ["--epochs", "3000", "--patience", "300"]),
        # the inductive case of X7 / X7c: new diseases (split x7b) with the Mondo hierarchy in the graph
        ("TREATS", "hybrid_kappa_x7b_mondo", "hybrid_kappa", {"learning_rate": 0.03, "regularization": 0.001,
                                                              "grad_norm": 1, "scheduler_gamma": 0.997},
         ["--epochs", "3000", "--patience", "300", "--split_file", "experiments/block1/splits/x7b_TREATS.tsv.gz",
          "--tsv", "experiments/block1/cache/pkt_taskB_treats_mondo.tsv.zip"]),
    ]},
    # X5 (Task A): hub control in the aggregation (b1_models.NormRGCNConv)
    "X5": {"series": [
        ("DTI", "rgcn_symnorm", "rgcn_symnorm", {}, []),
        ("DTI", "rgcn_invdeg", "rgcn_invdeg", {}, []),
    ]},
    # X1: richer decoders for the encoder-free model (b1_models.ComplexKGE), E1 DistMult config and flags
    "X1": {"series": [
        ("DTI", "complex", "complex", {}, []),
        ("DTI", "rotate", "rotate", {}, []),
        ("TREATS", "complex", "complex", {}, []),
        ("TREATS", "rotate", "rotate", {}, []),
    ]},
    # X6: NBFNet (b1_nbfnet.py, its own loop on the v1 data, sampler, loss and ranking). Task A: 12 seeds
    # (primary); Task B: 3 seeds per cell (indices 0-2 of the block only), 1000 steps per epoch, exploratory.
    "X6": {"series": [
        ("DTI", "nbfnet", "nbfnet", {}, ["--train_negative_rate", "10", "--epochs", "20", "--patience", "4"]),
        ("TREATS", "nbfnet", "nbfnet", {}, ["--train_negative_rate", "5", "--epochs", "15", "--patience", "4",
                                            "--max_steps_per_epoch", "1000"]),
        ("TREATS", "nbfnet_x7b_mondo", "nbfnet", {}, [
            "--train_negative_rate", "5", "--epochs", "15", "--patience", "4", "--max_steps_per_epoch", "1000",
            "--split_file", "experiments/block1/splits/x7b_TREATS.tsv.gz",
            "--tsv", "experiments/block1/cache/pkt_taskB_treats_mondo.tsv.zip"]),
    ],
        # seeds per cell when not N_SEEDS, as in PREREG_X6.json (read by bx_summary.py)
        "n_seeds": {("TREATS", "nbfnet"): 3, ("TREATS", "nbfnet_x7b_mondo"): 3}},
    # X6b: the 12-seed completion of X6's exploratory cell on new diseases (PREREG_X6b.json). Seeds 0-2 are copied
    # from X6_v1 (already seen when X6b was registered), seeds 3-11 are new.
    "X6b": {"series": [
        ("TREATS", "nbfnet_x7b_mondo", "nbfnet", {}, [
            "--train_negative_rate", "5", "--epochs", "15", "--patience", "4", "--max_steps_per_epoch", "1000",
            "--split_file", "experiments/block1/splits/x7b_TREATS.tsv.gz",
            "--tsv", "experiments/block1/cache/pkt_taskB_treats_mondo.tsv.zip"]),
    ]},
    # X8 (Task A): the long budget of X2 for the two E1 models (PREREG_X8.json)
    "X8": {"series": [
        ("DTI", "rgcn_long", "rgcn", {}, ["--epochs", "3000", "--patience", "300"]),
        ("DTI", "distmult_long", "distmult", {}, ["--epochs", "3000", "--patience", "300"]),
    ]},
    # B2b (Task A): message passing on top of context supervision, and more context for DistMult.
    "B2b": {"series": [
        ("DTI", "rgcn_ctx4", "rgcn", {}, ["--context_loss", "4"]),
        ("DTI", "distmult_ctx8", "distmult", {}, ["--context_loss", "8"]),
        ("DTI", "distmult_ctx16", "distmult", {}, ["--context_loss", "16"]),
    ]},
}


def e1_flags(task, model, epochs=None):
    with open(os.path.join(E1_FOLDERS[(task, model)], f"{model}_params.json"), encoding="utf-8") as f:
        params = json.load(f)
    bad = {k: params.get(k) for k, v in FIXED.items() if params.get(k, v) != v}
    if bad:
        sys.exit(f"[bx] E1 params use flags train_b1.py does not support: {bad}")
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
    ap = argparse.ArgumentParser(description="Block-1 training series: one array task.")
    ap.add_argument("--exp", required=True, choices=sorted(EXPERIMENTS))
    ap.add_argument("--index", type=int)
    ap.add_argument("--out_dir")
    ap.add_argument("--epochs", type=int, default=None, help="pilot only (out_dir under results/_pilot_*)")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    series = EXPERIMENTS[args.exp]["series"]
    if args.list:
        for j, (task, cell, model, ov, extra) in enumerate(series):
            print(f"indices {j * N_SEEDS:3d}-{(j + 1) * N_SEEDS - 1:3d}: {task} {cell} ({model}, overrides {ov}, {' '.join(extra)})")
        return
    if args.index is None or args.out_dir is None or not 0 <= args.index < len(series) * N_SEEDS:
        ap.error(f"give --index (0..{len(series) * N_SEEDS - 1}) and --out_dir")
    if args.epochs is not None and "_pilot" not in args.out_dir:
        ap.error("--epochs is for pilots: use an out_dir under experiments/block1/results/_pilot_*")
    task, cell, model, overrides, extra = series[args.index // N_SEEDS]
    k = args.index % N_SEEDS
    run_name = f"{task.lower()}_{cell}_s{k:02d}"
    runs_dir = os.path.join(args.out_dir, "runs")
    metrics = os.path.join(runs_dir, run_name, f"{model}_metrics.json")
    if os.path.exists(metrics):
        print(f"[bx] {run_name}: already finished ({metrics}), nothing to do")
        return
    if model == "nbfnet":                                                 # X6: its own training loop
        with open(os.path.join(E1_FOLDERS[(task, "rgcn")], "rgcn_params.json"), encoding="utf-8") as f:
            tsv = json.load(f)["tsv"]
        cmd = ([sys.executable, "-u", "experiments/block1/b1_nbfnet.py", "--tsv", tsv, "--task", task] + extra
               + ["--seed_offset", str(k), "--out_dir", runs_dir, "--run_name", run_name, "--deterministic"])
        if args.epochs is not None:
            cmd += ["--epochs", str(args.epochs), "--max_steps_per_epoch", "20"]
        print(f"[bx] {args.exp} {run_name}: {' '.join(cmd)}", flush=True)
        sys.exit(_shell_rc(subprocess.run(cmd, env=dict(os.environ, PYTHONHASHSEED="0")).returncode))
    import b1_models                                                      # E1 flags of the v1 model the cell derives from
    base = b1_models.REGISTRY[model].base if model in b1_models.REGISTRY else model
    cmd = ([sys.executable, "-u", "experiments/block1/train_b1.py", "--model", model] + e1_flags(task, base, args.epochs)
           + extra + ["--runs", "1", "--seed_offset", str(k), "--out_dir", runs_dir, "--run_name", run_name,
                      "--deterministic"])
    if args.epochs is not None:   # pilot: its short budget must win over a cell's own --epochs (argparse: last wins)
        cmd += ["--epochs", str(args.epochs)]
    for key, v in overrides.items():
        cmd += ["--override", f"{key}={json.dumps(v)}"]
    print(f"[bx] {args.exp} {run_name}: {' '.join(cmd)}", flush=True)
    sys.exit(_shell_rc(subprocess.run(cmd, env=dict(os.environ, PYTHONHASHSEED="0")).returncode))



def _shell_rc(rc):
    """A child killed by signal k has returncode -k: exit 128+k, as a shell would (OOM kill -> 137, SIGTERM -> 143),
    so slurm/autorequeue.sh can tell a crash from a cancellation (sys.exit(-9) would give 247)."""
    return 128 - rc if rc < 0 else rc


if __name__ == "__main__":
    main()
