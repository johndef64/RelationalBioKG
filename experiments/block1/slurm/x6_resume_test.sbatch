#!/bin/bash
# X6 resume test (2026-11-19, after the node failure of the morning): b1_nbfnet.py must give the same run when it is
# interrupted after an epoch and restarted. Run A: 3 short epochs uninterrupted. Run B: stopped after epoch 2
# (--stop_after_epoch, the state is in nbfnet_resume.pt), then restarted with the same command. A and B must have
# identical metrics (train time aside) and identical per-triple test ranks.
#     sbatch experiments/block1/slurm/x6_resume_test.sbatch
#SBATCH --job-name=x6resume
#SBATCH --output=experiments/block1/slurm/%x-%j.out
#SBATCH --error=experiments/block1/slurm/%x-%j.out
#SBATCH --qos=low
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
set -u
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[ -f experiments/block1/b1_nbfnet.py ] || { echo "[resume-test] submit from the repository root"; exit 2; }
if [ -f experiments/block1/slurm/site_env.sh ]; then
  source experiments/block1/slurm/site_env.sh
else
  source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate gnn
fi
export PKT_SKIP_CONDA=1 PYTHONHASHSEED=0
OUT=experiments/block1/results/_pilot_X6resume/runs
rm -rf "$OUT"; mkdir -p "$OUT"
COMMON="--tsv dataset/PKT_subgraphs/pkt_taskA_dti.tsv.zip --task DTI --train_negative_rate 10 --epochs 3 --patience 4 --max_steps_per_epoch 5 --seed_offset 0 --out_dir $OUT --deterministic"
echo "[resume-test] $(date '+%F %T') on $(hostname)"
python -u experiments/block1/b1_nbfnet.py $COMMON --run_name A || exit 1
python -u experiments/block1/b1_nbfnet.py $COMMON --run_name B --stop_after_epoch 2 && { echo "[resume-test] B did not stop"; exit 1; }
ls "$OUT/B"
python -u experiments/block1/b1_nbfnet.py $COMMON --run_name B || exit 1
rc=0
python - "$OUT" <<'PY' || rc=$?
import json, sys, os
import pandas as pd
out = sys.argv[1]
ma, mb = (json.load(open(os.path.join(out, r, "nbfnet_metrics.json")))["individual_runs"][0] for r in "AB")
for d in (ma, mb):
    d.pop("train_time_sec")
ra, rb = (pd.read_csv(os.path.join(out, r, "ranks", "test_ranks_DTI_run0.csv")) for r in "AB")
same_m, same_r = ma == mb, ra.equals(rb)
print("[resume-test] metrics A:", {k: ma[k] for k in ("MRR", "Auroc", "Auprc", "best_epoch")})
print("[resume-test] metrics B:", {k: mb[k] for k in ("MRR", "Auroc", "Auprc", "best_epoch")})
print(f"[resume-test] identical metrics: {same_m} | identical ranks: {same_r} | resume file left: {os.path.exists(os.path.join(out, 'B', 'nbfnet_resume.pt'))}")
sys.exit(0 if same_m and same_r else 1)
PY
echo "[resume-test] exit code $rc"
python experiments/slurm/zip_results.py "experiments/block1/slurm/x6resume-${SLURM_JOB_ID}.zip" "$OUT" \
  "experiments/block1/slurm/x6resume-${SLURM_JOB_ID}.out"
exit $rc
