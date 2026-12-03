#!/bin/bash
# =============================================================================
# Block 1, B1: R-GCN 2 x 2 (ReZero gate x dimension) on one task, one Slurm array task per cell x seed.
# Plan: future_works/04_TODO_blocco1.md, section 4. Pre-registration: experiments/block1/prereg/PREREG_B1.json
# Code: experiments/block1/b1_run.py -> train_b1.py (v1 loop, E1 flags, --deterministic)
#
# Submit from the repository root:
#     sbatch --export=ALL,B1_MODE=pilot experiments/block1/slurm/b1_train.sbatch            # 10 epochs, gate_d400 seed 0
#     sbatch --array=0-11,24-35%2 --gres=gpu:rtx5000ada:1 experiments/block1/slurm/b1_train.sbatch   # 400-dim cells
#     sbatch --array=12-23%2 experiments/block1/slurm/b1_train.sbatch                                # gate_e1dim, any GPU
# Memory (pilot job 6761, Task B, gate_d400, --deterministic): peak 24.0 GB of GPU memory, ~3 s/epoch:
# the 400-dim cells do not fit an RTX 3090 (24 GB) and must run on the RTX 5000 Ada (32 GB).
# Array index i: cell = [rgcn_d400, gate_e1dim, gate_d400][i // 12], seed index = i % 12 (seed 42 + i % 12).
# A preempted task is requeued and retrains its seed from the start; finished seeds are skipped.
# Then: experiments/block1/slurm/b1_summary.sbatch (afterok on this array) writes summary/ and COMPLETE.
#
# Output: experiments/block1/results/B1_<version>/runs/<task>_<cell>_sNN/ (metrics + params tracked,
#         checkpoints git-ignored); experiments/block1/slurm/b1-<job>_<task>.zip (no .pt)
# =============================================================================
#SBATCH --job-name=b1
#SBATCH --output=experiments/block1/slurm/%x-%A_%a.out
#SBATCH --error=experiments/block1/slurm/%x-%A_%a.out
#SBATCH --qos=low
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --requeue

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[ -f experiments/block1/b1_run.py ] || { echo "[b1] submit from the repository root"; exit 2; }
if [ -f experiments/block1/slurm/site_env.sh ]; then
  source experiments/block1/slurm/site_env.sh
else
  source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate gnn
fi
export PKT_SKIP_CONDA=1 PYTHONHASHSEED=0

MODE=${B1_MODE:-run}
TASK=${B1_TASK:-TREATS}
VERSION=${B1_VERSION:-v1}
JOB=${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}
IDX=${SLURM_ARRAY_TASK_ID:-}
echo "[b1] $(date '+%F %T') job $JOB task ${IDX:-none} on $(hostname) | mode $MODE | task $TASK | version $VERSION"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true

if [ "$MODE" = "pilot" ]; then
  OUT=experiments/block1/results/_pilot_B1
  mkdir -p "$OUT"
  MEM="$OUT/gpu_memory_${TASK}_${JOB}.csv"
  nvidia-smi --query-gpu=timestamp,memory.used --format=csv -l 5 > "$MEM" 2>/dev/null &
  SMI=$!
  rc=0
  python -u experiments/block1/b1_run.py --task "$TASK" --cell "${B1_CELL:-gate_d400}" --seed_index 0 \
    --epochs "${B1_EPOCHS:-10}" --out_dir "$OUT" || rc=$?
  kill $SMI 2>/dev/null
  echo "[b1] pilot exit code $rc; peak GPU memory (MiB): $(tail -n +2 "$MEM" | awk -F', ' '{gsub(/ MiB/,"",$2); if ($2+0>m) m=$2+0} END {print m}')"
  python experiments/slurm/zip_results.py "experiments/block1/slurm/b1-pilot-${JOB}.zip" \
    "$OUT" "experiments/block1/slurm/${SLURM_JOB_NAME:-b1}-${JOB}_${IDX:-4294967294}.out"
  exit $rc
fi

[ -n "$IDX" ] || { echo "[b1] run mode needs an array: sbatch --array=0-35%4 ..."; exit 2; }
OUT=experiments/block1/results/B1_${VERSION}
if [ -f "$OUT/COMPLETE" ]; then
  echo "[b1] $OUT is COMPLETE: refusing to write into it. Use B1_VERSION=v<N+1>."
  exit 3
fi
mkdir -p "$OUT/runs"
rc=0
python -u experiments/block1/b1_run.py --task "$TASK" --index "$IDX" --out_dir "$OUT" || rc=$?
echo "$(date '+%F %T') job ${JOB}_${IDX} on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)): index $IDX exit $rc" >> "$OUT/runs/array_log.txt"
echo "[b1] $(date '+%F %T') done, exit code $rc"
python experiments/slurm/zip_results.py "experiments/block1/slurm/b1-${JOB}_${IDX}.zip" \
  "$OUT/runs/array_log.txt" "experiments/block1/slurm/${SLURM_JOB_NAME:-b1}-${JOB}_${IDX}.out"
exit $rc
