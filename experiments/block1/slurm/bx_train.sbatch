#!/bin/bash
# =============================================================================
# Block 1: training series after B1 (RF, B2, ...), one Slurm array task per (task, cell, seed).
# Code: experiments/block1/bx_run.py -> train_b1.py (v1 loop, E1 flags, --deterministic)
# Layout of an experiment's array: python experiments/block1/bx_run.py --exp <EXP> --list
#
# Submit from the repository root:
#     sbatch --export=ALL,BX_EXP=B2,BX_MODE=pilot,BX_INDEX=24 experiments/block1/slurm/bx_train.sbatch  # 10-epoch pilot
#     sbatch --array=0-11%2 --export=ALL,BX_EXP=RF experiments/block1/slurm/bx_train.sbatch
#     sbatch --array=0-47%2 --export=ALL,BX_EXP=B2 experiments/block1/slurm/bx_train.sbatch
#     sbatch --array=0-1 --export=ALL,BX_EXP=X7,BX_GROUPS="4:5 6:7" experiments/block1/slurm/bx_train.sbatch  # packed: group t = indices trained together on one GPU
# A task hit by a node failure (Slurm, --requeue) or by an ordinary failure (autorequeue.sh) is requeued: v1 runs
# retrain their seed from the start, NBFNet runs continue from the last epoch, finished seeds are skipped.
# Output: experiments/block1/results/<EXP>_<version>/runs/<task>_<cell>_sNN/ (checkpoints git-ignored);
#         experiments/block1/slurm/bx-<job>_<idx>.zip (no .pt)
# =============================================================================
#SBATCH --job-name=bx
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
[ -f experiments/block1/bx_run.py ] || { echo "[bx] submit from the repository root"; exit 2; }
if [ -f experiments/block1/slurm/site_env.sh ]; then
  source experiments/block1/slurm/site_env.sh
else
  source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate gnn
fi
export PKT_SKIP_CONDA=1 PYTHONHASHSEED=0
source experiments/block1/slurm/autorequeue.sh   # a failed job requeues itself (node failures: --requeue)

EXP=${BX_EXP:?set BX_EXP (RF, B2, ...)}
MODE=${BX_MODE:-run}
VERSION=${BX_VERSION:-v1}
JOB=${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}
IDX=${SLURM_ARRAY_TASK_ID:-${BX_INDEX:-}}
echo "[bx] $(date '+%F %T') job $JOB index ${IDX:-none} on $(hostname) | exp $EXP | mode $MODE | version $VERSION"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
[ -n "$IDX" ] || { echo "[bx] no index: use --array or BX_INDEX"; exit 2; }

if [ "$MODE" = "pilot" ]; then
  OUT=experiments/block1/results/_pilot_${EXP}
  mkdir -p "$OUT"
  MEM="$OUT/gpu_memory_${JOB}.csv"
  nvidia-smi --query-gpu=timestamp,memory.used --format=csv -l 5 > "$MEM" 2>/dev/null &
  SMI=$!
  rc=0
  python -u experiments/block1/bx_run.py --exp "$EXP" --index "$IDX" --epochs "${BX_EPOCHS:-10}" --out_dir "$OUT" || rc=$?
  kill $SMI 2>/dev/null
  echo "[bx] pilot exit code $rc; peak GPU memory (MiB): $(tail -n +2 "$MEM" | awk -F', ' '{gsub(/ MiB/,"",$2); if ($2+0>m) m=$2+0} END {print m}')"
  python experiments/slurm/zip_results.py "experiments/block1/slurm/bx-pilot-${EXP}-${JOB}.zip" "$OUT" \
    "experiments/block1/slurm/${SLURM_JOB_NAME:-bx}-${JOB}_${SLURM_ARRAY_TASK_ID:-4294967294}.out"
  exit $rc
fi

OUT=experiments/block1/results/${EXP}_${VERSION}
if [ -f "$OUT/COMPLETE" ]; then
  echo "[bx] $OUT is COMPLETE: refusing to write into it. Use BX_VERSION=v<N+1>."
  exit 3
fi
mkdir -p "$OUT/runs"
rc=0
if [ -n "${BX_GROUPS:-}" ]; then
  # Packed mode: array task t trains the indices of group t ("a:b c:d ...") concurrently on one GPU.
  # Runs are --deterministic, so sharing the GPU changes only the speed, not the result.
  read -r -a GROUPS_ARR <<< "$BX_GROUPS"
  [ "$IDX" -lt "${#GROUPS_ARR[@]}" ] || { echo "[bx] group $IDX not in BX_GROUPS"; exit 2; }
  PACK=${GROUPS_ARR[$IDX]}
  echo "[bx] packed group $IDX: indices ${PACK//:/ }"
  PIDS=(); IDS=()
  for i in ${PACK//:/ }; do
    python -u experiments/block1/bx_run.py --exp "$EXP" --index "$i" --out_dir "$OUT" >> "$OUT/runs/packed_${JOB}_${i}.log" 2>&1 &   # >>: a requeued task keeps the earlier attempt
    PIDS+=($!); IDS+=($i)
  done
  for k in "${!PIDS[@]}"; do
    r=0; wait "${PIDS[$k]}" || r=$?
    i=${IDS[$k]}
    echo "[bx] index $i exit $r (log $OUT/runs/packed_${JOB}_${i}.log)"; tail -n 5 "$OUT/runs/packed_${JOB}_${i}.log"
    echo "$(date '+%F %T') job ${JOB}_${IDX} on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)): index $i exit $r (packed)" >> "$OUT/runs/array_log.txt"
    [ "$r" -eq 0 ] || rc=$r
  done
  echo "[bx] $(date '+%F %T') done, exit code $rc"
  python experiments/slurm/zip_results.py "experiments/block1/slurm/bx-${EXP}-${JOB}_${IDX}.zip" \
    "$OUT/runs/array_log.txt" $(for i in "${IDS[@]}"; do echo "$OUT/runs/packed_${JOB}_${i}.log"; done) \
    "experiments/block1/slurm/${SLURM_JOB_NAME:-bx}-${JOB}_${IDX}.out"
  exit $rc
fi
python -u experiments/block1/bx_run.py --exp "$EXP" --index "$IDX" --out_dir "$OUT" || rc=$?
echo "$(date '+%F %T') job ${JOB}_${IDX} on $(hostname) ($(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)): index $IDX exit $rc" >> "$OUT/runs/array_log.txt"
echo "[bx] $(date '+%F %T') done, exit code $rc"
python experiments/slurm/zip_results.py "experiments/block1/slurm/bx-${EXP}-${JOB}_${IDX}.zip" \
  "$OUT/runs/array_log.txt" "experiments/block1/slurm/${SLURM_JOB_NAME:-bx}-${JOB}_${IDX}.out"
exit $rc
