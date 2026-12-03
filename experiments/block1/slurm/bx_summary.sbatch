#!/bin/bash
# =============================================================================
# Block 1: pre-registered summary of a bx_run.py series (RF, B2, ...).
# 1) per-triple test ranks of every run folder with experiments/dump_test_ranks.py (v1.0.0, unchanged;
#    valid because these cells use v1 models without overrides), into <run>/ranks/ (git-ignored);
# 2) experiments/block1/bx_summary.py -> summary/, then MANIFEST.md, COMPLETE, zip.
# Submit from the repository root, after the training array:
#     sbatch --dependency=afterok:<array job> --export=ALL,BX_EXP=B2 experiments/block1/slurm/bx_summary.sbatch
#     sbatch --export=ALL,BX_EXP=B2,BX_MODE=check experiments/block1/slurm/bx_summary.sbatch
# =============================================================================
#SBATCH --job-name=bxsum
#SBATCH --output=experiments/block1/slurm/%x-%j.out
#SBATCH --error=experiments/block1/slurm/%x-%j.out
#SBATCH --qos=low
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --requeue

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[ -f experiments/block1/bx_summary.py ] || { echo "[bxsum] submit from the repository root"; exit 2; }
if [ -f experiments/block1/slurm/site_env.sh ]; then
  source experiments/block1/slurm/site_env.sh
else
  source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate gnn
fi
export PKT_SKIP_CONDA=1 PYTHONHASHSEED=0
source experiments/block1/slurm/autorequeue.sh   # a failed job requeues itself (node failures: --requeue)

EXP=${BX_EXP:?set BX_EXP}
MODE=${BX_MODE:-run}
VERSION=${BX_VERSION:-v1}
OUT=experiments/block1/results/${EXP}_${VERSION}
JOB=${SLURM_JOB_ID:-local}
echo "[bxsum] $(date '+%F %T') job $JOB on $(hostname) | exp $EXP | mode $MODE | version $VERSION"

if [ "$MODE" = "check" ]; then
  python -u experiments/block1/bx_summary.py --exp "$EXP" --out_dir "$OUT" --check
  exit $?
fi
if [ -f "$OUT/COMPLETE" ]; then
  echo "[bxsum] $OUT is COMPLETE: refusing to overwrite."
  exit 3
fi
rc=0
for d in "$OUT"/runs/*_s[0-9][0-9]; do
  [ -d "$d" ] || continue
  run=$(basename "$d")
  task=$(echo "$run" | cut -d_ -f1 | tr '[:lower:]' '[:upper:]')
  tsv=$(python -c "import json,glob,sys; f=[p for p in sorted(glob.glob(sys.argv[1]+'/*_params.json')) if not p.endswith('b1_hparams.json')][0]; print(json.load(open(f))['tsv'])" "$d")
  model=$(python -c "import json,glob,sys; f=[p for p in sorted(glob.glob(sys.argv[1]+'/*_params.json')) if not p.endswith('b1_hparams.json')][0]; print(json.load(open(f))['model'])" "$d")
  tool=experiments/dump_test_ranks.py
  [ "$model" = nbfnet ] && { echo "[bxsum] $run: NBFNet writes its own ranks (b1_nbfnet.py)"; continue; }
  case "$model" in rgcn|distmult|compgcn|rgat) ;; *) tool=experiments/block1/b1_dump_ranks.py;; esac   # block-1 model: v1 tool behind the registry
  split_file=$(python -c "import json,glob,sys; f=[p for p in sorted(glob.glob(sys.argv[1]+'/*_params.json')) if not p.endswith('b1_hparams.json')][0]; print(json.load(open(f)).get('split_file') or '')" "$d")
  [ -z "$split_file" ] || { echo "[bxsum] $run: split from $split_file, the v1 rank tool would rebuild the E1 split: no ranks"; continue; }
  echo "[bxsum] ranks of $run ($task) with $tool"
  python -u "$tool" --model_folder "$d" --tsv "$tsv" --task "$task" --run all \
    --skip_existing --quiet || { echo "[bxsum] rank dump failed for $run"; rc=1; }
done
python -u experiments/block1/bx_summary.py --exp "$EXP" --out_dir "$OUT" || rc=$?
{
  echo "# ${EXP} ${VERSION}"
  echo
  echo "- summary: $(date '+%F %T'), job $JOB on $(hostname), exit code $rc"
  echo "- git commit: $(git rev-parse HEAD 2>/dev/null) ($(git status --porcelain --untracked-files=no 2>/dev/null | wc -l) modified tracked files)"
  echo "- pre-registration: experiments/block1/prereg/PREREG_${EXP}.json"
  echo "- training: experiments/block1/slurm/bx_train.sbatch (BX_EXP=${EXP}), log in runs/array_log.txt"
  echo "- code: bx_run.py -> train_b1.py (E1 flags, --deterministic); bx_summary.py; ranks by experiments/dump_test_ranks.py"
} > "$OUT/MANIFEST.md"
[ $rc -eq 0 ] && date '+%F %T' > "$OUT/COMPLETE"
echo "[bxsum] $(date '+%F %T') done, exit code $rc"
python experiments/slurm/zip_results.py "experiments/block1/slurm/bxsum-${EXP}-${JOB}.zip" \
  "$OUT" "experiments/block1/slurm/${SLURM_JOB_NAME:-bxsum}-${JOB}.out"
exit $rc
