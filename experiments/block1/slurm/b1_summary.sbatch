#!/bin/bash
# =============================================================================
# Block 1, B1: pre-registered analysis of the B1 array (tests, 2 x 2, mechanism by forward pass).
# Submit after the training array, from the repository root:
#     J=$(sbatch --parsable --array=0-35%4 experiments/block1/slurm/b1_train.sbatch)
#     sbatch --dependency=afterok:$J experiments/block1/slurm/b1_summary.sbatch
#     sbatch --export=ALL,B1_MODE=check experiments/block1/slurm/b1_summary.sbatch     # requirements only
# Output: experiments/block1/results/B1_<version>/summary/b1_<task>*.{md,csv,json}, MANIFEST.md, COMPLETE;
#         experiments/block1/slurm/b1sum-<jobid>.zip (no .pt)
# =============================================================================
#SBATCH --job-name=b1sum
#SBATCH --output=experiments/block1/slurm/%x-%j.out
#SBATCH --error=experiments/block1/slurm/%x-%j.out
#SBATCH --qos=low
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
[ -f experiments/block1/b1_summary.py ] || { echo "[b1sum] submit from the repository root"; exit 2; }
if [ -f experiments/block1/slurm/site_env.sh ]; then
  source experiments/block1/slurm/site_env.sh
else
  source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate gnn
fi
export PKT_SKIP_CONDA=1 PYTHONHASHSEED=0

MODE=${B1_MODE:-run}
TASK=${B1_TASK:-TREATS}
VERSION=${B1_VERSION:-v1}
OUT=experiments/block1/results/B1_${VERSION}
JOB=${SLURM_JOB_ID:-local}
echo "[b1sum] $(date '+%F %T') job $JOB on $(hostname) | mode $MODE | task $TASK | version $VERSION"

if [ "$MODE" = "check" ]; then
  python -u experiments/block1/b1_summary.py --task "$TASK" --out_dir "$OUT" --check
  exit $?
fi
if [ -f "$OUT/COMPLETE" ]; then
  echo "[b1sum] $OUT is COMPLETE: refusing to overwrite."
  exit 3
fi
rc=0
python -u experiments/block1/b1_summary.py --task "$TASK" --out_dir "$OUT" || rc=$?
{
  echo "# B1 ${VERSION} — ${TASK}"
  echo
  echo "- summary: $(date '+%F %T'), job $JOB on $(hostname), exit code $rc"
  echo "- git commit: $(git rev-parse HEAD 2>/dev/null) ($(git status --porcelain --untracked-files=no 2>/dev/null | wc -l) modified tracked files)"
  echo "- pre-registration: experiments/block1/prereg/PREREG_B1.json"
  echo "- training: experiments/block1/slurm/b1_train.sbatch (array 0-35: rgcn_d400, gate_e1dim, gate_d400 x seeds 42-53), log in runs/array_log.txt"
  echo "- code: b1_run.py -> train_b1.py (E1 flags, --deterministic); b1_models.py (rgcn_gate); b1_summary.py"
} > "$OUT/MANIFEST.md"
[ $rc -eq 0 ] && date '+%F %T' > "$OUT/COMPLETE"
echo "[b1sum] $(date '+%F %T') done, exit code $rc"
python experiments/slurm/zip_results.py "experiments/block1/slurm/b1sum-${JOB}.zip" \
  "$OUT" "experiments/block1/slurm/${SLURM_JOB_NAME:-b1sum}-${JOB}.out"
exit $rc
