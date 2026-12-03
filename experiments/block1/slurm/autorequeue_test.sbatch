#!/bin/bash
# Test of autorequeue.sh on the cluster (2026-11-19), CPU only, a few seconds. The first attempt fails (exit 1) and
# must requeue itself; the second attempt succeeds. A job submitted with --dependency=afterok on this one must then
# run (a self-requeued job is pending again, not failed).
#     j=$(sbatch --parsable experiments/block1/slurm/autorequeue_test.sbatch)
#     sbatch --dependency=afterok:$j --job-name=rqdep --wrap 'echo dependent ran' -o experiments/block1/slurm/rqdep-%j.out
#SBATCH --job-name=rqtest
#SBATCH --output=experiments/block1/slurm/%x-%j.out
#SBATCH --error=experiments/block1/slurm/%x-%j.out
#SBATCH --qos=low
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --requeue
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export BX_AUTOREQUEUE=1
source experiments/block1/slurm/autorequeue.sh
echo "[rqtest] $(date '+%F %T') on $(hostname), restart count ${SLURM_RESTART_COUNT:-0}"
[ "${SLURM_RESTART_COUNT:-0}" -ge 1 ] && { echo "[rqtest] second attempt: success"; exit 0; }
echo "[rqtest] first attempt: failing with exit 1"
exit 1
