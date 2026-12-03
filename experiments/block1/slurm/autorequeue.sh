# autorequeue.sh -- a failed block-1 batch job puts itself back in the queue, with no one watching.
#
# Sourced at the start of the job (bx_train.sbatch and bx_summary.sbatch source it; site_env.sh sources it too,
# so the copies of the jobs already in the queue, frozen at submission, pick it up at run time).
#
# What restarts a job, without a Claude Code session or a person:
#   node failure, preemption   Slurm itself (--requeue in the sbatch headers, JobRequeue=1, PreemptMode=REQUEUE);
#   ordinary failure           this hook: any non-zero exit except 2 (usage error), 3 (refusal: COMPLETE folder) and
#                              a SIGTERM to the job; e.g. a CUDA or file-system error, or a run killed by the
#                              out-of-memory killer (137: bx_run.py passes a signalled child on as 128+k).
# What does NOT restart a job: success; scancel and time limit (SIGTERM reaches the batch shell, the hook sees it
# and stands down: a cancelled job stays cancelled); pilots (BX_MODE=pilot); more than BX_MAX_RESTARTS (default 3)
# requeues by this hook for the same task (counted in experiments/block1/slurm/requeue-<job>.out, so Slurm's own
# requeues after node failures or preemptions do not use up the budget), so a deterministic error cannot loop.
# A restarted array task skips the runs that already have their metrics file (bx_run.py); v1 runs start over
# (deterministic: same result on the same GPU model), NBFNet runs continue from the last finished epoch
# (b1_nbfnet.py, nbfnet_resume.pt). A summary restarted after it had already written COMPLETE ends as a success.
# Jobs waiting on it with afterok keep waiting: a requeued job is pending again, not failed (tested on the cluster,
# autorequeue_test.sbatch, 2026-11-19). Slurm truncates the job log at the restart: the hook keeps the failed
# attempt's log (and the packed-mode run logs) as <log>.attempt<N>.out / <log>.attempt<N>.
#
# Only jobs named bx or bxsum (block-1 training arrays and summaries), or BX_AUTOREQUEUE=1 (test).
if [ -z "${_BX_AUTOREQUEUE_SET:-}" ] && [ -n "${SLURM_JOB_ID:-}" ] && [ "${BX_MODE:-run}" != pilot ] \
   && { [ "${SLURM_JOB_NAME:-}" = bx ] || [ "${SLURM_JOB_NAME:-}" = bxsum ] || [ "${BX_AUTOREQUEUE:-0}" = 1 ]; }; then
  _BX_AUTOREQUEUE_SET=1
  _BX_SIGNALLED=0
  _BX_REQUEUED=0
  _BX_ID=$SLURM_JOB_ID
  [ -n "${SLURM_ARRAY_JOB_ID:-}" ] && [ -n "${SLURM_ARRAY_TASK_ID:-}" ] && _BX_ID="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
  _BX_COUNT_FILE="$PWD/experiments/block1/slurm/requeue-${_BX_ID}.out"
  _bx_hook_requeues() { local c; c=$(grep -c "scontrol requeue" "$_BX_COUNT_FILE" 2>/dev/null) || true; echo "${c:-0}"; }
  _bx_on_term() {
    [ "$_BX_REQUEUED" = 1 ] && exit 143      # the TERM of our own requeue: nothing to say
    _BX_SIGNALLED=1
    echo "[requeue] $(date '+%F %T') SIGTERM (scancel, time limit or preemption): this hook does not requeue"
    exit 143
  }
  _bx_requeue_on_failure() {
    local rc=$?
    [ "$rc" -eq 0 ] && return 0
    if [ "${SLURM_JOB_NAME:-}" = bxsum ] && [ "$rc" -eq 3 ] && [ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]; then
      echo "[requeue] summary restarted after an attempt that had already written COMPLETE: success"
      exit 0
    fi
    if [ "$_BX_SIGNALLED" = 1 ] || [ "$rc" -eq 2 ] || [ "$rc" -eq 3 ] || [ "$rc" -eq 143 ] || [ "$rc" -eq 130 ]; then
      echo "[requeue] exit code $rc: not requeued"
      return 0
    fi
    local n max=${BX_MAX_RESTARTS:-3}
    n=$(_bx_hook_requeues)
    if [ "$n" -lt "$max" ]; then
      local msg; msg="[requeue] $(date '+%F %T') exit code $rc on $(hostname): restart $((n + 1))/$max by this hook, scontrol requeue $_BX_ID"
      echo "$msg"; echo "$msg" >> "$_BX_COUNT_FILE"
      # Slurm truncates the job log when the requeued job starts again: keep this attempt's logs (the failure cause)
      local log f; log=$(readlink -f /proc/$$/fd/1 2>/dev/null)
      if [ -f "$log" ]; then cp "$log" "${log%.out}.attempt${n}.out" && echo "[requeue] log of this attempt kept in ${log%.out}.attempt${n}.out"; fi
      for f in "${OUT:-/nonexistent}"/runs/packed_"${JOB:-none}"_*.log; do
        if [ -f "$f" ]; then cp "$f" "$f.attempt${n}"; fi
      done
      _BX_REQUEUED=1
      scontrol requeue "$_BX_ID" || { _BX_REQUEUED=0; echo "[requeue] scontrol requeue $_BX_ID failed: the job ends failed"; }
    else
      echo "[requeue] exit code $rc after $n requeues by this hook: limit BX_MAX_RESTARTS=$max reached, the job ends failed"
    fi
    return 0
  }
  trap _bx_on_term TERM
  trap _bx_requeue_on_failure EXIT
  echo "[requeue] armed for job $_BX_ID (Slurm restarts so far ${SLURM_RESTART_COUNT:-0}, hook requeues so far $(_bx_hook_requeues), limit ${BX_MAX_RESTARTS:-3})"
fi
