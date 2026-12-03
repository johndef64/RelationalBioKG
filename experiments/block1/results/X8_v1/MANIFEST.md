# X8 v1

- summary: 2026-12-01 05:17:56, job 12779 on a GPU node, exit code 0
- git commit: edc45057df9fec302c5173b4e3475ee470bad46b (5 modified tracked files)
- pre-registration: experiments/block1/prereg/PREREG_X8.json
- training: experiments/block1/slurm/bx_train.sbatch (BX_EXP=X8), log in runs/array_log.txt
- code: bx_run.py -> train_b1.py (E1 flags, --deterministic); bx_summary.py; ranks by experiments/dump_test_ranks.py
