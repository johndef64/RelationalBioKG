# B1 v1 — TREATS

- summary: 2026-11-14 06:22:13, job 6767 on a GPU node, exit code 1
- git commit: edc45057df9fec302c5173b4e3475ee470bad46b (4 modified tracked files)
- pre-registration: experiments/block1/prereg/PREREG_B1.json
- training: experiments/block1/slurm/b1_train.sbatch (array 0-35: rgcn_d400, gate_e1dim, gate_d400 x seeds 42-53), log in runs/array_log.txt
- code: b1_run.py -> train_b1.py (E1 flags, --deterministic); b1_models.py (rgcn_gate); b1_summary.py
