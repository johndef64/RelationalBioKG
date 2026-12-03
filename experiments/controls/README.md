# Control experiments

Controls behind the follow-up numbers of the relation-discovery chapter. They run the v1.0.0 training loop
(`train_and_eval.py`) without modifying any v1 file: `train_control.py` imports it and injects what each control
changes. Seeds 42–53, the fixed E1 split and the E1 flags, as in the main experiments, plus `--deterministic`.

## Which number comes from where

| Number (chapter) | Experiment | Command |
|---|---|---|
| encoder-free model with context in the loss: 0.502, 0.687 (and 0.097 on drugs with no known target) | `context_loss` | `run_controls.py --exp context_loss --index i` |
| R-GCN without its neighbour term, Task B: 0.347 | `no_neighbours` | `run_controls.py --exp no_neighbours --index i` |
| longer training, Task B: R-GCN 0.484, encoder-free 0.693 | `long_training` | `run_controls.py --exp long_training --index i` |
| focal loss replication, Task B: +0.069 | `no_focal` | `run_controls.py --exp no_focal --index i` |
| lineage split, Task B: 0.498, 0.209 | `lineage_split` | `lineage_split.py`, then `run_controls.py --exp lineage_split --index i` |
| 46.9% of the Task B test within two Mondo steps | – | `redundancy_mondo.py` |
| personalised PageRank on the 181 triples: 0.100 | – | `ppr_baseline.py --cpu` (ties as in E1, pessimistic; the archived GPU run gives 0.102: 13 of the 181 triples have tied scores, so floating-point noise moves the value between 0.100 and 0.102) |
| gain per drug: 139 drugs, 94/20, median 0.006, 47% | – | `experiments/per_drug_gain.py` |

`run_controls.py --exp <name> --list` prints the index layout; index `i` is cell `i // 12`, seed `i % 12`.
`controls_summary.py --exp <name>` summarises the finished seeds. Per-triple ranks of the cells that use v1 models come
from `experiments/dump_test_ranks.py --run all`.

## What is here
- `prereg/`: pre-registrations, verbatim as written before the runs. They also name cells that are not part of the
  chapter and are not rerun here.
- `results/`: the archived summaries of the original runs, with per-seed values and provenance; tables and Holm families
  are those of the pre-registrations. Checkpoints and rank dumps are not distributed. `results/x0/` holds the archived
  outputs of the PageRank and redundancy analyses.
- `runs/`, `cache/`, `splits/`: written by the scripts, not tracked. `cache/` is built from the PheKnowLator release by
  `analysis/pkt_source.py`.

Run from the repository root with `PYTHONHASHSEED=0` and the environment of `environment.yml`. The task graphs need
DrugBank, which is not redistributed (see the main README).
