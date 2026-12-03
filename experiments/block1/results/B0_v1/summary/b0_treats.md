# B0 equivalence, TREATS: PASS

E1 folder: `models/treats_pkt_taskB_treats.tsv_20260918_151621`. Arms: v1 = train_and_eval.py, b1 = train_b1.py --model rgcn (no-op override mlp_out_layer=200), b1reg = train_b1.py --model rgcn_v1 (registry). All with --deterministic, seed 42, PYTHONHASHSEED=0.

| check | result | detail |
|---|---|---|
| PYTHONHASHSEED=0 | PASS | 0 |
| E1 params | PASS | models/treats_pkt_taskB_treats.tsv_20260918_151621/rgcn_params.json |
| E1 is R-GCN on this task | PASS | model rgcn, task TREATS |
| E1 used no flag that train_b1.py fixes | PASS |  |
| E1 was trained without --deterministic (so it is an information-only reference) | PASS |  |
| task graph | PASS | dataset/PKT_subgraphs/pkt_taskB_treats.tsv.zip |
| config with an rgcn block | PASS | PKT-TREATS-best-v2b |
| E1 metrics | PASS | models/treats_pkt_taskB_treats.tsv_20260918_151621/rgcn_metrics.json |
| E1 metrics hold 12 seeds starting at 42 | PASS |  |
| script train_and_eval.py | PASS |  |
| script experiments/block1/train_b1.py | PASS |  |
| script experiments/block1/b1_models.py | PASS |  |
| torch importable | PASS | cuda available: True |
| v1: run finished | PASS | exit code 0 |
| b1: run finished | PASS | exit code 0 |
| b1reg: run finished | PASS | exit code 0 |
| b1: test record identical to v1 | PASS |  |
| b1: protocol identical to v1 | PASS |  |
| b1: validation trajectory identical to v1 | PASS | 132 validation lines |
| b1: checkpoint bit-identical to v1 | PASS | 11 tensors |
| b1reg: test record identical to v1 | PASS |  |
| b1reg: protocol identical to v1 | PASS |  |
| b1reg: validation trajectory identical to v1 | PASS | 132 validation lines |
| b1reg: checkpoint bit-identical to v1 | PASS | 11 tensors |

For information only (E1 was not deterministic):

| metric | v1 now, deterministic | E1 seed 42 | E1 mean ± sd (12 seeds) |
|---|---|---|---|
| MRR | 0.3444 | 0.3493 | 0.3483 ± 0.0389 |
| Auroc | 0.8925 | 0.8873 | 0.8853 ± 0.0054 |
| Auprc | 0.9173 | 0.9145 | 0.9131 ± 0.0022 |
| Hits@10 | 0.4475 | 0.4563 | 0.4504 ± 0.0402 |
| best_epoch | 610 | 615 | 755 ± 156 |
