# B0 equivalence, DTI: PASS

E1 folder: `models/dti_pkt_taskA_dti.tsv_20260918_130755`. Arms: v1 = train_and_eval.py, b1 = train_b1.py --model rgcn (no-op override mlp_out_layer=200), b1reg = train_b1.py --model rgcn_v1 (registry). All with --deterministic, seed 42, PYTHONHASHSEED=0.

| check | result | detail |
|---|---|---|
| PYTHONHASHSEED=0 | PASS | 0 |
| E1 params | PASS | models/dti_pkt_taskA_dti.tsv_20260918_130755/rgcn_params.json |
| E1 is R-GCN on this task | PASS | model rgcn, task DTI |
| E1 used no flag that train_b1.py fixes | PASS |  |
| E1 was trained without --deterministic (so it is an information-only reference) | PASS |  |
| task graph | PASS | dataset/PKT_subgraphs/pkt_taskA_dti.tsv.zip |
| config with an rgcn block | PASS | PKT-DTI-best-v2b |
| E1 metrics | PASS | models/dti_pkt_taskA_dti.tsv_20260918_130755/rgcn_metrics.json |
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
| b1: validation trajectory identical to v1 | PASS | 134 validation lines |
| b1: checkpoint bit-identical to v1 | PASS | 9 tensors |
| b1reg: test record identical to v1 | PASS |  |
| b1reg: protocol identical to v1 | PASS |  |
| b1reg: validation trajectory identical to v1 | PASS | 134 validation lines |
| b1reg: checkpoint bit-identical to v1 | PASS | 9 tensors |

For information only (E1 was not deterministic):

| metric | v1 now, deterministic | E1 seed 42 | E1 mean ± sd (12 seeds) |
|---|---|---|---|
| MRR | 0.4200 | 0.4198 | 0.4082 ± 0.0156 |
| Auroc | 0.8424 | 0.8424 | 0.8445 ± 0.0040 |
| Auprc | 0.8788 | 0.8788 | 0.8792 ± 0.0027 |
| Hits@10 | 0.4790 | 0.4792 | 0.4720 ± 0.0100 |
| best_epoch | 620 | 620 | 654 ± 131 |
