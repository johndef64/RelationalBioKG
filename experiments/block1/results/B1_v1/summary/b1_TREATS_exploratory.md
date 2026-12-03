# B1 — exploratory analyses (Task B)

Written after reading the pre-registered summary `b1_TREATS.md`. **Exploratory**: no claim here is a pre-registered test. Code: `experiments/block1/b1_explore.py`.

## 1. Converged seeds only (best epoch ≥ 100)

| cell | converged / 12 | MRR (converged) | Δ vs E1 R-GCN, same seeds [95% CI] | p (paired t, two-sided) |
|---|---|---|---|---|
| rgcn_d400 | 9 | 0.406 ± 0.034 | +0.050 [+0.017, +0.084] | 0.008 |
| gate_e1dim | 12 | 0.369 ± 0.018 | +0.020 [-0.005, +0.046] | 0.109 |
| gate_d400 | 8 | 0.407 ± 0.023 | +0.065 [+0.029, +0.102] | 0.004 |

## 2. Weight of the neighbour term: median over nodes of ‖neighbour term‖ / ‖self term‖

Self term = W_self·x_i (self-loop edges only); neighbour term = the rest of the layer output (α already applied in the gated cells). Converged seeds only for the 400-dim cells.

| cell | α | ratio, candidate diseases | ratio, drugs |
|---|---|---|---|
| E1_rgcn | 1 (no gate) | 0.524 ± 0.067 | 0.213 ± 0.033 |
| rgcn_d400 | 1 (no gate) | 0.556 ± 0.121 | 0.357 ± 0.055 |
| gate_e1dim | -0.025 ± 0.130 | 0.560 ± 0.123 | 0.201 ± 0.049 |
| gate_d400 | -0.050 ± 0.089 | 0.477 ± 0.158 | 0.311 ± 0.088 |
