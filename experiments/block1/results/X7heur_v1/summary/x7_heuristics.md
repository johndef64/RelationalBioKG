# X7 follow-up: non-learned reference levels on the X7 splits (exploratory)

Ranking rules of X0c / E1 (type-constrained pools, filtered, ties against = `pess`; random ties = `rand`).
Scores read only the training target edges of each split. Not pre-registered.

| split | heuristic | MRR (pess) | MRR (rand) | tail (pess) | head (pess) |
|---|---|---|---|---|---|
| x7a | popularity | 0.035 | 0.035 | 0.066 | 0.003 |
| x7a | CF-drug | 0.085 | 0.085 | 0.115 | 0.054 |
| x7a | CF-target | 0.080 | 0.080 | 0.151 | 0.010 |
| x7b | popularity | 0.019 | 0.019 | 0.000 | 0.038 |
| x7b | CF-drug | 0.000 | 0.000 | 0.000 | 0.000 |
| x7b | CF-target | 0.000 | 0.000 | 0.000 | 0.000 |

| split | train | test | heads | tails | test diseases with no training edge |
|---|---|---|---|---|---|
| x7a | 125,343 | 29,106 | 4,328 | 4,480 | 0.0% |
| x7b | 117,660 | 33,665 | 4,328 | 4,480 | 100.0% |
