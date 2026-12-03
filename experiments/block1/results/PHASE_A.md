# Block 1, phase A: diagnostics without training

Run on 2026-11-12, locally (Quadro M2200 4 GB, i7-7820HQ, 32 GB RAM; commit 416462a plus the block-1
working tree). It reads the 72 E1 checkpoints and their rank dumps, on the fixed split (seed 42). Each
experiment checked its requirements first: the split was rebuilt exactly, and the E1 MRRs were
reproduced from the dumps.

| Experiment | Version to read | Superseded version (kept as record) |
|---|---|---|
| X0a distance curve | `X0a_v1/` | — |
| X0b smoothing in the embeddings | `X0b_v2/` | `X0b_v1/`: the Mondo parent/child relatives of Task B were skipped silently, because the raw hierarchy has 23 cycles; the effective rank was not normalised by the dimension |
| X0c heuristics | `X0c_v2/` | `X0c_v1/`: no collaborative-filtering heuristic, and a narrower PPR grid (an aborted earlier pass, with even narrower grids, was discarded before any result was written) |

The numbers below are 12-seed means for the models (mean ± sd in the linked tables). They are
deterministic values for the heuristics.

---

## 1. X0a: how far the test pair lies from the supervision

**Task B (indications).** 25.5% of the test pairs are a parent or child, in Mondo, of an indication the
same drug already has in training. 46.9% lie within 2 steps, and 71% within 6. MRR falls with the
distance for every model:

| Mondo steps | share | DistMult | R-GCN | Δ |
|---|---|---|---|---|
| 1 (parent/child) | 25.5% | 0.840 | 0.440 | −0.400 |
| 2 | 21.4% | 0.767 | 0.385 | −0.382 |
| no informative connection | 27.4% | 0.511 | 0.239 | −0.272 |

- The hierarchy is a large part of what Task B measures. It quantifies the redundancy that the thesis
  only declares.
- The gap between the encoder-free model and the encoders does **not** come from the hierarchy.
  Where no hierarchical link exists, DistMult still doubles R-GCN. Expectation for X7(a): both drop,
  and the order does not change.

**Task A (targets).** 44.7% of the test targets are a direct PPI partner of a known target of the
drug (MRR about 0.65 there). R-GCN is level with DistMult at 1-2 hops. It is ahead at 3 hops (+0.025,
p = 5e-4) and on drugs with no known target (+0.128). It is slightly behind at 1 hop (−0.015) and
beyond 4 hops (−0.023).

## 2. X0b: the smoothing mechanism, measured

| | Task A R-GCN | Task A DistMult | Task B R-GCN | Task B DistMult |
|---|---|---|---|---|
| Dirichlet energy on PPI (lower = smoother) | 0.78 | 0.95 | **0.37** | 1.00 |
| effective rank of the candidates / dimension | 0.52 | 0.45 | **0.25** | 0.90 |
| contrast of relatives in decoder space (PPI / Mondo) | 0.072 vs 0.050 (p 3e-5) | | 0.211 vs 0.225 | |

- **Task A.** The encoders make relatives more alike in the space the decoder compares (all
  differences p < 1e-4). The effect is moderate and there is no rank collapse. This is the mechanism
  behind "recognises but does not rank" (a family is placed on top, the member is not), now measured
  directly rather than inferred from the competitors.
- **Task B.** The candidate diseases of R-GCN occupy a quarter of the available dimensions, against
  nine tenths for DistMult. This holds even after normalising by the dimension, so the 128-vs-400
  confounder (F2) does not explain it. The embedding collapses, which fits the loss of ranking with an
  intact AUROC.
- DistMult reaches the same Mondo kinship as the encoders (contrast 0.225 vs 0.211) with no access to
  the hierarchy: it learns it from the co-indications alone.

## 3. X0c: what topology alone gives, under the E1 protocol

The ranking code is validated: popularity reproduces the v1 baseline exactly (0.041 and 0.047).

| MRR | Task A | Task B |
|---|---|---|
| best heuristic | 0.274 (CF-target) | 0.144 (CF-drug) |
| PPR (personalised PageRank) | 0.187 | 0.118 |
| relatives of the known targets / indications | 0.229 | 0.044 |
| E1 R-GCN / DistMult | 0.408 / 0.407 | 0.348 / 0.692 |

Every learned model is well above every heuristic. The interesting result is in the regime with
context but without supervision (drugs with no known target or indication):

| | n | PPR | R-GCN | DistMult |
|---|---|---|---|---|
| Task A, context but no known target | 181 | 0.102 | 0.137 | 0.009 |
| Task B, context but no known indication | 192 | **0.086** | 0.005 | 0.034 |

- **Task A.** A parameter-free random walk recovers three quarters of R-GCN's advantage on drugs
  without targets.
- **Task B.** PPR beats every trained model on drugs without indications. So the information exists
  in the graph, several hops away, and the one-layer encoders do not reach it. This is the first
  direct evidence for the "distance" explanation the thesis declared without testing (n = 192, so it
  is to be confirmed).
- Structural note: no compound–disease path of length 2 exists in the Task B graph, because the
  neighbour types are disjoint. CN, AA and RA therefore give 0 there, and Katz-3 reduces to its
  length-3 term.

---

## What this changes for the next phases

| Phase | Implication |
|---|---|
| B, point 2 (R-GCN with a zero-init gate at dimension 400; X3) | **Priority confirmed.** The Task B collapse (effective rank 0.25 of the dimension) is the target. The gate and a matched dimension test directly whether it is a matter of parametrisation |
| B, point 1 (three levels of context for DistMult) | Unchanged: CF heuristics at 0.14-0.27 and DistMult at 0.41/0.69 show that the factorisation does much more than neighbourhood counting |
| C, X6 (NBFNet) | **Priority raised.** Multi-hop path information beats the one-layer encoders on Task B's context-only drugs |
| C, X7 | Worth running: half of Task B lies within 2 Mondo steps. Prediction written now: the encoder-free model still leads after the hierarchical split |
| D, X5 (hubs) | The smoothing is measurable (Dirichlet energy, contrast): X5 now has a metric to move |

**Limits of phase A.** The context-only strata are small (181 and 192 triples). The heuristics are
single deterministic values, not seed distributions. The contrast is an average cosine difference, so
it is a measure of association, not a causal test. X0b's forward passes ran on the CPU (their sanity
AUROCs match E1: 0.845 / 0.787 on Task A).
