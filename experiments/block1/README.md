# experiments/block1/ — experiments after release v1.0.0

Experiments of **block 1** (architecture, graph, evaluation, with featureless nodes as in the thesis).
Plan, evaluation and order: `future_works/04_TODO_blocco1.md` (local, not in the repository).

## Rules

1. **Additive only.** Nothing released in v1.0.0 (Zenodo, DOI 10.5281/zenodo.23065358) is modified:
   not `train_and_eval.py`, `src/`, `drug_eval.py`, the existing `experiments/` scripts, configs or
   result summaries. The scripts here may *import* v1.0.0 code, read-only. New model or training code,
   when needed, lives in this folder.
2. **Results stay here.** Every experiment writes into one versioned folder
   `results/<EXP>_v<N>/` with `summary/` (tables, per-seed CSV, provenance JSON), `MANIFEST.md` and
   `COMPLETE`. Never into `models/`, `experiments/logs/` or `experiments/ablation/`. A COMPLETE version
   is never overwritten: a new run is a new version.
3. **Tracked in git, not released.** Code and `results/*/summary/` are committed and pushed. Job
   output (`slurm/*.out`), job zips (`*.zip`), the site environment (`slurm/site_env.sh`) and caches
   (`cache/`) stay local. Pushing to `main` does not create a Zenodo version; Zenodo archives only
   when a GitHub *release* is published, so no release is made from this work until a v2.
4. **Cluster only.** Every run is an `sbatch` job from `slurm/`, submitted from the repository root;
   each job first checks its requirements and ends with one zip of everything it wrote.

## One-time setup on the cluster

```bash
cp experiments/block1/slurm/site_env.example.sh experiments/block1/slurm/site_env.sh   # then edit it
```

Reports (Italian, one per experiment): `docs/block1/`.

## Experiments

RF, B2, B3, X2, X7 and the X0a/X0c analyses entered the thesis. Their code, pre-registrations and archived summaries
are in `experiments/controls/` (see its README), which reruns them without block-1 code; their rows below are kept as a
record, and their results are not tracked here. The other experiments are not part of the thesis.

| ID | What | Code | Job | Needs | Status |
|---|---|---|---|---|---|
| X0a | MRR by distance from the supervision: PPI hops (Task A), Mondo steps (Task B, step 0 of X7) | `x0a_distance_curve.py` | `slurm/x0a_distance_curve.sbatch` | E1 rank dumps + params, task graphs, `dataset/PKT/edges.zip` | v1 complete |
| X0b | Smoothing of relatives in the embeddings: relative contrast in the decoder space, Dirichlet energy, effective rank | `x0b_embedding_smoothing.py` | `slurm/x0b_embedding_smoothing.sbatch` | E1 checkpoints + params + rank dumps, task graphs; Mondo cache of X0a (optional) | v2 complete (v1 superseded) |
| X0c | Classical link-prediction heuristics (popularity, CN, AA, RA, Katz-3, PPR, typed relatives, collaborative filtering) under the E1 protocol | `x0c_heuristics.py` | `slurm/x0c_heuristics.sbatch` | E1 rank dumps + params, task graphs | v2 complete (v1 superseded) |

| B0 | Prerequisite of phase B: `train_b1.py` trains bit for bit what `train_and_eval.py` trains (E1 R-GCN, seed 42, E1 flags, `--deterministic`; arms v1 / b1 / b1reg) | `test_equivalence.py` | `slurm/b0_equivalence.sbatch` | E1 R-GCN params + metrics, task graphs, GPU | **v1 COMPLETE: PASS on both tasks** (bit-identical: Task A 134, Task B 132 validation lines; job 6760) |
| B1 | R-GCN 2 × 2 on Task B: ReZero gate on the neighbour term (`b1_models.rgcn_gate`) × dimension (E1 200→128 / 400); 12 seeds per cell, E1 R-GCN as the fourth cell. Pre-registered in `prereg/PREREG_B1.json` | `b1_run.py`, `b1_summary.py`, `test_b1_models.py` | `slurm/b1_train.sbatch` (array), `slurm/b1_summary.sbatch` | B0 PASS; E1 R-GCN + DistMult metrics; X0b v2 per-seed CSV; RTX 5000 Ada for the 400-dim cells (24 GB peak) | v1 done: primaries not confirmed; exploratory `summary/b1_TREATS_exploratory.md` (gate compensated by W_r; 400-dim seeds that never learn) |
| RF | Pre-registered replication of the Task B focal-loss finding of the thesis (E3: no focal +0.082 MRR, 5 seeds, exploratory): R-GCN with `--alpha 1.0 --gamma 0.0`, 12 seeds. `prereg/PREREG_RF.json` | `bx_run.py`, `bx_summary.py` | `slurm/bx_train.sbatch` (BX_EXP=RF), `slurm/bx_summary.sbatch` | E1 R-GCN Task B | v1 COMPLETE: confirmed, +0.069 MRR |
| B2 | Context as supervision for the encoder-free model: E1 DistMult + context triples in the loss (`b1_context.py`, `train_b1.py --context_loss 1 / 4`), Task A and B, 12 seeds; strata from rank dumps. `prereg/PREREG_B2.json` | `bx_run.py`, `b1_context.py`, `bx_summary.py` | `slurm/bx_train.sbatch` (BX_EXP=B2), `slurm/bx_summary.sbatch` | E1 DistMult + R-GCN (metrics, rank dumps) | v1 COMPLETE: Task A +0.095 (ctx4), Task B no gain |
| B3 | Task B 2 × 2: neighbour term kept / removed (`b1_models.rgcn_selfonly`) × optimisation recipe of E1 R-GCN / E1 DistMult. `prereg/PREREG_B3.json` | `bx_run.py`, `bx_summary.py` | `slurm/bx_train.sbatch` (BX_EXP=B3), `slurm/bx_summary.sbatch` | E1 R-GCN | v1 COMPLETE: no neighbours Δ −0.001, DistMult recipe +0.080; selfonly+DistMult recipe stuck on the popularity plateau (early stopping) |
| B2b | Task A: R-GCN + context loss (ctx4); DistMult ctx8 / ctx16; compared with B2 ctx4. `prereg/PREREG_B2b.json` | `bx_run.py`, `b1_context.py`, `bx_summary.py` | `slurm/bx_train.sbatch` (BX_EXP=B2b), `slurm/bx_summary.sbatch` | E1 R-GCN + DistMult, B2_v1 | v1 COMPLETE: R-GCN ctx4 equivalent to E1 R-GCN (Δ −0.001); DistMult ctx8 equivalent to ctx4, ctx16 −0.019 |
| X7 | Task B retrained on disease-group splits (files by entity name, `x7_make_splits.py`): (a) lineage split, diseases kept warm as in E1; (b) whole new diseases. E1 DistMult and R-GCN on both. Split read by `train_b1.py --split_file` (`b1_split.py`). `prereg/PREREG_X7.json` | `x7_make_splits.py`, `b1_split.py`, `bx_run.py`, `bx_summary.py` | `slurm/bx_train.sbatch` (BX_EXP=X7), `slurm/bx_summary.sbatch` | Task B graph, Mondo cache of X0a, E1 | v1 COMPLETE: x7a DistMult 0.498 (−0.194), R-GCN 0.209 (−0.139), order kept; x7b (new diseases) DistMult 0.044, R-GCN 0.002 (H4 not confirmed). Non-learned floors on the X7 splits (exploratory): `x7_heuristics.py` → `results/X7heur_v1/` (CPU) |
| X7c | Task B, split x7b (new diseases) with the Mondo hierarchy added to the graph (`x7c_make_graph.py`, relation DISEASE_ISA, cache `cache/pkt_taskB_treats_mondo.tsv.zip`): R-GCN; DistMult ctx4 with and without the hierarchy. `prereg/PREREG_X7c.json` | `x7c_make_graph.py`, `bx_run.py`, `bx_summary.py` | `slurm/bx_train.sbatch` (BX_EXP=X7c), `slurm/bx_summary.sbatch` | X7_v1, Mondo cache of X0a | running: array 7031, summary 7032 |
| X2 | Task B, budget that does not truncate (3000 epochs, patience 300): R-GCN E1 recipe, R-GCN DistMult recipe, R-GCN self-only DistMult recipe, DistMult. `prereg/PREREG_X2.json` | `bx_run.py`, `bx_summary.py` | `slurm/bx_train.sbatch` (BX_EXP=X2), `slurm/bx_summary.sbatch` | E1, B3_v1 | running: arrays 7033 (R-GCN) + 7034 (DistMult packed), summary 7035 |
| X3 | Hybrid z = f + g(n)·u (`b1_models.HybridRGCN`): free output embedding (zero init) + R-GCN neighbour term without self loop, globally RMS-normalised (no scale symmetry), dosed by the training degree (`hybrid_kappa`) or constant (`hybrid_const`); Task A, Task B, and Task B new diseases with the Mondo hierarchy. Per-triple ranks of block-1 models by `b1_dump_ranks.py` (v1 tool behind the registry). `prereg/PREREG_X3.json` | `b1_models.py`, `test_b1_models.py`, `b1_dump_ranks.py`, `bx_run.py`, `bx_summary.py` | `slurm/bx_train.sbatch` (BX_EXP=X3; Task A packed), `slurm/bx_summary.sbatch` | E1, X2_v1, X7c_v1 | running: arrays 7046 (Task A packed) + 7047, summary 7048 |
| X5 | Task A: hub control in the R-GCN aggregation (`b1_models.NormRGCNConv`): symmetric normalisation (`rgcn_symnorm`), inverse source degree with rows renormalised (`rgcn_invdeg`). Task B not run (B3: neighbours do not matter there); RGAT left to HPO v2. `prereg/PREREG_X5.json` | `b1_models.py`, `test_b1_models.py`, `bx_run.py`, `bx_summary.py` | `slurm/bx_train.sbatch` (BX_EXP=X5, packed), `slurm/bx_summary.sbatch` | E1 R-GCN Task A | running: array 7052, summary 7053 |
| X1 | Encoder-free ComplEx and RotatE (`b1_models.ComplexKGE`) with the E1 DistMult config, recipe and parameter count, Task A and B. `prereg/PREREG_X1.json` | `b1_models.py`, `test_b1_models.py`, `bx_run.py`, `bx_summary.py` | `slurm/bx_train.sbatch` (BX_EXP=X1, packed), `slurm/bx_summary.sbatch` | E1 DistMult | running: array 7058, summary 7059 |
| X6 | NBFNet (`b1_nbfnet.py`): query-conditioned path model with its own loop on the v1 split, supervision sampler, loss, negatives and ranking (rank dumps in the v1 format). Task A 12 seeds (primary); Task B E1 split and x7b + Mondo, 3 seeds each (exploratory). `prereg/PREREG_X6.json` | `b1_nbfnet.py`, `bx_run.py`, `bx_summary.py` | `slurm/bx_train.sbatch` (BX_EXP=X6), `slurm/bx_summary.sbatch` | E1, B2_v1, X7c graph | running: arrays 7066 (Task A packed) + 7067 (Task B; pilot 7065 OK: x7b+Mondo test MRR 0.106 after 200 steps, 10.8 GB), summary 7068 |

Phase A (diagnostics, no training) = X0a, X0b, X0c: independent of each other, run in parallel.
The synthesis of phase A (`results/PHASE_A.md`) and the results are kept locally until they are
reviewed. Per-triple ranks written by X0c (`results/*/ranks/`) are always git-ignored, as for the E1 ranks.

## Training in block 1: `train_b1.py`

Every training of phase B goes through `train_b1.py`. It imports `train_and_eval.py` and calls its
`main()`, so the loop, the loss, the negatives, the evaluation and the selection are the v1.0.0 code,
not a copy. It adds two things from outside, without editing any v1 file:

- `--override KEY=VALUE` changes a hyperparameter of the `--config` block. The block is copied into
  the run folder (`b1_hparams.json`) and the copy is what the v1 code reads;
- `--model <name>` can name a model registered in `b1_models.py`, which starts from the block of a
  v1 model (`base`) plus its own defaults.

It requires `PYTHONHASHSEED=0` and writes only under `results/` (checkpoints git-ignored). The v1
tools that rebuild a model from `src/models_params.json` (`drug_eval.py`, `dump_test_ranks.py`) do
not know the overrides or the new models.

B0 checks the claim before any phase-B run. E1 itself cannot be the bit-level reference: it was
trained before `--deterministic` existed. The reference is therefore `train_and_eval.py` run now
with `--deterministic`, and the distance from E1 seed 42 is reported for information only.

```bash
sbatch --export=ALL,B0_MODE=check experiments/block1/slurm/b0_equivalence.sbatch   # requirements
sbatch experiments/block1/slurm/b0_equivalence.sbatch                               # run (v1)
```

### X0a

```bash
sbatch --export=ALL,X0A_MODE=check experiments/block1/slurm/x0a_distance_curve.sbatch   # requirements
sbatch experiments/block1/slurm/x0a_distance_curve.sbatch                               # run (v1)
```

The E1 rank dumps live in `models/` (git-ignored). Where they are missing but the E1 checkpoints are
there, a GPU job rebuilds them with `experiments/dump_test_ranks.py` (v1.0.0, unchanged), and X0a
can be chained on it:

```bash
J=$(sbatch --parsable experiments/block1/slurm/x0a_dump_ranks.sbatch)
sbatch --dependency=afterok:$J experiments/block1/slurm/x0a_distance_curve.sbatch
```

The check verifies the packages, the six E1 folders (params + 12 rank dumps each), that the 36 dumps
are aligned and reproduce the E1 MRR, that the split rebuilt by `drug_eval.get_dataset_for_drug_eval`
gives exactly the dumped test pairs and training degrees, and (Task B) that `edges.zip` is the
released file. Results: `results/X0a_v1/summary/x0a_{DTI,TREATS}.md`.

**Node failure, 2026-11-19** (a GPU node, ~12:00-13:06): X7c 7031_25 and X2 7033_13 were interrupted and requeued by Slurm (`--requeue`); they restart from scratch and, being deterministic, give the same result. v1-based runs cannot resume mid-run (v1 code untouched); `b1_nbfnet.py` now saves the full loop state every epoch (`nbfnet_resume.pt`) and resumes from it. Identity test: `slurm/x6_resume_test.sbatch` (job 7108); X6 arrays 7066/7067 are held until it passes.

**Unattended restarts (2026-11-19)**: `slurm/autorequeue.sh` is sourced by `bx_train.sbatch`, `bx_summary.sbatch` and `site_env.sh` (so the jobs already queued, whose sbatch copy is frozen, pick it up at run time). A `bx`/`bxsum` job ending with an ordinary failure (exit 1-127 except 2/3, or 137) requeues itself with `scontrol requeue`, up to 3 restarts; scancel and time limit do not requeue; node failures are requeued by Slurm (`--requeue`). Afterok dependencies survive the requeue; the failed attempt's log is kept as `<log>.attempt<N>.out`. Tested live: `slurm/autorequeue_test.sbatch` (jobs 7109 + dependent 7110, 7111).
Independent review of the mechanism (3 lenses + skeptic verification, 2026-11-19) led to: NBFNet resume loads its state on the CPU (the RNG states cannot be restored from CUDA tensors), checkpoint and metrics written atomically, metrics last; `bx_run.py` exits 128+k for a child killed by signal k (an OOM kill is 137 and is requeued, not 247); the restart budget counts only the hook's own requeues (`slurm/requeue-<job>.out`), not Slurm's after node failures or QOS preemption; packed-mode logs are kept per attempt; a summary restarted after writing COMPLETE ends as a success. Tasks 7034_2-4, started before the hook, have guard jobs 7114-7116 (`afternotok` → `scontrol requeue`). X6 arrays 7066/7067 now depend on `afterok:7108` (resume identity test) instead of a manual hold. Caveat: a restart may land on another GPU model; deterministic runs then reproduce the result of that GPU, not bit-for-bit the interrupted one.

**Checkpoints removed (2026-11-19, user decision, shared disk at 100%)**: the `*.pt` of the closed experiments RF, B1, B2, B2b, B3, X7 (~21 GB) were deleted after their summaries, rank dumps and reports; each folder lists the removed files in `CHECKPOINTS_REMOVED.txt`. Rerunning `b1_explore.py` or a rank dump on those runs now needs retraining (deterministic).

- 2026-11-19 21:27: a GPU node rebooted unexpectedly (second node event of the day); 7046_1 (X3) NODE_FAIL, requeued by Slurm itself (Restarts=1), no manual action. gpu3 down at the time of the check, runs continue on gpu2.

**Checkpoints removed (2026-11-23, user decision, shared disk at 100%)**: 156 `*.pt` (14.3 GB) of X2, X3, X5, X1, only for runs whose per-triple ranks exist and reproduce the MRR of the metrics file (each folder: `CHECKPOINTS_REMOVED.txt`). Kept on purpose, 60 runs (6.6 GB) with no rank dump, where the `.pt` is the only source of per-triple ranks: all of X7c (36, split x7b), X2 `rgcn_selfonly_dmopt_long` (12), X3 `hybrid_kappa_x7b_mondo` (12).

**X6 finished (2026-11-30)**: all 18 runs done (12 Task A, 3 + 3 Task B); the summary 7068 had failed (2026-11-24, 4 attempts) only because bx_summary.py required 12 seeds in every cell while PREREG_X6 plans 3 on Task B. Fixed with `n_seeds` in EXPERIMENTS["X6"] (bx_run.py, read by bx_summary.py; pre-registration unchanged, no result rerun; the --check of X7c, X2, X3, X5, X1 still passes). The header of the summary says which cells have 3 seeds. Summary rerun as CPU job 12763: COMPLETE. No block-1 job left in the queue. Reports 11+ still to write.

**Block 1 reports written (2026-11-30)**: 11 X7c, 12 X2, 13 X3, 14 X5, 15 X1, 16 X6, 17 evaluation, in `docs/block1/`; TODO, READMEs, thesis evaluation and HTML page updated. X6b = NBFNet on x7b + Mondo completed to 12 seeds (array 12764, summary 12765; seeds 0-2 copied from X6_v1), kept out of the reports (user decision). X3 Task A `hybrid_kappa` retrained in `results/X3_kappa` (job 12766) only to recover the learned gamma/kappa, lost with the checkpoints deleted on 2026-11-23: MRR must match X3_v1.

**2026-12-02**: X3_kappa (12766) reproduces X3_v1 Task A MRR and best epoch exactly (12/12); learned kappa 3.1-4.6, gamma 0.53-0.72, mean g 0.61 on nodes without supervision vs 0.41 with (report 13 updated). X6b COMPLETE 2026-12-01 (12764, summary 12765, all checks passed); result not opened, kept in reserve. X8_v1 (Task A patience 300, 12778/12779) and ctlcheck 12782/12783 were launched by another session, not by this one.

**2026-12-03, results evaluated for the paper**: X6b opened (0.118 ± 0.025, both pre-registered predictions confirmed) and X8 (Task A patience 300, run by another session) used as the untruncated Task A reference. Report 18 (`docs/block1/18_X6b_X8_e_controlli_trasversali.md`): budget table per cell, exploratory comparisons vs R-GCN patience 300, Holm over all 45 primary tests (no verdict changes). Report 17 rewritten as the evaluation for the paper; `docs/block1/report_blocco1.html` updated. No job in the queue from this session.
