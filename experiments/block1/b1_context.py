"""
b1_context.py — B2: context triples as supervision ("multi-relational KGE"), injected into the v1 loop.

In the thesis the encoder-free DistMult is trained on the target relation only (finding F1): it
never sees the context graph, so it is a matrix factorisation of the target matrix and not the
multi-relational KGE of the literature. B2 adds the context to the LOSS, without message passing.

How (no v1 file changes; installed by train_b1.py --context_loss RATIO):
  - train_and_eval.SupervisionSampler is subclassed. At each epoch, after the v1 sampler has drawn
    the supervision positives of the target relation (--disjoint_supervision), it appends
    k = round(RATIO * n_supervision) context triples drawn uniformly without replacement from the
    forward context edges of the training graph (every non-target relation, reverse copies and
    self-loops excluded), with a generator of its own (seed 10^7 + run seed + epoch), so the target
    part of the epoch is the same as in E1.
  - train_and_eval.negative_sampling_filtered is wrapped: when a call contains context positives
    (training calls only), the context edges are added to its set of known true triples, so the
    type-constrained negatives of each context relation are drawn from that relation's full head
    and tail pools and never hit a known context fact. Validation and test calls contain target
    triples only and go through untouched: their negatives are those of E1.
  - Context and target positives share the v1 loss (focal + adversarially weighted negatives) with
    equal per-triple weight. Evaluation is unchanged (target relation only).
It needs --disjoint_supervision > 0 (the protocol v2 setting of E1), because it hooks the sampler.
"""
import numpy as np
import torch


def install(tae, ratio):
    if ratio <= 0:
        return
    v1_sampler, v1_neg = tae.SupervisionSampler, tae.negative_sampling_filtered
    state = {}

    class ContextSupervisionSampler(v1_sampler):
        def __init__(self, train_index, train_triplets, num_relations, sup_ratio, oversample_rate, seed):
            super().__init__(train_index, train_triplets, num_relations, sup_ratio, oversample_rate, seed)
            rel = self.base_index[:, 1]
            self.context = self.base_index[rel < self.num_rel_dir].cpu()      # forward context edges
            self.ctx_seed = int(seed)
            state["context"] = self.context.numpy().astype(np.int64)
            state["target_rels"] = set(torch.unique(torch.as_tensor(train_triplets)[:, 1]).tolist())
            print(f"[b2] context supervision: {len(self.context):,} forward context edges in "
                  f"{len(torch.unique(self.context[:, 1]))} relations; per epoch {ratio} x the supervision "
                  f"positives", flush=True)

        def sample(self, epoch):
            epoch_index, supervision = super().sample(epoch)
            k = min(len(self.context), int(round(ratio * supervision.size(0))))
            g = torch.Generator().manual_seed(10_000_000 + self.ctx_seed + int(epoch))
            idx = torch.randperm(len(self.context), generator=g)[:k]
            return epoch_index, torch.cat([supervision, self.context[idx]], dim=0)

    def negative_sampling_filtered(target_triplets, all_entities, negative_rate=1, all_true_triplets=None,
                                   seed=42, **kw):
        t = np.asarray(target_triplets)
        if ("context" in state and all_true_triplets is not None and len(t)
                and not set(np.unique(t[:, 1]).tolist()) <= state["target_rels"]):
            key = id(all_true_triplets)
            if state.get("ext_key") != key:
                state["ext"] = np.concatenate([np.asarray(all_true_triplets, dtype=np.int64), state["context"]])
                state["ext_key"] = key
            all_true_triplets = state["ext"]
        return v1_neg(target_triplets, all_entities, negative_rate, all_true_triplets, seed=seed, **kw)

    tae.SupervisionSampler = ContextSupervisionSampler
    tae.negative_sampling_filtered = negative_sampling_filtered
