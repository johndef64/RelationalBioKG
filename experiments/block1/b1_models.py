"""
b1_models.py — registry of the models that block 1 adds to the v1.0.0 ones.

train_b1.py builds a model of this registry when --model names one of its entries, and falls back
to train_and_eval.get_model (v1.0.0, unchanged) for the v1 names (rgcn, rgat, compgcn, distmult).

A model must have the interface of the v1 encoders, because it goes through the v1 training loop
and evaluation unchanged:
    forward(x_dict, edge_index) -> node embeddings (num_entities x d)
    distmult(embedding, triplets) -> raw scores (logits), one per triple
    reg_loss(embedding, triplets) -> scalar L2 penalty of the decoder inputs

An entry is a Spec:
    base      the v1 model whose hyperparameter block of --config the new model starts from
              (train_b1.py copies it into the run folder, then applies the entry's defaults and the
              --override flags, in that order);
    defaults  hyperparameters that the v1 block does not have (for example a gate initialisation);
    build     build(params, in_channels_dict, num_nodes_per_type, num_entities, num_relations,
                    device) -> nn.Module, with params = the merged hyperparameter block.

The entry `rgcn_v1` builds exactly the thesis R-GCN through this path. It is not an experiment: it
is the control of test_equivalence.py, which checks that a registered model goes through
train_b1.py with the same numbers as the v1 model it copies.
"""
from dataclasses import dataclass, field
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))   # src/
from typing import Callable

import torch.nn.functional as F


@dataclass(frozen=True)
class Spec:
    base: str
    build: Callable
    defaults: dict = field(default_factory=dict)
    doc: str = ""


def _conv_channels(p):
    return {f"layer_{x}": p[f"layer_{x}"] for x in range(p["conv_layer_num"])}


def _build_rgcn_v1(p, in_channels_dict, num_nodes_per_type, num_entities, num_relations, device):
    # Same constructor call as train_and_eval.get_model for 'rgcn' (v1.0.0), argument by argument.
    from src.hetero_rgcn import HeterogeneousRGCN
    return HeterogeneousRGCN(in_channels_dict, p["mlp_out_layer"], p["mlp_out_layer"], _conv_channels(p),
                             num_nodes_per_type, num_entities, num_relations + 1, p["conv_layer_num"],
                             p["num_bases"], activation_function=F.relu, device=device)


# ---------------------------------------------------------------------------------------------
# B1: R-GCN with a ReZero gate on the neighbour term.
#
# The v1 layer has no root weight: the self-loop is one more relation, so a node's output is
#     h_i = W_self x_i + sum_{r != self} W_r mean_{j in N_r(i)} x_j + b.
# The gated layer multiplies the neighbour term by a learned scalar alpha (one per layer):
#     h_i = W_self x_i + alpha * sum_{r != self} W_r mean_{j in N_r(i)} x_j + b.
# With alpha = 0 (ReZero initialisation, Bachlechner et al. 2021) the encoder is a per-node linear
# map of the node's own embedding, so the model starts as a DistMult with a linear projection, and
# it uses the context only as much as training pushes alpha away from 0. Question B1 (plan section 4,
# fact A2): is the Task B collapse of R-GCN a matter of this parametrisation?
#
# Implementation: the gate scales the relation weights W_r (r != self) before the v1 aggregation,
# which is algebraically the same as scaling the neighbour term. The v1 class is reused and only the
# conv layers change class after construction, so every v1 parameter is initialised exactly as in
# the v1 model with the same seed: the gate is the only difference at epoch 0 (alpha is created
# after the v1 initialisation and consumes no random numbers).
# Note: the v1 training loop uses one AdamW for all parameters, so weight decay also pulls alpha
# toward 0 (toward the encoder-free model). Recorded in the pre-registration.
# ---------------------------------------------------------------------------------------------
import torch
import torch.nn as nn

from src.hetero_rgcn import RGCNConv, stack_matrices, sum_sparse
from src.deterministic_ops import spmm as det_spmm


class GatedRGCNConv(RGCNConv):
    """v1 RGCNConv whose non-self relations are scaled by a learned scalar gate (see above)."""

    def forward(self, node_embeddings, triples, device):
        weights = torch.einsum('rb, bio -> rio', self.att, self.basis)
        is_self = torch.zeros(self.every_relation, device=weights.device)
        is_self[self.self_rel] = 1.0
        scale = is_self + (1.0 - is_self) * self.alpha          # 1 for self, alpha elsewhere
        weights = weights * scale[:, None, None]
        adj_indices, adj_size = stack_matrices(triples, self.every_node, self.every_relation)
        vals = torch.ones(adj_indices.size(0), dtype=torch.float, device=device)
        sums = sum_sparse(adj_indices, vals, adj_size, device=device)
        vals = vals / sums
        af = det_spmm(adj_indices.T, vals, adj_size[0], adj_size[1], node_embeddings)
        af = af.view(self.every_relation, adj_size[1], self.in_channels)
        output = torch.einsum('rio, rni -> no', weights, af)
        if self.bias is not None:
            output = torch.add(output, self.bias)
        return output


def _build_rgcn_gate(p, in_channels_dict, num_nodes_per_type, num_entities, num_relations, device):
    model = _build_rgcn_v1(p, in_channels_dict, num_nodes_per_type, num_entities, num_relations, device)
    # relation ids (src/utils.py): forward 0..R-1, reverse R..2R-1, self = 2R = num_relations - 1;
    # the model allocates num_relations + 1 slots (the last one is never used by an edge).
    self_rel = num_relations - 1
    for conv in model.conv_layers:
        conv.__class__ = GatedRGCNConv
        conv.self_rel = self_rel
        conv.alpha = nn.Parameter(torch.tensor(float(p["gate_init"])))
    return model


REGISTRY = {
    "rgcn_v1": Spec(base="rgcn", build=_build_rgcn_v1,
                    doc="the thesis R-GCN, built through the block-1 registry (equivalence control)"),
    "rgcn_gate": Spec(base="rgcn", build=_build_rgcn_gate, defaults={"gate_init": 0.0},
                      doc="B1: R-GCN with a ReZero gate (alpha, init gate_init) on the neighbour term"),
}


# ---------------------------------------------------------------------------------------------
# B3: R-GCN without the neighbour term (hard ablation).
#
# B1 (exploratory analysis, b1_explore.py) showed that the ReZero gate does not reduce the weight of
# the neighbour term: alpha settles at about +/-0.1 and the relation weights W_r grow by ~1/alpha, so
# ||neighbour|| / ||self|| is the same as without the gate (scale symmetry alpha * W_r). The hard
# ablation removes the neighbour term: the forward pass keeps only the self-loop edges, so every
# node's output is W_self x_i + b, a per-node linear map of its own free embedding (an encoder-free
# model with a shared linear projection). Parameters and their initialisation are those of the v1
# model (class swap after construction, no random numbers consumed); the unused W_r stay in the
# model and receive no gradient.
# ---------------------------------------------------------------------------------------------
from src.hetero_rgcn import HeterogeneousRGCN


class SelfOnlyRGCN(HeterogeneousRGCN):
    def forward(self, x_dict, edge_index):
        return super().forward(x_dict, edge_index[edge_index[:, 1] == self.self_rel])


def _build_rgcn_selfonly(p, in_channels_dict, num_nodes_per_type, num_entities, num_relations, device):
    model = _build_rgcn_v1(p, in_channels_dict, num_nodes_per_type, num_entities, num_relations, device)
    model.__class__ = SelfOnlyRGCN
    model.self_rel = num_relations - 1
    return model


REGISTRY["rgcn_selfonly"] = Spec(base="rgcn", build=_build_rgcn_selfonly,
                                 doc="B3: R-GCN with the neighbour term removed (self-loop edges only)")


# ---------------------------------------------------------------------------------------------
# X3: hybrid model, a free embedding plus a context term dosed by the node's supervision degree.
#
#     z_i = f_i + g(n_i) * u_i
#
# f_i   free output embedding (the DistMult part), initialised at ZERO: a node that never appears in a
#       training target edge has no identity term at all, instead of an untrained random vector
#       (future_works/MAPPA.md, X3, "attenzioni").
# u_i   the NEIGHBOUR term of the v1 R-GCN layer (self-loop edges removed, so no W_self x_i: the
#       identity role is f's), rescaled by its global root-mean-square to a fixed scale s0, the RMS
#       of the DistMult initialisation U(-6/sqrt(d), 6/sqrt(d)). The global normalisation removes the
#       scale symmetry g * W_r that made the ReZero gate of B1 inert: multiplying every W_r (and the bias)
#       by c no longer changes u, so g is identified.
# g(n)  'kappa': gamma / (1 + n / kappa), n = the node's degree in the TRAINING target edges of the
#       split (head or tail), gamma and kappa learned (log-parametrised, init 1 and kappa_init);
#       'const': gamma (learned), the same weight for every node (control).
# Decoder and regularisation: those of the v1 R-GCN (its relation embeddings, dimension = last conv
# layer). The training split degrees come from train_b1.py / b1_dump_ranks.py, which hand the
# training triples to set_train_triplets() before the model is built (the model never sees val/test).
# Note: the v1 loop uses one AdamW for all parameters, so weight decay also pulls log_gamma and
# log_kappa toward 0 (gamma, kappa toward 1). Recorded in the pre-registration.
# ---------------------------------------------------------------------------------------------
import math

TRAIN_TRIPLETS = None


def set_train_triplets(triplets):
    """Training target triples (num x 3, entity ids) of the current split; used for the degrees n_i."""
    global TRAIN_TRIPLETS
    TRAIN_TRIPLETS = triplets.detach().cpu() if triplets is not None else None


class HybridRGCN(nn.Module):
    def __init__(self, encoder, num_entities, dim, degree, mode, kappa_init, gamma_init=1.0):
        super().__init__()
        self.encoder = encoder
        self.mode = mode
        self.free = nn.Parameter(torch.zeros(num_entities, dim))
        self.register_buffer("degree", degree.float())
        self.log_gamma = nn.Parameter(torch.tensor(math.log(gamma_init)))
        self.log_kappa = nn.Parameter(torch.tensor(math.log(kappa_init))) if mode == "kappa" else None
        self.s0 = 6.0 / math.sqrt(3.0 * dim)       # RMS of U(-6/sqrt(d), 6/sqrt(d))
        self.self_rel = encoder.self_rel

    @property
    def device(self):
        return self.encoder.device

    @device.setter
    def device(self, value):
        self.encoder.device = value

    def weights(self):
        gamma = self.log_gamma.exp()
        if self.mode == "const":
            return gamma.expand_as(self.degree)
        return gamma / (1.0 + self.degree / self.log_kappa.exp())

    def forward(self, x_dict, edge_index):
        u = self.encoder(x_dict, edge_index[edge_index[:, 1] != self.self_rel])
        u = u * (self.s0 / (u.pow(2).mean().sqrt() + 1e-12))
        return self.free + self.weights()[:, None] * u

    def distmult(self, embedding, triplets):
        return self.encoder.distmult(embedding, triplets)

    def reg_loss(self, embedding, triplets):
        return self.encoder.reg_loss(embedding, triplets)


def _build_hybrid(mode):
    def build(p, in_channels_dict, num_nodes_per_type, num_entities, num_relations, device):
        if TRAIN_TRIPLETS is None:
            raise RuntimeError("hybrid model: the training triples were not set (set_train_triplets)")
        enc = _build_rgcn_v1(p, in_channels_dict, num_nodes_per_type, num_entities, num_relations, device)
        enc.self_rel = num_relations - 1
        t = TRAIN_TRIPLETS
        deg = torch.bincount(torch.cat([t[:, 0], t[:, 2]]), minlength=num_entities)[:num_entities]
        dim = p[f"layer_{p['conv_layer_num'] - 1}"]
        return HybridRGCN(enc, num_entities, dim, deg, mode, float(p.get("kappa_init", 5.0)))
    return build


REGISTRY["hybrid_kappa"] = Spec(base="rgcn", build=_build_hybrid("kappa"), defaults={"kappa_init": 5.0},
                                doc="X3: z = f + gamma/(1+n/kappa) * neighbour term (normalised), f zero-init")
REGISTRY["hybrid_const"] = Spec(base="rgcn", build=_build_hybrid("const"),
                                doc="X3 control: z = f + gamma * neighbour term (normalised), f zero-init")


# ---------------------------------------------------------------------------------------------
# X5: hub control in the R-GCN aggregation (Task A).
#
# The v1 layer averages the messages of each relation: for the stacked row (r, i) every neighbour j
# with an edge (i, r, j) weighs 1 / d_r(i) (row normalisation; d_r(i) = edges of i in relation r).
# A hub neighbour (a GO term or a pathway shared by hundreds of proteins) then weighs as much as a
# specific one, which is one reading of why aggregation makes relatives alike (phase A, A3).
#   'sym'    symmetric normalisation, weight 1 / sqrt(d_r(i) * c_r(j)), c_r(j) = edges (., r, j)
#            (Kipf & Welling style; the row sums are no longer 1);
#   'invdeg' each neighbour weighs 1 / c_r(j), then the row is renormalised to sum 1: a weighted mean
#            in which hubs count less.
# Only the normalisation changes: parameters and their initialisation are the v1 ones (class swap
# after construction). The self loop (one edge per node) is unaffected by either rule.
# ---------------------------------------------------------------------------------------------
class NormRGCNConv(RGCNConv):
    """v1 RGCNConv with the normalisation rule self.norm in {'sym', 'invdeg'}."""

    def edge_values(self, adj_indices, adj_size, device):
        n = self.every_node
        rows = adj_indices[:, 0]                              # r * n + i
        cols = (rows // n) * n + adj_indices[:, 1]            # r * n + j
        d_row = torch.bincount(rows, minlength=adj_size[0]).float()
        d_col = torch.bincount(cols, minlength=adj_size[0]).float()
        if self.norm == "sym":
            return 1.0 / torch.sqrt(d_row[rows] * d_col[cols])
        w = 1.0 / d_col[cols]
        # row sums with the fixed-order sparse product (index_add_ on floats is not deterministic on GPU)
        ones = torch.ones(adj_size[1], 1, device=w.device)
        row_sum = det_spmm(adj_indices.T, w, adj_size[0], adj_size[1], ones)[:, 0]
        return w / row_sum[rows]

    def forward(self, node_embeddings, triples, device):
        weights = torch.einsum('rb, bio -> rio', self.att, self.basis)
        adj_indices, adj_size = stack_matrices(triples, self.every_node, self.every_relation)
        vals = self.edge_values(adj_indices, adj_size, device)
        af = det_spmm(adj_indices.T, vals, adj_size[0], adj_size[1], node_embeddings)
        af = af.view(self.every_relation, adj_size[1], self.in_channels)
        output = torch.einsum('rio, rni -> no', weights, af)
        if self.bias is not None:
            output = torch.add(output, self.bias)
        return output


def _build_rgcn_norm(norm):
    def build(p, in_channels_dict, num_nodes_per_type, num_entities, num_relations, device):
        model = _build_rgcn_v1(p, in_channels_dict, num_nodes_per_type, num_entities, num_relations, device)
        for conv in model.conv_layers:
            conv.__class__ = NormRGCNConv
            conv.norm = norm
        return model
    return build


REGISTRY["rgcn_symnorm"] = Spec(base="rgcn", build=_build_rgcn_norm("sym"),
                                doc="X5: R-GCN with symmetric normalisation 1/sqrt(d_r(i) c_r(j))")
REGISTRY["rgcn_invdeg"] = Spec(base="rgcn", build=_build_rgcn_norm("invdeg"),
                               doc="X5: R-GCN, neighbours weighted 1/c_r(j), rows renormalised (hubs count less)")


# ---------------------------------------------------------------------------------------------
# X1: richer decoders for the encoder-free model.
#
# Same interface and same parameter count as the v1 DistMultKGE (src/kge_distmult.py) with the E1 DistMult
# block of --config: an entity table of d real numbers = k = d/2 complex numbers, one row per relation.
#   'complex' ComplEx (Trouillon et al. 2016): score = Re(<h, r, conj(t)>); entities and relations
#             initialised as the v1 DistMult, U(-6/sqrt(d), 6/sqrt(d)).
#   'rotate'  RotatE (Sun et al. 2019): r = exp(i theta), score = margin - sum_k |h_k r_k - t_k|, margin 9;
#             entities U(-(margin+2)/k, (margin+2)/k), phases U(-pi, pi), as in the RotatE code.
# The score is the logit of the v1 loss (focal + adversarial negatives), unchanged. The L2 penalty is the
# v1 one (mean squares of the decoder inputs; for RotatE the phases are not penalised).
# ---------------------------------------------------------------------------------------------
class ComplexKGE(nn.Module):
    def __init__(self, num_entities, num_relations, dim, kind, margin=9.0, device="cuda:0"):
        super().__init__()
        if dim % 2:
            raise ValueError("the embedding size must be even (k = d/2 complex numbers)")
        self.device, self.kind, self.k, self.margin = device, kind, dim // 2, margin
        self.entity_embedding = nn.Embedding(num_entities, dim)
        if kind == "complex":
            bound = 6.0 / dim ** 0.5
            nn.init.uniform_(self.entity_embedding.weight, -bound, bound)
            self.relation_embedding = nn.Parameter(torch.empty(num_relations, dim))
            nn.init.uniform_(self.relation_embedding, -bound, bound)
        else:
            bound = (margin + 2.0) / self.k
            nn.init.uniform_(self.entity_embedding.weight, -bound, bound)
            self.relation_embedding = nn.Parameter(torch.empty(num_relations, self.k))   # phases
            nn.init.uniform_(self.relation_embedding, -math.pi, math.pi)

    def forward(self, x_dict, edge_index):
        return self.entity_embedding.weight

    def distmult(self, embedding, triplets):     # name kept for the v1 loop: the decoder score (logit)
        h, t = embedding[triplets[:, 0]], embedding[triplets[:, 2]]
        hr, hi, tr, ti = h[:, :self.k], h[:, self.k:], t[:, :self.k], t[:, self.k:]
        r = self.relation_embedding[triplets[:, 1]]
        if self.kind == "complex":
            rr, ri = r[:, :self.k], r[:, self.k:]
            return (hr * rr * tr + hi * rr * ti + hr * ri * ti - hi * ri * tr).sum(1)
        c, s = torch.cos(r), torch.sin(r)
        dr, di = hr * c - hi * s - tr, hr * s + hi * c - ti
        return self.margin - torch.sqrt(dr * dr + di * di + 1e-12).sum(1)

    def reg_loss(self, embedding, triplets):
        s, p, o = embedding[triplets[:, 0]], self.relation_embedding[triplets[:, 1]], embedding[triplets[:, 2]]
        if self.kind == "rotate":
            return s.pow(2).mean() + o.pow(2).mean()
        return s.pow(2).mean() + p.pow(2).mean() + o.pow(2).mean()


def _build_kge(kind):
    def build(p, in_channels_dict, num_nodes_per_type, num_entities, num_relations, device):
        # num_relations + 1 slots, as train_and_eval.get_model does for DistMultKGE
        return ComplexKGE(num_entities, num_relations + 1, p["mlp_out_layer"], kind, device=device)
    return build


REGISTRY["complex"] = Spec(base="distmult", build=_build_kge("complex"),
                           doc="X1: encoder-free ComplEx, same parameter count as the E1 DistMult")
REGISTRY["rotate"] = Spec(base="distmult", build=_build_kge("rotate"),
                          doc="X1: encoder-free RotatE (margin 9), same entity parameter count as the E1 DistMult")
