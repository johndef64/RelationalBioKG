"""
control_models.py — models of the control experiments that are not in the v1.0.0 release.

train_control.py builds a model of this registry when --model names one of its entries, and falls back to
train_and_eval.get_model (v1.0.0, unchanged) for the v1 names. A model has the interface of the v1 encoders
(forward, distmult, reg_loss), so it goes through the v1 training loop and evaluation unchanged.

  rgcn_v1        the released R-GCN built through this registry: the control of the equivalence test
  rgcn_selfonly  R-GCN without the neighbour term: only the self-loop edges are kept, so the output of a node is
                 W_self x_i + b, a per-node linear map of its own embedding. Parameters and initialisation are
                 those of the v1 model (class swap after construction, no random numbers consumed); the unused
                 relation weights stay in the model and receive no gradient.
"""
from dataclasses import dataclass, field
import os
import sys
from typing import Callable

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))   # src/

import torch.nn.functional as F  # noqa: E402

from src.hetero_rgcn import HeterogeneousRGCN  # noqa: E402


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
    return HeterogeneousRGCN(in_channels_dict, p["mlp_out_layer"], p["mlp_out_layer"], _conv_channels(p),
                             num_nodes_per_type, num_entities, num_relations + 1, p["conv_layer_num"],
                             p["num_bases"], activation_function=F.relu, device=device)


class SelfOnlyRGCN(HeterogeneousRGCN):
    def forward(self, x_dict, edge_index):
        return super().forward(x_dict, edge_index[edge_index[:, 1] == self.self_rel])


def _build_rgcn_selfonly(p, in_channels_dict, num_nodes_per_type, num_entities, num_relations, device):
    model = _build_rgcn_v1(p, in_channels_dict, num_nodes_per_type, num_entities, num_relations, device)
    model.__class__ = SelfOnlyRGCN
    model.self_rel = num_relations - 1
    return model


REGISTRY = {
    "rgcn_v1": Spec(base="rgcn", build=_build_rgcn_v1),
    "rgcn_selfonly": Spec(base="rgcn", build=_build_rgcn_selfonly),
}
