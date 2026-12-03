"""
Unit tests of the block-1 models on a tiny random graph (CPU, seconds). Run from the repository root:
    python experiments/block1/test_b1_models.py

rgcn_gate:
  - with alpha = 1 its output equals the v1 R-GCN output with the same parameters;
  - with alpha = 0 its output depends only on the node's own embedding (self-loop term + bias);
  - its v1 parameters are initialised exactly as the v1 model with the same seed;
  - alpha receives a gradient.
rgcn_selfonly: equals v1 on self-loop edges only.
hybrid_kappa / hybrid_const (X3): training-split degrees; zero-init free part; z = f + g(n) * normalised
  neighbour term; g decreasing in n; invariance to a global scale of (W_r, b); gradients; constant g.
rgcn_symnorm / rgcn_invdeg (X5): v1 initialisation; inverse-degree rows sum to 1; symmetric weight on an
  edge; self loops alone give the v1 output.
complex / rotate (X1): ComplEx with real parts only is DistMult; RotatE with angle 0 is margin - |h - t|.
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
import b1_models  # noqa: E402

P = {"conv_layer_num": 1, "layer_0": 6, "mlp_out_layer": 5, "num_bases": 3, "gate_init": 0.0}


def tiny_graph(n=12, R=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    m = 30
    h, t = torch.randint(0, n, (m,), generator=g), torch.randint(0, n, (m,), generator=g)
    r = torch.randint(0, R, (m,), generator=g)
    fwd = torch.stack([h, r, t], 1)
    rev = torch.stack([t, r + R, h], 1)
    self_rel = 2 * R
    loops = torch.stack([torch.arange(n), torch.full((n,), self_rel), torch.arange(n)], 1)
    return torch.cat([fwd, rev, loops]), 2 * R + 1      # index, num_relations (as in train_and_eval)


def build(name, num_relations, seed=1):
    torch.manual_seed(seed)
    in_ch = {"A": None, "B": None}
    nodes = {"A": 5, "B": 7}
    return b1_models.REGISTRY[name].build(dict(P), in_ch, nodes, 12, num_relations, "cpu")


def main():
    index, num_relations = tiny_graph()
    x = {"A": None, "B": None}
    v1, gate = build("rgcn_v1", num_relations), build("rgcn_gate", num_relations)
    ok = True

    same_init = all(torch.equal(a, gate.state_dict()[k]) for k, a in v1.state_dict().items())
    print(f"[{'PASS' if same_init else 'FAIL'}] v1 parameters initialised as the v1 model"); ok &= same_init

    with torch.no_grad():
        gate.conv_layers[0].alpha.fill_(1.0)
        d1 = (gate(x, index) - v1(x, index)).abs().max().item()
    print(f"[{'PASS' if d1 < 1e-5 else 'FAIL'}] alpha=1 equals v1 (max diff {d1:.2e})"); ok &= d1 < 1e-5

    with torch.no_grad():
        gate.conv_layers[0].alpha.fill_(0.0)
        out0 = gate(x, index)
        only_self = index[index[:, 1] == num_relations - 1]
        out_self = gate(x, only_self)
        d0 = (out0 - out_self).abs().max().item()
    print(f"[{'PASS' if d0 < 1e-5 else 'FAIL'}] alpha=0 uses only the node itself (max diff {d0:.2e})"); ok &= d0 < 1e-5

    out = gate(x, index)
    trip = torch.tensor([[0, 0, 3], [1, 1, 4]])
    gate.distmult(out, trip).sum().backward()
    g = gate.conv_layers[0].alpha.grad
    has = g is not None and g.abs().item() > 0
    print(f"[{'PASS' if has else 'FAIL'}] alpha receives a gradient ({None if g is None else g.item():.3e})"); ok &= has

    so = build("rgcn_selfonly", num_relations)
    same = all(torch.equal(a, so.state_dict()[k]) for k, a in v1.state_dict().items())
    print(f"[{'PASS' if same else 'FAIL'}] rgcn_selfonly: v1 parameters initialised as the v1 model"); ok &= same
    with torch.no_grad():
        ds = (so(x, index) - v1(x, only_self)).abs().max().item()
    print(f"[{'PASS' if ds < 1e-6 else 'FAIL'}] rgcn_selfonly equals v1 on self-loop edges only (max diff {ds:.2e})"); ok &= ds < 1e-6

    # ---- X3 hybrid ----
    trip_train = torch.tensor([[0, 0, 3], [0, 0, 4], [1, 0, 3], [2, 1, 5]])
    b1_models.set_train_triplets(trip_train)
    hk = build("hybrid_kappa", num_relations)
    hc = build("hybrid_const", num_relations)
    deg_ok = hk.degree.tolist()[:6] == [2, 1, 1, 2, 1, 1]
    print(f"[{'PASS' if deg_ok else 'FAIL'}] hybrid: degrees from the training triples ({hk.degree.tolist()[:6]})"); ok &= deg_ok
    zero = hk.free.abs().max().item() == 0.0
    print(f"[{'PASS' if zero else 'FAIL'}] hybrid: free embeddings start at zero"); ok &= zero
    with torch.no_grad():
        z = hk(x, index)
        nb = hk.encoder(x, index[index[:, 1] != num_relations - 1])
        u = nb * (hk.s0 / nb.pow(2).mean().sqrt())
        dz = (z - hk.weights()[:, None] * u).abs().max().item()
    print(f"[{'PASS' if dz < 1e-5 else 'FAIL'}] hybrid: z = f + g(n) * normalised neighbour term (max diff {dz:.2e})"); ok &= dz < 1e-5
    w = hk.weights()
    mono = bool((w[0] < w[1]) and (w[1] == w[2]))   # degree 2 weighs less than degree 1
    print(f"[{'PASS' if mono else 'FAIL'}] hybrid_kappa: g decreases with the degree"); ok &= mono
    with torch.no_grad():                            # scale symmetry removed: scaling every W_r changes nothing
        conv = hk.encoder.conv_layers[0]
        conv.att.mul_(3.0)                           # every W_r = att . basis, and the bias, times 3
        if conv.bias is not None:
            conv.bias.mul_(3.0)
        dsc = (hk(x, index) - z).abs().max().item()
        conv.att.div_(3.0)
        if conv.bias is not None:
            conv.bias.div_(3.0)
    print(f"[{'PASS' if dsc < 1e-5 else 'FAIL'}] hybrid: output invariant to a global scale of (W_r, b) (max diff {dsc:.2e})"); ok &= dsc < 1e-5
    zc = hc(x, index)
    hc.distmult(zc, trip).sum().backward()
    grads = all(t.grad is not None and t.grad.abs().sum() > 0 for t in (hc.free, hc.log_gamma))
    print(f"[{'PASS' if grads else 'FAIL'}] hybrid_const: free part and gamma receive gradients"); ok &= grads
    const = bool(torch.allclose(hc.weights(), hc.weights()[0].expand_as(hc.weights())))
    print(f"[{'PASS' if const else 'FAIL'}] hybrid_const: same weight for every node"); ok &= const
    b1_models.set_train_triplets(None)

    # ---- X5 normalisations ----
    sym, inv = build("rgcn_symnorm", num_relations), build("rgcn_invdeg", num_relations)
    same5 = all(torch.equal(a, sym.state_dict()[k]) and torch.equal(a, inv.state_dict()[k]) for k, a in v1.state_dict().items())
    print(f"[{'PASS' if same5 else 'FAIL'}] X5: v1 parameters initialised as the v1 model"); ok &= same5
    from src.hetero_rgcn import stack_matrices as _sm
    conv = inv.conv_layers[0]
    ai, asz = _sm(index, conv.every_node, conv.every_relation)
    v = conv.edge_values(ai, asz, "cpu")
    rs = torch.zeros(asz[0]).index_add_(0, ai[:, 0], v)
    rows_one = bool(torch.allclose(rs[rs > 0], torch.ones_like(rs[rs > 0])))
    print(f"[{'PASS' if rows_one else 'FAIL'}] rgcn_invdeg: every row sums to 1"); ok &= rows_one
    e = 0
    n_ = conv.every_node
    r_, i_, j_ = ai[e, 0] // n_, ai[e, 0] % n_, ai[e, 1]
    d_ri = int((ai[:, 0] == ai[e, 0]).sum())
    c_rj = int(((ai[:, 0] // n_ == r_) & (ai[:, 1] == j_)).sum())
    vs = sym.conv_layers[0].edge_values(ai, asz, "cpu")[e].item()
    sym_ok = abs(vs - 1.0 / (d_ri * c_rj) ** 0.5) < 1e-6
    print(f"[{'PASS' if sym_ok else 'FAIL'}] rgcn_symnorm: weight 1/sqrt(d_r(i) c_r(j)) on an edge ({vs:.4f})"); ok &= sym_ok
    with torch.no_grad():
        dself = (sym(x, only_self) - v1(x, only_self)).abs().max().item()
    print(f"[{'PASS' if dself < 1e-6 else 'FAIL'}] X5: self loops alone give the v1 output (max diff {dself:.2e})"); ok &= dself < 1e-6

    # ---- X1 decoders ----
    torch.manual_seed(3)
    cx = b1_models.REGISTRY["complex"].build({"mlp_out_layer": 8}, {}, {}, 12, num_relations, "cpu")
    ro = b1_models.REGISTRY["rotate"].build({"mlp_out_layer": 8}, {}, {}, 12, num_relations, "cpu")
    E = cx(x, index)
    with torch.no_grad():
        cx.relation_embedding[:, 4:] = 0.0                 # real relations
        Er = E.clone(); Er[:, 4:] = 0.0                    # real entities
        dm = (Er[trip[:, 0], :4] * cx.relation_embedding[trip[:, 1], :4] * Er[trip[:, 2], :4]).sum(1)
        dcx = (cx.distmult(Er, trip) - dm).abs().max().item()
    print(f"[{'PASS' if dcx < 1e-6 else 'FAIL'}] complex: with real parts only it is DistMult (max diff {dcx:.2e})"); ok &= dcx < 1e-6
    with torch.no_grad():
        ro.relation_embedding.zero_()                      # rotation by angle 0 = identity
        Eo = ro(x, index)
        h, t = Eo[trip[:, 0]], Eo[trip[:, 2]]
        ref = 9.0 - torch.sqrt((h[:, :4] - t[:, :4]) ** 2 + (h[:, 4:] - t[:, 4:]) ** 2).sum(1)
        dro = (ro.distmult(Eo, trip) - ref).abs().max().item()
    print(f"[{'PASS' if dro < 1e-5 else 'FAIL'}] rotate: angle 0 gives margin - |h - t| (max diff {dro:.2e})"); ok &= dro < 1e-5

    print("ALL OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
