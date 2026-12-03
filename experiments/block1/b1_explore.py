"""
b1_explore.py — EXPLORATORY analyses of B1, written after the pre-registered summary (b1_summary.py)
had been read. Nothing here is a confirmatory test; it is reported as exploratory.

1. Convergence. At 400 dimensions some seeds never started learning (best epoch 15-40, MRR ~0.002):
   with the E1 learning rate the first epochs are unstable, an early noise peak of M becomes the
   best checkpoint and early stopping (patience 50) ends the run before learning starts. Rule used
   here, fixed before computing: a run "converged" if its best epoch is >= 100. Paired differences
   against E1 R-GCN on the converged seeds only.
2. Weight of the neighbour term. For every R-GCN checkpoint (E1 R-GCN, rgcn_d400, gate_e1dim,
   gate_d400) one forward pass splits the layer output into the self term (W_self x_i, from the
   self-loop edges only) and the neighbour term (alpha * sum_r W_r mean x_j for the gated model,
   alpha = 1 for the v1 one). Reported: median over nodes of ||neighbour|| / ||self||, for the
   candidate diseases and for the drugs of the target relation.

Usage: PYTHONHASHSEED=0 python experiments/block1/b1_explore.py --out_dir experiments/block1/results/B1_v1
Writes summary/b1_TREATS_exploratory.md (+ CSV). GPU recommended (the 400-dim forward needs ~10 GB).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
from b1_summary import fmt, fp, paired_stats  # noqa: E402
from x0a_distance_curve import E1  # noqa: E402

TASK = "TREATS"
CONVERGED_MIN_EPOCH = 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()
    os.chdir(ROOT)
    import torch
    import drug_eval
    import b1_models

    per = pd.read_csv(os.path.join(args.out_dir, "summary", f"b1_{TASK}_per_seed.csv"))
    L = ["# B1 — exploratory analyses (Task B)\n",
         "Written after reading the pre-registered summary `b1_TREATS.md`. **Exploratory**: no claim here is "
         "a pre-registered test. Code: `experiments/block1/b1_explore.py`.\n",
         f"## 1. Converged seeds only (best epoch ≥ {CONVERGED_MIN_EPOCH})\n",
         "| cell | converged / 12 | MRR (converged) | Δ vs E1 R-GCN, same seeds [95% CI] | p (paired t, two-sided) |",
         "|---|---|---|---|---|"]
    e1 = per[per.cell == "E1_rgcn"].set_index("seed")
    for cell in ["rgcn_d400", "gate_e1dim", "gate_d400"]:
        d = per[per.cell == cell].set_index("seed")
        ok = d[d.best_epoch >= CONVERGED_MIN_EPOCH]
        s = paired_stats(e1.loc[ok.index, "MRR"].values, ok["MRR"].values)
        L.append(f"| {cell} | {len(ok)} | {fmt(ok['MRR'])} | {s['delta']:+.3f} [{s['ci_low']:+.3f}, {s['ci_high']:+.3f}] | {fp(s['p_t'])} |")

    # ---- 2. neighbour vs self ----
    p0 = json.load(open(os.path.join(E1[TASK]["models"]["R-GCN"], "rgcn_params.json")))
    out = drug_eval.get_dataset_for_drug_eval(E1[TASK]["tsv"], TASK, float(p0["validation_size"]), float(p0["test_size"]),
                                              True, int(p0["split_seed"]), float(p0["undersample_rate"]))
    (in_ch, nnpt, n_ent, n_rel, train_t, train_index, feats, val_t, test_t, _, ent2id, rel2id, _) = out
    allt = torch.cat([train_t, val_t, test_t]).numpy()
    tails, heads = np.unique(allt[:, 2]), np.unique(allt[:, 0])
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feats = {k: (v.to(dev) if v is not None else None) for k, v in feats.items()}
    full = train_index.to(dev)
    self_only = full[full[:, 1] == n_rel - 1]

    jobs = [("E1_rgcn", os.path.join(E1[TASK]["models"]["R-GCN"], f"rgcn_run{k}.pt"), None, 42 + k) for k in range(12)]
    for cell in ["rgcn_d400", "gate_e1dim", "gate_d400"]:
        model = "rgcn_gate" if cell.startswith("gate") else "rgcn"
        for k in range(12):
            rd = os.path.join(args.out_dir, "runs", f"{TASK.lower()}_{cell}_s{k:02d}")
            jobs.append((cell, os.path.join(rd, f"{model}_run0.pt"), rd, 42 + k))
    rows = []
    for cell, ckpt, rd, seed in jobs:
        if rd is None:
            p = json.load(open(os.path.join(ROOT, "src", "models_params.json")))[p0["config"]]["rgcn"]
            build = b1_models._build_rgcn_v1
        else:
            prm = json.load(open(os.path.join(rd, ("rgcn_gate" if cell.startswith("gate") else "rgcn") + "_params.json")))
            p = json.load(open(os.path.join(rd, "b1_hparams.json")))[prm["config"]][prm["model"]]
            build = b1_models.REGISTRY[prm["model"]].build if prm["model"] in b1_models.REGISTRY else b1_models._build_rgcn_v1
        m = build(p, in_ch, nnpt, n_ent, n_rel, dev)
        m.load_state_dict(torch.load(ckpt, map_location="cpu"))
        m = m.to(dev).eval()
        m.device = dev
        conv = m.conv_layers[0]
        with torch.no_grad():
            x = torch.cat([m.mlp_dict[t](torch.arange(nnpt[t], device=dev)) for t in feats])
            bias = conv.bias if conv.bias is not None else 0
            h_full = conv(x, full, dev) - bias
            h_self = conv(x, self_only, dev) - bias
            nb = (h_full - h_self).norm(dim=1)
            se = h_self.norm(dim=1).clamp_min(1e-12)
            ratio = (nb / se).cpu().numpy()
        alpha = float(conv.alpha.item()) if hasattr(conv, "alpha") else 1.0
        rows.append({"cell": cell, "seed": seed, "alpha": alpha,
                     "neighbour/self | candidate diseases": float(np.median(ratio[tails])),
                     "neighbour/self | drugs": float(np.median(ratio[heads])),
                     "best_epoch": int(per[(per.cell == cell) & (per.seed == seed)]["best_epoch"].iloc[0])})
        print(f"[b1x] {cell} seed {seed}: alpha {alpha:+.3f}, ratio diseases {rows[-1]['neighbour/self | candidate diseases']:.3f}, "
              f"drugs {rows[-1]['neighbour/self | drugs']:.3f}", flush=True)
        del m
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    L += ["\n## 2. Weight of the neighbour term: median over nodes of ‖neighbour term‖ / ‖self term‖\n",
          "Self term = W_self·x_i (self-loop edges only); neighbour term = the rest of the layer output (α already "
          "applied in the gated cells). Converged seeds only for the 400-dim cells.\n",
          "| cell | α | ratio, candidate diseases | ratio, drugs |", "|---|---|---|---|"]
    for cell in ["E1_rgcn", "rgcn_d400", "gate_e1dim", "gate_d400"]:
        sub = df[(df.cell == cell) & (df.best_epoch >= CONVERGED_MIN_EPOCH)]
        L.append(f"| {cell} | {fmt(sub['alpha']) if cell.startswith('gate') else '1 (no gate)'} | "
                 f"{fmt(sub['neighbour/self | candidate diseases'])} | {fmt(sub['neighbour/self | drugs'])} |")
    path = os.path.join(args.out_dir, "summary", f"b1_{TASK}_exploratory")
    with open(path + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    df.to_csv(path + "_neighbour_ratio.csv", index=False)
    print(f"[b1x] written {path}.md")


if __name__ == "__main__":
    main()
