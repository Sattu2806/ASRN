"""Experiment 3 — activation-optimised shared bases, per-layer residuals, adaptive basis groups.

Pretrained ViT-Tiny, real activations, no training. For each role group (qkv/proj/fc1/fc2 across
12 blocks) and budget, every method is fitted with stored params <= budget (exact counts reported):
  independent-aw        per-layer activation-aware SVD (reference)
  shared-in-aw          input-side shared basis, mean-Gram SVD init (Step 1)
  shared-in-opt         same, basis optimised directly for sum_i ||X_i (W_i - C_i B)||^2
  opt+res25 / opt+res50 optimised shared basis + per-layer low-rank residual (25% / 50% of budget)
  groups-m-contig       m shared bases over contiguous blocks of layers (m = 2, 4, 8)
  groups-m-sim          m shared bases, layers clustered by activation-weighted subspace overlap
Calibration Grams fit the methods; held-out Grams and val images evaluate them.
"""
from __future__ import annotations
import argparse, json, pathlib, time
import torch
import timm

from compression.adaptive import fit_grouped, fit_shared, layer_affinity, rel_out_err
from compression.budget import independent_params, rank_for_budget
from compression.svd_initializer import gram_whitener, low_rank_aw
from experiments.exp1_vit import input_grams, linear_groups, predict
from experiments.vit_data import load_split

METHODS = ["independent-aw", "shared-in-aw", "shared-in-opt", "opt+res25", "opt+res50",
           "groups-2-contig", "groups-4-contig", "groups-8-contig",
           "groups-2-sim", "groups-4-sim", "groups-8-sim"]


def fit(method, ws, grams, frac):
    layers, (out_f, in_f) = len(ws), ws[0].shape
    budget = int(frac * layers * out_f * in_f)
    if method == "independent-aw":
        r = min(rank_for_budget(out_f, in_f, layers, budget), min(out_f, in_f))
        w_hat = [a @ d for a, d in (low_rank_aw(w, r, gram_whitener(g)) for w, g in zip(ws, grams))]
        return w_hat, independent_params(out_f, in_f, layers, r), None
    if method == "shared-in-aw":
        return *fit_shared(ws, grams, budget, optimise=False), None
    if method == "shared-in-opt":
        return *fit_shared(ws, grams, budget), None
    if method.startswith("opt+res"):
        return *fit_shared(ws, grams, budget, residual_frac=int(method[7:]) / 100), None
    if method.startswith("groups"):
        _, m, kind = method.split("-")
        return fit_grouped(ws, grams, budget, int(m), similarity=kind == "sim")
    raise ValueError(method)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="vit_tiny_patch16_224.augreg_in21k_ft_in1k")
    p.add_argument("--data", required=True)
    p.add_argument("--calib", type=int, default=256)
    p.add_argument("--eval", type=int, default=1000)
    p.add_argument("--budgets", type=float, nargs="+", default=[0.5, 0.75])
    p.add_argument("--methods", nargs="+", default=METHODS)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--results", default="results/exp3_adaptive")
    a = p.parse_args()
    torch.manual_seed(0); torch.set_grad_enabled(False)

    model = timm.create_model(a.model, pretrained=True).eval()
    tf = timm.data.create_transform(**timm.data.resolve_data_config({}, model=model))
    xc, _ = load_split(a.data, "train", a.calib, tf)
    xe, ye = load_split(a.data, "val", a.eval, tf)
    groups = linear_groups(model)
    mods = {n: m for g in groups.values() for n, m in g}
    g_cal, g_val = input_grams(model, mods, xc, a.bs), input_grams(model, mods, xe, a.bs)
    orig = {n: m.weight.detach().clone() for n, m in mods.items()}
    base_pred = predict(model, xe, a.bs)
    base_acc = (base_pred == ye).float().mean().item()
    dense = sum(w.numel() for w in orig.values())
    print(f"baseline top-1 {base_acc:.4f}; dense {dense:,}", flush=True)

    affinity = {}
    for role, layers in groups.items():
        names = [n for n, _ in layers]
        affinity[role] = layer_affinity([orig[n].double() for n in names], [g_cal[n].double() for n in names]).tolist()

    rows = []
    for frac in a.budgets:
        for method in a.methods:
            t0, stored, info = time.time(), 0, {}
            for role, layers in groups.items():
                names = [n for n, _ in layers]
                ws = [orig[n].double() for n in names]
                w_hat, params, grp = fit(method, ws, [g_cal[n].double() for n in names], frac)
                stored += params
                info[role] = {"params": params, "budget": int(frac * sum(w.numel() for w in ws)), "groups": grp,
                              "output_err": sum(rel_out_err(w, h, g_val[n].double()).sqrt().item()
                                                for n, w, h in zip(names, ws, w_hat)) / len(names)}
                assert params <= info[role]["budget"], (method, role, params)
                for n, h in zip(names, w_hat):
                    mods[n].weight.copy_(h.float())
            pred = predict(model, xe, a.bs)
            for n, m in mods.items():
                m.weight.copy_(orig[n])
            row = {"budget": frac, "method": method, "params": stored, "params_frac": stored / dense,
                   "top1": (pred == ye).float().mean().item(), "agreement": (pred == base_pred).float().mean().item(),
                   "roles": info}
            rows.append(row)
            print(f"{frac:.0%} {method:16s} params {stored:,} ({row['params_frac']:.3f}) top1 {row['top1']:.4f} "
                  + " ".join(f"{r}:{v['output_err']:.3f}" for r, v in info.items()) + f" ({time.time()-t0:.0f}s)", flush=True)

    out = pathlib.Path(a.results); out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"config": vars(a), "baseline_top1": base_acc, "dense": dense,
                                                  "affinity": affinity, "rows": rows}, indent=2))
    roles = list(groups)
    lines = [f"Model `{a.model}` — baseline top-1 **{base_acc:.4f}**; all methods at or under budget (exact params shown).", "",
             "| budget | method | params (frac of dense) | top-1 | agree | " + " | ".join(f"{r} out-err" for r in roles) + " |",
             "|---|---|---|---|---|" + "---|" * len(roles)]
    for r in rows:
        lines.append(f"| {r['budget']:.0%} | {r['method']} | {r['params']:,} ({r['params_frac']:.3f}) | {r['top1']:.4f} | "
                     f"{r['agreement']:.4f} | " + " | ".join(f"{r['roles'][g]['output_err']:.3f}" for g in roles) + " |")
    lines += ["", "Similarity-based groups chosen (layer indices = block numbers):", ""]
    for r in rows:
        if r["method"].endswith("-sim"):
            lines.append(f"- {r['budget']:.0%} {r['method']}: " + "; ".join(f"{g}={r['roles'][g]['groups']}" for g in roles))
    (out / "results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
