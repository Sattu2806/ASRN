"""Experiment 2 — learned codebooks vs uniform rounding, on pretrained ViT-Tiny (no training).

All 48 grouped block linears are quantized and written back, then 1000-way top-1 is measured.
Size counts every stored bit: indices, fp16 scales and fp16 codebooks. Configs:
  rtn-b          uniform b-bit rounding, fp16 scale per 64 weights (standard baseline)
  km-b           scalar codebook of 2^b learned values, one per matrix, activation-weighted
  km-b-shared    same, but one codebook shared by all 12 layers of a role (qkv/proj/fc1/fc2)
  vq-dD-b        vector codebook: blocks of D weights share a b-bit index (b/D bits per weight), shared per role
  asrn-f-b       Step-1 input-side shared basis (W_i ≈ C_i B) at f of dense params, then B and
                 every C_i quantized with b-bit shared codebooks (C_i refitted after B is quantized)
"""
from __future__ import annotations
import argparse, json, pathlib, time
import torch
import timm

from compression.codebook import quantize_group
from compression.quantization import rtn
from compression.svd_initializer import shared_input_basis
from experiments.exp1_vit import input_grams, linear_groups, predict, rel_out_err
from experiments.vit_data import load_split

DEFAULT_CONFIGS = ["rtn-8", "rtn-4", "rtn-3", "rtn-2",
                   "km-4", "km-3", "km-2", "km-4-shared", "km-3-shared", "km-2-shared",
                   "vq-d2-6", "vq-d2-5", "vq-d4-8",
                   "asrn-0.75-4", "asrn-0.75-3", "asrn-1.0-3", "asrn-1.0-2"]


def ls_coeffs(w, b, g, eps=1e-6):
    """C minimising ||X (W - C B)^T||_F for fixed B, in the metric of input Gram g."""
    g = g + eps * g.diagonal().mean() * torch.eye(g.shape[0], dtype=g.dtype)
    return torch.linalg.solve(b @ g @ b.T, b @ g @ w.T).T


def compress_group(cfg: str, ws, grams):
    """Returns (reconstructed weights, storage bits) for one role group."""
    kind, *rest = cfg.split("-")
    if kind == "rtn":
        outs = [rtn(w, int(rest[0])) for w in ws]
        return [o[0] for o in outs], sum(o[1] for o in outs)
    colw = [g.diagonal() for g in grams]
    if kind == "km":
        return quantize_group(ws, colw, int(rest[0]), 1, shared=len(rest) > 1)
    if kind == "vq":
        return quantize_group(ws, colw, int(rest[1]), int(rest[0][1:]), shared=True)
    if kind == "asrn":
        frac, bits = float(rest[0]), int(rest[1])
        layers, (out_f, in_f) = len(ws), ws[0].shape
        k = max(1, min(int(frac * layers * out_f * in_f) // (in_f + layers * out_f), in_f))
        wd, gd = [w.double() for w in ws], [g.double() for g in grams]
        b, _ = shared_input_basis(wd, k, gd)
        gmean = torch.stack(gd).mean(0)
        (bq,), b_bits = quantize_group([b], [gmean.diagonal()], bits, 1)
        bq = bq.double()
        cs = [ls_coeffs(w, bq, g) for w, g in zip(wd, gd)]       # refit C_i to the quantized basis
        cq, c_bits = quantize_group(cs, [(bq @ g @ bq.T).diagonal() for g in gd], bits, 1, shared=True)
        return [(c.double() @ bq).float() for c in cq], b_bits + c_bits
    raise ValueError(cfg)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="vit_tiny_patch16_224.augreg_in21k_ft_in1k")
    p.add_argument("--data", required=True)
    p.add_argument("--calib", type=int, default=256)
    p.add_argument("--eval", type=int, default=1000)
    p.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--results", default="results/exp2_codebooks")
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
    print(f"baseline top-1 {base_acc:.4f}; {dense:,} weights = {dense*4/1e6:.2f} MB fp32, {dense*2/1e6:.2f} MB fp16", flush=True)

    rows = []
    for cfg in a.configs:
        t0, bits, errs = time.time(), 0, {}
        for role, layers in groups.items():
            names = [n for n, _ in layers]
            w_hat, b = compress_group(cfg, [orig[n] for n in names], [g_cal[n] for n in names])
            bits += b
            errs[role] = sum(rel_out_err(orig[n], h, g_val[n]) for n, h in zip(names, w_hat)) / len(names)
            for n, h in zip(names, w_hat):
                mods[n].weight.copy_(h)
        pred = predict(model, xe, a.bs)
        for n, m in mods.items():
            m.weight.copy_(orig[n])
        row = {"config": cfg, "bits_per_weight": bits / dense, "size_mb": bits / 8 / 1e6,
               "top1": (pred == ye).float().mean().item(), "agreement": (pred == base_pred).float().mean().item(),
               "output_err": errs}
        rows.append(row)
        print(f"{cfg:14s} {row['bits_per_weight']:.2f} b/w {row['size_mb']:.3f} MB top1 {row['top1']:.4f} "
              f"agree {row['agreement']:.4f} " + " ".join(f"{r}:{e:.3f}" for r, e in errs.items())
              + f" ({time.time()-t0:.0f}s)", flush=True)

    out = pathlib.Path(a.results); out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"config": vars(a), "baseline_top1": base_acc,
                                                  "dense_weights": dense, "rows": rows}, indent=2))
    roles = list(groups)
    lines = [f"Model `{a.model}` — baseline top-1 **{base_acc:.4f}** ({a.eval} Imagenette val, 1000-way). "
             f"Block linears: {dense:,} weights = {dense*2/1e6:.2f} MB at fp16.", "",
             "| config | bits/weight | size (MB) | top-1 | agree | " + " | ".join(f"{r} out-err" for r in roles) + " |",
             "|---|---|---|---|---|" + "---|" * len(roles)]
    for r in sorted(rows, key=lambda r: -r["bits_per_weight"]):
        lines.append(f"| {r['config']} | {r['bits_per_weight']:.2f} | {r['size_mb']:.3f} | {r['top1']:.4f} | "
                     f"{r['agreement']:.4f} | " + " | ".join(f"{r['output_err'][g]:.3f}" for g in roles) + " |")
    (out / "results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
