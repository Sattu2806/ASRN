"""Head-to-head: the original pretrained model vs the best compressed variant from each experiment.

Every variant is evaluated on the same images (default: all 3925 Imagenette val images), reporting
top-1 with a 95% confidence interval, agreement with the original model's predictions, and the
total model size. Size = compressed block linears + everything else (embeddings, norms, biases,
head) kept at fp16, so sizes are whole-model and directly comparable.
"""
from __future__ import annotations
import argparse, json, math, pathlib, time
import torch
import timm

from compression.adaptive import fit_grouped
from compression.codebook import quantize_group
from compression.quantization import rtn
from compression.svd_initializer import gram_whitener, low_rank_aw
from compression.budget import rank_for_budget
from experiments.exp1_vit import input_grams, linear_groups, predict
from experiments.vit_data import load_split


def variant(name, ws, grams):
    """Returns (weights, storage bits) for one role group."""
    layers, (out_f, in_f) = len(ws), ws[0].shape
    if name == "fp16":
        return [w.half().float() for w in ws], sum(w.numel() for w in ws) * 16
    if name.startswith("int"):
        outs = [rtn(w, int(name[3:])) for w in ws]
        return [o[0] for o in outs], sum(o[1] for o in outs)
    if name == "vq-3bit":
        return quantize_group(ws, [g.diagonal() for g in grams], bits=6, dim=2, shared=True)
    if name == "lowrank-75":
        r = rank_for_budget(out_f, in_f, layers, int(0.75 * layers * out_f * in_f))
        w_hat = [a @ d for a, d in (low_rank_aw(w.double(), r, gram_whitener(g.double())) for w, g in zip(ws, grams))]
        return [w.float() for w in w_hat], r * layers * (out_f + in_f) * 16
    if name == "asrn-2basis-75":
        w_hat, params, _ = fit_grouped([w.double() for w in ws], [g.double() for g in grams],
                                       int(0.75 * layers * out_f * in_f), 2, similarity=False)
        return [w.float() for w in w_hat], params * 16
    raise ValueError(name)


VARIANTS = {
    "fp16": "Original weights stored at 16-bit (lossless reference size)",
    "int8": "Exp 2: uniform 8-bit rounding",
    "int4": "Exp 2: uniform 4-bit rounding",
    "vq-3bit": "Exp 2: learned vector codebook, ~3 bits/weight",
    "lowrank-75": "Exp 1: per-layer activation-aware low-rank, 75% params, fp16",
    "asrn-2basis-75": "Exp 3: ASRN 2 shared bases (blocks 0-5, 6-11), 75% params, fp16",
}


def ci95(p, n):
    return 1.96 * math.sqrt(p * (1 - p) / n)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="vit_tiny_patch16_224.augreg_in21k_ft_in1k")
    p.add_argument("--data", required=True)
    p.add_argument("--calib", type=int, default=256)
    p.add_argument("--eval", type=int, default=100000, help="max val images (default: all)")
    p.add_argument("--variants", nargs="+", default=list(VARIANTS))
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--results", default="results/compare")
    a = p.parse_args()
    torch.manual_seed(0); torch.set_grad_enabled(False)

    model = timm.create_model(a.model, pretrained=True).eval()
    tf = timm.data.create_transform(**timm.data.resolve_data_config({}, model=model))
    xc, _ = load_split(a.data, "train", a.calib, tf)
    xe, ye = load_split(a.data, "val", a.eval, tf)
    n = len(ye)
    groups = linear_groups(model)
    mods = {k: m for g in groups.values() for k, m in g}
    g_cal = input_grams(model, mods, xc, a.bs)
    orig = {k: m.weight.detach().clone() for k, m in mods.items()}
    block_w = sum(w.numel() for w in orig.values())
    other = sum(p.numel() for p in model.parameters()) - block_w  # embeddings, norms, biases, head

    t0 = time.time()
    base = predict(model, xe, a.bs)
    acc = (base == ye).float().mean().item()
    rows = [{"variant": "original-fp32", "description": "Unmodified pretrained model (32-bit)",
             "size_mb": (block_w + other) * 4 / 1e6, "top1": acc, "ci95": ci95(acc, n), "agreement": 1.0,
             "eval_s": time.time() - t0}]
    print(f"original-fp32   {rows[0]['size_mb']:.2f} MB  top1 {acc:.4f} ± {ci95(acc, n):.4f}  (n={n})", flush=True)

    for v in a.variants:
        t0, bits = time.time(), 0
        for role, layers in groups.items():
            names = [k for k, _ in layers]
            w_hat, b = variant(v, [orig[k] for k in names], [g_cal[k] for k in names])
            bits += b
            for k, h in zip(names, w_hat):
                mods[k].weight.copy_(h)
        pred = predict(model, xe, a.bs)
        for k, m in mods.items():
            m.weight.copy_(orig[k])
        acc = (pred == ye).float().mean().item()
        row = {"variant": v, "description": VARIANTS[v], "size_mb": (bits + other * 16) / 8 / 1e6,
               "top1": acc, "ci95": ci95(acc, n), "agreement": (pred == base).float().mean().item(),
               "eval_s": time.time() - t0}
        rows.append(row)
        print(f"{v:15s} {row['size_mb']:.2f} MB  top1 {acc:.4f} ± {row['ci95']:.4f}  agree {row['agreement']:.4f}", flush=True)

    out = pathlib.Path(a.results); out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"config": vars(a), "n_eval": n, "rows": rows}, indent=2))
    o = rows[0]
    lines = [f"Original vs compressed — `{a.model}`, {n} Imagenette val images (1000-way top-1, 95% CI).", "",
             "| variant | what changed | size (MB) | smaller than original | top-1 | accuracy kept | agrees with original |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['variant']} | {r['description']} | {r['size_mb']:.2f} | {o['size_mb']/r['size_mb']:.1f}x | "
                     f"{r['top1']:.3f} ± {r['ci95']:.3f} | {r['top1']/o['top1']:.0%} | {r['agreement']:.1%} |")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
