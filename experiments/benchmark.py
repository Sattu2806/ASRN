"""Step-1 benchmark: original model vs every compression variant, *before* any retraining.

Evaluates on ImageNetV2 (10k images, all 1000 classes; the main score), held-out distillation
images (agreement/KL with the original) and Imagenette val (continuity with Experiments 1-3).
Calibration activations come from the distillation set, never from an evaluation set.
These numbers are the "before" column that retrained variants (Step 2) must improve on.
"""
from __future__ import annotations
import argparse, json, math, pathlib, time
import torch
import timm

from experiments import datasets as D
from experiments.compare import variant
from experiments.exp1_vit import input_grams, linear_groups
from training.evaluate import Evaluator

VARIANTS = {
    "int8": "uniform 8-bit rounding",
    "int4": "uniform 4-bit rounding",
    "int3": "uniform 3-bit rounding",
    "vq-3bit": "learned vector codebook, ~3 bits/weight",
    "lowrank-75": "per-layer activation-aware low-rank, 75% params, fp16",
    "asrn-2basis-75": "ASRN 2 shared bases (blocks 0-5, 6-11), 75% params, fp16",
}


def apply_variant(model, name, groups, orig, g_cal):
    """Write a compressed variant into model's block linears; returns storage bits of those linears."""
    mods, bits = {}, 0
    for role, layers in groups.items():
        names = [k for k, _ in layers]
        w_hat, b = variant(name, [orig[k] for k in names], [g_cal[k] for k in names])
        bits += b
        for (k, m), h in zip(layers, w_hat):
            m.weight.data.copy_(h)
    return bits


def calibration_grams(model, groups, transform, root, n, bs):
    ds = D.distill(root, transform, limit=n)
    x = torch.stack([ds[i][0] for i in range(len(ds))])
    mods = {k: m for g in groups.values() for k, m in g}
    return input_grams(model, mods, x, bs)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="vit_tiny_patch16_224.augreg_in21k_ft_in1k")
    p.add_argument("--root", default="data")
    p.add_argument("--calib", type=int, default=256)
    p.add_argument("--limit", type=int, default=None, help="max images per eval set (default: all)")
    p.add_argument("--variants", nargs="+", default=list(VARIANTS))
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--results", default="results/benchmark")
    a = p.parse_args()
    torch.manual_seed(0); torch.set_grad_enabled(False)

    model = timm.create_model(a.model, pretrained=True).eval()
    tf = timm.data.create_transform(**timm.data.resolve_data_config({}, model=model))
    t0 = time.time()
    ev = Evaluator(model, tf, a.root, limit=a.limit, bs=a.bs, workers=a.workers)
    print(f"teacher logits ready ({time.time()-t0:.0f}s)", flush=True)
    groups = linear_groups(model)
    orig = {k: m.weight.detach().clone() for g in groups.values() for k, m in g}
    block_w = sum(w.numel() for w in orig.values())
    other = sum(p.numel() for p in model.parameters()) - block_w
    g_cal = calibration_grams(model, groups, tf, a.root, a.calib, a.bs)

    rows = []
    t0 = time.time()
    rows.append({"variant": "original-fp32", "description": "unmodified pretrained model",
                 "size_mb": (block_w + other) * 4 / 1e6, "metrics": ev(model), "eval_s": time.time() - t0})
    for v in a.variants:
        t0 = time.time()
        bits = apply_variant(model, v, groups, orig, g_cal)
        rows.append({"variant": v, "description": VARIANTS[v], "size_mb": (bits + other * 16) / 8 / 1e6,
                     "metrics": ev(model), "eval_s": time.time() - t0})
        for g in groups.values():
            for k, m in g:
                m.weight.data.copy_(orig[k])
        r = rows[-1]["metrics"]["imagenetv2"]
        print(f"{v:15s} {rows[-1]['size_mb']:.2f} MB  V2 top1 {r['top1']:.4f} agree {r['agreement']:.4f} "
              f"kl {r['kl']:.3f} ({rows[-1]['eval_s']:.0f}s)", flush=True)

    out = pathlib.Path(a.results); out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"config": vars(a), "rows": rows}, indent=2))
    n = rows[0]["metrics"]["imagenetv2"]["n"]
    lines = [f"Before retraining — `{a.model}`. Main score: ImageNetV2 ({n} images, 1000 classes); "
             "± is the 95% interval. Agreement/KL compare with the original model's predictions.", "",
             "| variant | what changed | size (MB) | V2 top-1 | V2 top-5 | V2 agree | V2 KL | held-out agree | Imagenette top-1 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        v2, dv, ie = (r["metrics"][s] for s in ("imagenetv2", "distill_val", "imagenette_val"))
        ci = 1.96 * math.sqrt(v2["top1"] * (1 - v2["top1"]) / v2["n"])
        lines.append(f"| {r['variant']} | {r['description']} | {r['size_mb']:.2f} | {v2['top1']:.3f} ± {ci:.3f} | "
                     f"{v2['top5']:.3f} | {v2['agreement']:.1%} | {v2['kl']:.3f} | {dv['agreement']:.1%} | {ie['top1']:.3f} |")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
