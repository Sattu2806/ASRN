"""Strong baseline vs sensitivity-allocated (WaterSIC-style) quantization on ViT-Tiny — no training.

Every arm compresses all 48 block linears; the rest of the model is identical in every arm
(patch-embed + head weights int8 per-row, everything else fp16), so sizes are directly comparable.
Sizes are REAL bytes: entropy-coded arms are range-coded with `constriction` (tables and per-column
steps counted) and decoded back to check the round-trip.

Arms (bpw = bits per block-linear weight, side information included):
  rtn-gG-B     round-to-nearest, B bits, fp16 scale per G weights, MSE clip search   (B + 16/G bpw)
  gptq-gG-B    GPTQ error feedback, same grid                                         (B + 16/G bpw)
  ecrtn-R      RTN on a uniform grid, one step per matrix, entropy coded, rate R
  ecgptq-R     GPTQ on a uniform grid, one step per matrix, entropy coded, rate R
  wsic-R       GPTQ with per-column steps ∝ U_jj (WaterSIC-style allocation), entropy coded, rate R
For entropy-coded arms the step scale of each matrix is bisected so its coded rate hits R.
Calibration: distillation images only. Dev = held-out distill_val; ImageNetV2 is the report set.
"""
from __future__ import annotations
import argparse, json, math, pathlib, time
import numpy as np
import timm
import torch

from compression import rans
from compression.gptq import gptq, rtn_fixed, watersic_steps
from experiments.benchmark import calibration_grams
from experiments.exp1_vit import linear_groups
from training.evaluate import Evaluator


def entropy_bits(sym: torch.Tensor) -> float:
    _, c = torch.unique(sym, return_counts=True)
    p = c.double() / c.sum()
    return -(c.double() * p.log2()).sum().item()


def quantize_uniform(w, h, method, rate, iters=14):
    """Bisect the step scale so the coded rate (bits/weight incl. per-column steps) ≈ rate."""
    cols = w.shape[1]
    side = 16 * cols  # fp16 step per column (stored even for constant-step arms: conservative)
    def run(c):
        if method == "ecrtn":
            st = torch.full((cols,), c, dtype=torch.float64).half().double()
            sym = (w.double() / st).round().long()
            return sym.double() * st, sym, st
        st = watersic_steps(h, c) if method == "wsic" else torch.full((cols,), c, dtype=torch.float64).half().double()
        q, sym = gptq(w, h, "uniform", steps=st)
        return q, sym, st
    lo, hi = math.log(1e-5), math.log(10.0)
    best = None
    for _ in range(iters):
        mid = (lo + hi) / 2
        q, sym, st = run(math.exp(mid))
        r = (entropy_bits(sym) + side) / w.numel()
        if r > rate:
            lo = mid
        else:
            hi = mid
            best = (q, sym, st)
    if best is None:
        best = run(math.exp(hi))
    q, sym, st = best
    blob, meta = rans.encode(sym.numpy())
    assert (rans.decode(blob, meta).reshape(sym.shape) == sym.numpy()).all(), "decode mismatch"
    return q, len(blob) * 8 + side


def quantize_arm(arm, w, h):
    kind, *rest = arm.split("-")
    if kind in ("rtn", "gptq"):
        g, b = int(rest[0][1:]), int(rest[1])
        q = rtn_fixed(w, b, g) if kind == "rtn" else gptq(w, h, "fixed", bits=b, group=g)[0]
        return q, w.numel() * b + 16 * w.numel() // g
    return quantize_uniform(w, h, kind, float(rest[0]))


@torch.no_grad()
def compress_rest(model, block_names):
    """int8 per-row for patch-embed/head weights, fp16 for everything else. Returns bits."""
    bits = 0
    for name, p in model.named_parameters():
        if any(name.startswith(b + ".") for b in block_names):
            continue
        if name in ("patch_embed.proj.weight", "head.weight"):
            w = p.reshape(p.shape[0], -1).double()
            s = (w.abs().amax(1, keepdim=True) / 127).clamp_min(1e-12).half().double()
            p.copy_(((w / s).round().clamp(-127, 127) * s).reshape(p.shape))
            bits += 8 * p.numel() + 16 * p.shape[0]
        else:
            p.copy_(p.half().float())
            bits += 16 * p.numel()
    return bits


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="vit_tiny_patch16_224.augreg_in21k_ft_in1k")
    ap.add_argument("--root", default="data")
    ap.add_argument("--calib", type=int, default=256)
    ap.add_argument("--eval-limit", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--workers", type=int, default=1, help="DataLoader workers for evaluation")
    ap.add_argument("--device", default="cpu", help="device for forward passes (eval, grams); quantizer math stays float64 on CPU")
    ap.add_argument("--arms", nargs="+", default=[
        "rtn-g64-4", "gptq-g64-4", "rtn-g64-3", "gptq-g64-3", "rtn-g64-2", "gptq-g64-2",
        "ecrtn-3.25", "ecgptq-3.25", "wsic-3.25", "ecgptq-2.25", "wsic-2.25",
        "ecgptq-2.75", "wsic-2.75", "wsic-2.5", "wsic-2.0", "wsic-4.25"])
    ap.add_argument("--results", default="results/strong_baseline")
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.set_grad_enabled(False); torch.manual_seed(0)

    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False  # full fp32 on GPU
    model = timm.create_model(a.model, pretrained=True).eval().to(a.device)
    tf = timm.data.create_transform(**timm.data.resolve_data_config({}, model=model))
    ev = Evaluator(model, tf, a.root, sets=("imagenetv2", "distill_val"), limit=a.eval_limit, workers=a.workers)
    groups = linear_groups(model)
    layers = {k: m for g in groups.values() for k, m in g}
    t0 = time.time()
    grams = calibration_grams(model, groups, tf, a.root, a.calib, 64)
    print(f"calibration grams ({a.calib} images): {time.time()-t0:.0f}s", flush=True)
    orig = {k: m.weight.detach().cpu().clone() for k, m in layers.items()}
    n_block = sum(w.numel() for w in orig.values())
    rest_bits = compress_rest(model, ["blocks"])
    print(f"block weights {n_block:,}; rest of model {rest_bits/8/1e6:.3f} MB (int8 embed/head, fp16 other)", flush=True)

    out = pathlib.Path(a.results); out.mkdir(parents=True, exist_ok=True)
    rows = []
    def record(arm, bits, t):
        m = ev(model)
        r = {"arm": arm, "bpw": bits / n_block, "size_mb": (bits + rest_bits) / 8 / 1e6, "metrics": m, "secs": time.time() - t}
        rows.append(r)
        print(f"{arm:13s} {r['bpw']:.3f} bpw  {r['size_mb']:.3f} MB  V2 top1 {m['imagenetv2']['top1']:.4f}  "
              f"dev agree {m['distill_val']['agreement']:.4f} dev KL {m['distill_val']['kl']:.4f}  ({r['secs']:.0f}s)", flush=True)
        (out / "results.json").write_text(json.dumps({"config": vars(a), "n_block": n_block, "rows": rows}, indent=2))

    t = time.time()
    for k, m in layers.items():
        m.weight.copy_(orig[k].half().float())
    record("fp16", 16 * n_block, t)
    for arm in a.arms:
        t, bits = time.time(), 0
        for k, m in layers.items():
            q, b = quantize_arm(arm, orig[k], grams[k])
            m.weight.copy_(q.float()); bits += b
        record(arm, bits, t)

    lines = [f"`{a.model}`, no training. Block linears: {n_block:,} weights; rest of model "
             f"{rest_bits/8/1e6:.3f} MB in every arm. V2 = ImageNetV2 first {a.eval_limit} images "
             "(± 95% interval); dev = held-out distill_val (agreement / KL vs the original model).", "",
             "| arm | bpw | size (MB) | V2 top-1 | dev agree | dev KL |", "|---|---|---|---|---|---|"]
    for r in rows:
        v2, dv = r["metrics"]["imagenetv2"], r["metrics"]["distill_val"]
        ci = 1.96 * math.sqrt(v2["top1"] * (1 - v2["top1"]) / v2["n"])
        lines.append(f"| {r['arm']} | {r['bpw']:.3f} | {r['size_mb']:.3f} | {v2['top1']:.4f} ± {ci:.3f} | "
                     f"{dv['agreement']:.1%} | {dv['kl']:.4f} |")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
