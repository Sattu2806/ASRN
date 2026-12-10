"""Step 2 of the council plan (no training): cross-layer rate allocation, coded embedding/head,
sequential calibration — all on top of the WaterSIC-style entropy-coded quantizer.

1. Sensitivity: quantize ONE layer at a time (WaterSIC at 2.5 and 3.5 bpw) and measure the KL of the
   model's output vs the original on calibration images. Fit KL_l(r) = a_l·2^(-2r) per layer.
2. Allocation: minimise Σ_l KL_l(r_l) subject to Σ_l n_l r_l = R·N (KL assumed additive across
   layers) by Lagrange: r_l = ln(c a_l / (λ n_l)) / c, λ bisected; r_l clipped to [2.25, 6]
   (c = 2 ln 2, the 6 dB/bit high-rate slope; 2.25 bpw floor avoids the low-rate cliff).
3. patch-embed and head are quantized and coded like every other layer (they join the allocation).
   pos_embed int8 per position; norms, biases, cls token fp16. EVERY parameter is counted.
4. Sequential calibration (`-seq`): grams of block i are collected with blocks < i already quantized.
Arms are compared with GPTQ int4 (group 64), with embedding/head both int8 and int4-GPTQ.
Calibration = distillation images; sensitivity uses distill images disjoint from the gram images.
Dev = distill_val; report = ImageNetV2 (first 2000).
"""
from __future__ import annotations
import argparse, json, math, pathlib, time
import timm
import torch
import torch.nn.functional as F

from experiments import datasets as D
from experiments.exp1_vit import linear_groups
from experiments.strong_baseline import quantize_arm, quantize_uniform
from training.evaluate import Evaluator


def weight_of(mod):
    return mod.weight.detach().reshape(mod.weight.shape[0], -1).cpu().clone()


def set_weight(mod, w):
    mod.weight.data.copy_(w.float().reshape(mod.weight.shape))


@torch.no_grad()
def grams(model, mods, x, bs=64):
    """Input grams for linears and the patch-embed conv (unfolded patches)."""
    acc, cnt, hooks = {}, {}, []
    for name, m in mods.items():
        def hook(mod, inp, _out, name=name):
            a = inp[0]
            if isinstance(mod, torch.nn.Conv2d):
                a = F.unfold(a, mod.kernel_size, stride=mod.stride).transpose(1, 2)
            a = a.reshape(-1, a.shape[-1]).cpu().double()  # float64 on CPU (consumer GPUs: fp64 at 1/64 rate)
            acc[name] = acc.get(name, 0) + a.T @ a
            cnt[name] = cnt.get(name, 0) + a.shape[0]
        hooks.append(m.register_forward_hook(hook))
    dev = next(model.parameters()).device
    for i in range(0, len(x), bs):
        model(x[i:i + bs].to(dev))
    for h in hooks:
        h.remove()
    return {n: (acc[n] / cnt[n]).cpu() for n in mods}


@torch.no_grad()
def kl_to(model, x, zt, bs=64):
    dev = next(model.parameters()).device
    z = torch.cat([model(x[i:i + bs].to(dev)) for i in range(0, len(x), bs)])
    return F.kl_div(F.log_softmax(z, 1), F.log_softmax(zt, 1), log_target=True, reduction="batchmean").item()


def allocate(fits, sizes, rate, lo=2.25, hi=6.0):
    n_tot = sum(sizes.values())
    def rates(lam):
        return {k: min(hi, max(lo, math.log(max(c * a / (lam * sizes[k]), 1e-300)) / c)) for k, (a, c) in fits.items()}
    a, b = -60.0, 20.0
    for _ in range(100):
        m = (a + b) / 2
        r = rates(math.exp(m))
        if sum(r[k] * sizes[k] for k in r) / n_tot > rate:
            a = m
        else:
            b = m
    return rates(math.exp(b))


@torch.no_grad()
def rest_bits(model, coded):
    """Quantize/count every parameter not in `coded` (whose bits are counted by the quantizer)."""
    bits = 0
    for name, p in model.named_parameters():
        if name.removesuffix(".weight") in coded and name.endswith(".weight"):
            continue
        if name == "pos_embed":
            w = p.reshape(-1, p.shape[-1]).double()
            s = (w.abs().amax(1, keepdim=True) / 127).clamp_min(1e-12).half().double()
            p.copy_(((w / s).round().clamp(-127, 127) * s).reshape(p.shape))
            bits += 8 * p.numel() + 16 * w.shape[0]
        else:
            p.copy_(p.half().float())
            bits += 16 * p.numel()
    return bits


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="vit_tiny_patch16_224.augreg_in21k_ft_in1k")
    ap.add_argument("--root", default="data")
    ap.add_argument("--calib", type=int, default=256)
    ap.add_argument("--sens", type=int, default=128, help="images for per-layer KL sensitivity")
    ap.add_argument("--eval-limit", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--workers", type=int, default=1, help="DataLoader workers for evaluation")
    ap.add_argument("--device", default="cpu", help="device for forward passes (eval, grams, sensitivity); quantizer math stays float64 on CPU")
    ap.add_argument("--rates", nargs="+", type=float, default=[2.5, 3.0, 3.5])
    ap.add_argument("--results", default="results/allocate")
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.set_grad_enabled(False); torch.manual_seed(0)
    out = pathlib.Path(a.results); out.mkdir(parents=True, exist_ok=True)

    torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False  # full fp32 on GPU
    model = timm.create_model(a.model, pretrained=True).eval().to(a.device)
    tf = timm.data.create_transform(**timm.data.resolve_data_config({}, model=model))
    ev = Evaluator(model, tf, a.root, sets=("imagenetv2", "distill_val"), limit=a.eval_limit, workers=a.workers)
    ds = D.distill(a.root, tf, limit=a.calib + a.sens)
    x_all = torch.stack([ds[i][0] for i in range(len(ds))])
    x_cal, x_sens = x_all[:a.calib], x_all[a.calib:]
    block_lin = {k: m for g in linear_groups(model).values() for k, m in g}
    mods = {"patch_embed.proj": model.patch_embed.proj, **block_lin, "head": model.head}
    orig_state = {k: v.clone() for k, v in model.state_dict().items()}
    orig = {k: weight_of(m) for k, m in mods.items()}
    sizes = {k: w.numel() for k, w in orig.items()}
    n_block = sum(sizes[k] for k in block_lin)
    t0 = time.time()
    g0 = grams(model, mods, x_cal)
    zt = torch.cat([model(x_sens[i:i + 64].to(a.device)) for i in range(0, len(x_sens), 64)])
    print(f"grams + sensitivity teacher: {time.time()-t0:.0f}s", flush=True)

    # 1. per-layer sensitivity curves
    sens_f = out / "sensitivity.json"
    if sens_f.exists():
        sens = json.loads(sens_f.read_text())
    else:
        sens = {}
        for k, m in mods.items():
            sens[k] = {}
            for r in (2.5, 3.5):
                q, _ = quantize_uniform(orig[k], g0[k], "wsic", r)
                set_weight(m, q); sens[k][str(r)] = kl_to(model, x_sens, zt)
            set_weight(m, orig[k])
            print(f"sens {k:20s} KL@2.5 {sens[k]['2.5']:.5f}  KL@3.5 {sens[k]['3.5']:.5f}", flush=True)
        sens_f.write_text(json.dumps(sens, indent=2))
    fits = {}
    for k, s in sens.items():
        # slope fixed at the high-rate theory value (6 dB/bit: KL ∝ 2^-2r); per-layer slopes fitted from
        # two noisy points starved some layers into the low-rate cliff. Level a_l = geometric mean of both points.
        c = 2 * math.log(2)
        k25, k35 = max(s["2.5"], 1e-8), max(s["3.5"], 1e-8)
        fits[k] = (math.sqrt(k25 * math.exp(c * 2.5) * k35 * math.exp(c * 3.5)), c)

    rows = []
    def record(arm, bits, rbits, t, extra=None):
        m = ev(model)
        r = {"arm": arm, "coded_bpw": bits / sum(sizes.values()), "size_mb": (bits + rbits) / 8 / 1e6,
             "metrics": m, "secs": time.time() - t, **(extra or {})}
        rows.append(r)
        print(f"{arm:22s} {r['size_mb']:.3f} MB  V2 top1 {m['imagenetv2']['top1']:.4f}  dev agree "
              f"{m['distill_val']['agreement']:.4f}  dev KL {m['distill_val']['kl']:.4f}  ({r['secs']:.0f}s)", flush=True)
        (out / "results.json").write_text(json.dumps({"config": vars(a), "fits": fits, "rows": rows}, indent=2))

    def reset():
        model.load_state_dict(orig_state)

    # baselines: GPTQ int4 g64 on block linears; embed/head int8 (as before) or GPTQ int4 too
    for name, coded in (("gptq4 (emb/head int8)", block_lin), ("gptq4 (all int4)", mods)):
        t = time.time(); reset(); bits = 0
        for k, m in mods.items():
            if k in coded:
                q, b = quantize_arm("gptq-g64-4", orig[k], g0[k])
            else:  # int8 per row
                w = orig[k].double(); s = (w.abs().amax(1, keepdim=True) / 127).clamp_min(1e-12).half().double()
                q, b = (w / s).round().clamp(-127, 127) * s, 8 * w.numel() + 16 * w.shape[0]
            set_weight(m, q); bits += b
        record(name, bits, rest_bits(model, set(mods)), t)

    for R in a.rates:
        alloc = allocate(fits, sizes, R)
        for arm, rates, seq in ((f"wsic-uniform-{R}", {k: R for k in mods}, False),
                                (f"wsic-alloc-{R}", alloc, False),
                                (f"wsic-alloc-seq-{R}", alloc, True)):
            t = time.time(); reset(); bits = 0
            g = g0
            for k, m in mods.items():
                if seq and k.endswith("attn.qkv"):  # new block: re-collect grams with earlier blocks quantized
                    blk = k.rsplit(".", 2)[0]
                    g = {**g, **grams(model, {kk: mm for kk, mm in mods.items() if kk.startswith(blk + ".")}, x_cal)}
                if seq and k == "head":
                    g = {**g, **grams(model, {"head": m}, x_cal)}
                q, b = quantize_uniform(orig[k], g[k], "wsic", rates[k])
                set_weight(m, q); bits += b
            record(arm, bits, rest_bits(model, set(mods)), t, {"rates": rates} if "alloc" in arm else None)

    lines = [f"`{a.model}`, no training. EVERY parameter counted. Coded = all 48 block linears + patch-embed + head "
             f"({sum(sizes.values()):,} weights); pos_embed int8; norms/biases/cls fp16. V2 = ImageNetV2 first "
             f"{a.eval_limit}; dev = held-out distill_val.", "",
             "| arm | coded bpw | size (MB) | V2 top-1 | dev agree | dev KL |", "|---|---|---|---|---|---|"]
    for r in rows:
        v2, dv = r["metrics"]["imagenetv2"], r["metrics"]["distill_val"]
        ci = 1.96 * math.sqrt(v2["top1"] * (1 - v2["top1"]) / v2["n"])
        lines.append(f"| {r['arm']} | {r['coded_bpw']:.3f} | {r['size_mb']:.3f} | {v2['top1']:.4f} ± {ci:.3f} | "
                     f"{dv['agreement']:.1%} | {dv['kl']:.4f} |")
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
