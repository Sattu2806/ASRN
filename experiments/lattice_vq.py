"""ASRN-Lattice: lattice vector quantization (Z / D4 / E8) with entropy coding and neighbour contexts.

Pretrained ViT-Tiny, no training. Every block linear is split into blocks of d consecutive weights
per row; each block is snapped to the nearest lattice point (with an fp16 scale per 64 weights).
Storage = entropy-coded lattice coordinates (static arithmetic coding incl. frequency tables) + scales.
For each lattice the step size is bisected to hit target rates (bits/weight, order-0 coding), then:
  * neighbour coding: the same coordinates coded with left / up neighbour contexts (fewer bits?)
  * layer-output error (held-out activations) and ImageNetV2 top-1 (subset)
Baselines at the same rate: Z (= uniform scalar quantization + the same entropy coder) and the
Experiment-2 pairwise vector codebook (6-bit index per pair, fixed-rate and entropy-coded).
`-aw` variants weight columns by input energy (activation-aware).
"""
from __future__ import annotations
import argparse, json, pathlib
import torch
import timm

from compression.codebook import quantize_group
from experiments import datasets as D
from experiments.benchmark import calibration_grams
from experiments.exp1_vit import input_grams, linear_groups, rel_out_err
from lattice.entropy import coding_costs, static_bits
from lattice.lattices import LATTICES, quantize
from training.evaluate import Evaluator


def lattice_all(orig, names, lat, step, grams, aw):
    """Quantize every matrix; return (weights, bits dict {order0,left_ctx,up_ctx}) incl. scale bits."""
    d = LATTICES[lat][0]
    w_hat, tot = {}, {"order0": 0.0, "left_ctx": 0.0, "up_ctx": 0.0}
    for n in names:
        colw = grams[n].diagonal().double() if aw else None
        deq, coords, nscales = quantize(orig[n].double(), lat, step, colw=colw)
        w_hat[n] = deq.float()
        for k, v in coding_costs(coords, d, lat).items():
            tot[k] += v + nscales * 16
    return w_hat, tot


def bisect_step(orig, names, lat, target_bpw, grams, aw, n_w, iters=14):
    lo, hi = 1e-3, 20.0
    for _ in range(iters):
        mid = (lo * hi) ** 0.5
        _, bits = lattice_all(orig, names, lat, mid, grams, aw)
        if bits["order0"] / n_w > target_bpw:
            lo = mid  # too many bits: coarser step
        else:
            hi = mid
    return hi


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="vit_tiny_patch16_224.augreg_in21k_ft_in1k")
    p.add_argument("--root", default="data")
    p.add_argument("--rates", type=float, nargs="+", default=[2.5, 3.0])
    p.add_argument("--lattices", nargs="+", default=["z1-aw", "d4-aw", "e8-aw", "e8"])
    p.add_argument("--eval-limit", type=int, default=2000)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--results", default="results/lattice_vq")
    a = p.parse_args()
    torch.set_num_threads(a.threads); torch.set_grad_enabled(False)
    model = timm.create_model(a.model, pretrained=True).eval()
    tf = timm.data.create_transform(**timm.data.resolve_data_config({}, model=model))
    groups = linear_groups(model)
    mods = {n: m for g in groups.values() for n, m in g}
    names = list(mods)
    g_cal = calibration_grams(model, groups, tf, a.root, 256, 64)
    dv = D.distill_val(a.root, tf, limit=256)
    g_val = input_grams(model, mods, torch.stack([dv[i][0] for i in range(len(dv))]), 64)
    orig = {n: m.weight.detach().clone() for n, m in mods.items()}
    n_w = sum(w.numel() for w in orig.values())
    ev = Evaluator(model, tf, a.root, sets=("imagenetv2",), limit=a.eval_limit, workers=1)

    def evaluate(w_hat):
        for n, m in mods.items():
            m.weight.copy_(w_hat[n])
        r = ev(model)["imagenetv2"]
        for n, m in mods.items():
            m.weight.copy_(orig[n])
        err = sum(rel_out_err(orig[n], w_hat[n], g_val[n]) for n in names) / len(names)
        return r, err

    rows = []
    base = ev(model)["imagenetv2"]
    print(f"original: V2 top1 {base['top1']:.4f} (n={base['n']}); {n_w:,} weights", flush=True)

    # baseline: Experiment-2 pairwise vector codebook (6-bit index per pair, shared per role)
    w_hat, bits_fixed, bits_ent = {}, 0, 0.0
    from compression.codebook import _blocks, kmeans
    for role, layers in groups.items():
        ns = [n for n, _ in layers]
        q, b = quantize_group([orig[n] for n in ns], [g_cal[n].diagonal() for n in ns], 6, 2, shared=True)
        for n, h in zip(ns, q):
            w_hat[n] = h
        bits_fixed += b
        # entropy of the codebook indices (re-derive assignments from reconstructed blocks)
        parts = [_blocks(orig[n].double(), g_cal[n].diagonal().double().unsqueeze(0), 2) for n in ns]
        v = torch.cat([pp[0] for pp in parts]); wt = torch.cat([pp[1] for pp in parts])
        c, asg = kmeans(v, wt, 64, 25)
        bits_ent += b - len(asg) * 6 + static_bits(asg)
    r, err = evaluate(w_hat)
    rows.append({"method": "vq-pairs-6bit (Exp 2)", "bpw_order0": bits_fixed / n_w, "bpw_entropy": bits_ent / n_w,
                 "bpw_left": None, "bpw_up": None, "output_err": err, "top1": r["top1"], "agreement": r["agreement"]})
    print(f"vq-pairs: fixed {bits_fixed/n_w:.3f} b/w, entropy-coded {bits_ent/n_w:.3f} b/w, out-err {err:.4f}, "
          f"top1 {r['top1']:.4f}", flush=True)

    for target in a.rates:
        for spec in a.lattices:
            lat, aw = spec.split("-")[0], spec.endswith("-aw")
            step = bisect_step(orig, names, lat, target, g_cal, aw, n_w)
            w_hat, bits = lattice_all(orig, names, lat, step, g_cal, aw)
            r, err = evaluate(w_hat)
            row = {"method": spec, "target": target, "step": step,
                   "bpw_order0": bits["order0"] / n_w, "bpw_left": bits["left_ctx"] / n_w,
                   "bpw_up": bits["up_ctx"] / n_w, "output_err": err, "top1": r["top1"], "agreement": r["agreement"]}
            rows.append(row)
            print(f"{spec:6s} target {target} b/w: step {step:.3f}  order0 {row['bpw_order0']:.3f}  "
                  f"left-ctx {row['bpw_left']:.3f}  up-ctx {row['bpw_up']:.3f}  out-err {err:.4f}  "
                  f"top1 {r['top1']:.4f} agree {r['agreement']:.4f}", flush=True)

    out = pathlib.Path(a.results); out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"config": vars(a), "original": base, "rows": rows}, indent=2))
    lines = [f"Lattice VQ on ViT-Tiny block linears, no training. ImageNetV2 subset n={base['n']} "
             f"(original top-1 {base['top1']:.3f}). Bits/weight include fp16 scales and coding tables.", "",
             "| method | bits/weight (order-0) | with left-neighbour ctx | with up-neighbour ctx | layer out-err | V2 top-1 | agree |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        f = lambda x: "—" if x is None else f"{x:.3f}"
        name = r["method"] + (f" (entropy-coded idx: {r['bpw_entropy']:.3f})" if "bpw_entropy" in r else "")
        lines.append(f"| {name} | {r['bpw_order0']:.3f} | {f(r['bpw_left'])} | {f(r['bpw_up'])} | "
                     f"{r['output_err']:.4f} | {r['top1']:.3f} | {r['agreement']:.1%} |")
    (out / "results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
