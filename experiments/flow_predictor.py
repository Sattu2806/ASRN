"""ASRN-Flow: can a fluid-style (advection-diffusion) law predict weights, so only exceptions are stored?

A weight matrix W (rows x cols) is treated as a 1-D field evolving in artificial time: row i is
predicted from row i-1 with an explicit advection-diffusion step (3-point stencil)
    u_i[j] = u_{i-1}[j] - v (u_{i-1}[j+1] - u_{i-1}[j-1]) / 2 + k (u_{i-1}[j+1] - 2 u_{i-1}[j] + u_{i-1}[j-1])
Predictors compared (coefficients fitted per matrix by least squares; costs ~nothing to store):
  zero        no prediction (residual = W): the baseline
  pde         the advection-diffusion stencil above (2 parameters v, k)
  stencil3    free 3-tap linear stencil on the previous row + bias (generalises pde)
  ...-sorted  the same after reordering rows so neighbours are similar (greedy chain on cosine
              similarity); the permutation is stored (rows * log2(rows) bits)
Part 1 reports the open-loop prediction gain (dB of variance removed; 6 dB ≈ 1 bit/weight saved).
Part 2 runs closed-loop DPCM (decoder-exact: prediction from reconstructed rows, residual
uniformly quantized + entropy coded) for the best predictor vs direct quantization with the same
entropy coder, and evaluates ImageNetV2 top-1 at matched rate.
"""
from __future__ import annotations
import argparse, json, math, pathlib
import torch
import timm

from experiments.exp1_vit import linear_groups
from lattice.entropy import static_bits
from training.evaluate import Evaluator


def shift(u, k):
    """u shifted along columns with edge replication: shift(u, 1)[j] = u[j-1]."""
    if k == 0:
        return u
    if k > 0:
        return torch.cat([u[..., :1].expand(*u.shape[:-1], k), u[..., :-k]], -1)
    return torch.cat([u[..., -k:], u[..., -1:].expand(*u.shape[:-1], -k)], -1)


def features(prev):
    """Per-element regressors from the previous row: [left, centre, right, 1]."""
    return torch.stack([shift(prev, 1), prev, shift(prev, -1), torch.ones_like(prev)], -1)


def fit(w, kind):
    """Least-squares predictor coefficients mapping row i-1 -> row i."""
    prev, cur = w[:-1], w[1:]
    if kind == "zero":
        return None
    if kind == "pde":  # u - v*(R-L)/2 + k*(R - 2C + L)  =>  target (cur - C) = v*(L-R)/2 + k*(L - 2C + R)
        L, C, R = shift(prev, 1), prev, shift(prev, -1)
        A = torch.stack([(L - R).reshape(-1) / 2, (L - 2 * C + R).reshape(-1)], 1)
        coef = torch.linalg.lstsq(A, (cur - C).reshape(-1, 1)).solution.squeeze(1)
        return ("pde", coef)
    A = features(prev).reshape(-1, 4)
    coef = torch.linalg.lstsq(A, cur.reshape(-1, 1)).solution.squeeze(1)
    return ("stencil3", coef)


def predict(prev, model):
    if model is None:
        return torch.zeros_like(prev)
    kind, c = model
    if kind == "pde":
        L, C, R = shift(prev, 1), prev, shift(prev, -1)
        return C + c[0] * (L - R) / 2 + c[1] * (L - 2 * C + R)
    return features(prev) @ c


def greedy_order(w):
    """Order rows into a chain where consecutive rows are as similar as possible (cosine)."""
    x = w / w.norm(dim=1, keepdim=True).clamp_min(1e-12)
    sim = x @ x.T
    n = len(w)
    order, used = [0], torch.zeros(n, dtype=torch.bool)
    used[0] = True
    for _ in range(n - 1):
        s = sim[order[-1]].clone(); s[used] = -2
        j = int(s.argmax()); order.append(j); used[j] = True
    return torch.tensor(order)


def open_loop_gain(w, kind):
    m = fit(w, kind)
    res = w[1:] - predict(w[:-1], m)
    return 10 * math.log10(w[1:].var().item() / res.var().item())


def dpcm(w, kind, step):
    """Closed-loop DPCM: returns (reconstruction, integer residual codes). First row coded directly."""
    m = fit(w, kind)
    rec = torch.empty_like(w)
    codes = torch.empty_like(w, dtype=torch.long)
    prev = torch.zeros_like(w[0])
    for i in range(len(w)):
        pred = predict(prev[None], m)[0] if (i > 0 and m is not None) else torch.zeros_like(w[i])
        q = ((w[i] - pred) / step).round()
        codes[i] = q.long(); rec[i] = pred + q * step; prev = rec[i]
    return rec, codes


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="vit_tiny_patch16_224.augreg_in21k_ft_in1k")
    p.add_argument("--root", default="data")
    p.add_argument("--target-bpw", type=float, default=3.0)
    p.add_argument("--eval-limit", type=int, default=2000)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--results", default="results/flow_predictor")
    a = p.parse_args()
    torch.set_num_threads(a.threads); torch.set_grad_enabled(False)
    model = timm.create_model(a.model, pretrained=True).eval()
    tf = timm.data.create_transform(**timm.data.resolve_data_config({}, model=model))
    groups = linear_groups(model)
    mods = {n: m for g in groups.values() for n, m in g}
    orig = {n: m.weight.detach().double().clone() for n, m in mods.items()}
    n_w = sum(w.numel() for w in orig.values())

    # ---- Part 1: open-loop prediction gain, per role, raw vs sorted rows, rows vs columns as "time"
    kinds = ["pde", "stencil3"]
    gains, orders = {}, {}
    for n, w in orig.items():
        orders[n] = greedy_order(w)
    table = []
    for role, layers in groups.items():
        row = {"role": role}
        for orient in ("rows", "cols"):
            for kind in kinds:
                for sorted_ in (False, True):
                    vals = []
                    for n, _ in layers:
                        w = orig[n] if orient == "rows" else orig[n].T.contiguous()
                        if sorted_:
                            w = w[greedy_order(w)]
                        vals.append(open_loop_gain(w, kind))
                    row[f"{orient}-{kind}{'-sorted' if sorted_ else ''}"] = sum(vals) / len(vals)
        table.append(row)
        print(role, " ".join(f"{k}={v:+.3f}dB" for k, v in row.items() if k != "role"), flush=True)

    # ---- Part 2: closed-loop DPCM vs direct quantization at matched entropy-coded rate
    cfgs = [("direct", "zero", False), ("pde-sorted", "pde", True), ("stencil3-sorted", "stencil3", True)]

    def run(kind, sorted_, alpha):
        w_hat, bits = {}, 0.0
        for n, w in orig.items():
            order = orders[n] if sorted_ else None
            ww = w[order] if sorted_ else w
            step = alpha * ww.std().item()
            rec, codes = dpcm(ww, kind, step)
            if sorted_:
                inv = torch.empty_like(order); inv[order] = torch.arange(len(order))
                rec = rec[inv]
                bits += len(order) * math.ceil(math.log2(len(order)))  # permutation
            bits += static_bits(codes) + 64 + 32 * 4  # fp32 step + coefficients
            w_hat[n] = rec.float()
        return w_hat, bits / n_w

    ev = Evaluator(model, tf, a.root, sets=("imagenetv2",), limit=a.eval_limit, workers=1)
    base = ev(model)["imagenetv2"]
    print(f"original V2 top1 {base['top1']:.4f} (n={base['n']})", flush=True)
    rd = []
    for name, kind, sorted_ in cfgs:
        lo, hi = 0.01, 5.0  # bisect alpha to hit the target rate
        for _ in range(12):
            mid = (lo * hi) ** 0.5
            _, bpw = run(kind, sorted_, mid)
            lo, hi = (mid, hi) if bpw > a.target_bpw else (lo, mid)
        w_hat, bpw = run(kind, sorted_, hi)
        mse = sum((w_hat[n].double() - orig[n]).pow(2).sum().item() for n in orig) / n_w
        for n, m in mods.items():
            m.weight.copy_(w_hat[n])
        r = ev(model)["imagenetv2"]
        for n, m in mods.items():
            m.weight.copy_(orig[n].float())
        rd.append({"method": name, "bpw": bpw, "alpha": hi, "weight_mse": mse, "top1": r["top1"], "agreement": r["agreement"]})
        print(f"{name:16s} {bpw:.3f} b/w  weight MSE {mse:.3e}  V2 top1 {r['top1']:.4f} agree {r['agreement']:.4f}", flush=True)

    out = pathlib.Path(a.results); out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"config": vars(a), "open_loop_gain_db": table,
                                                  "original": base, "closed_loop": rd}, indent=2))
    cols = [k for k in table[0] if k != "role"]
    lines = ["ASRN-Flow on ViT-Tiny block linears. Part 1: open-loop prediction gain in dB "
             "(variance removed; +6 dB ≈ 1 bit/weight saved, 0 = no predictability).", "",
             "| role | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for r in table:
        lines.append(f"| {r['role']} | " + " | ".join(f"{r[c]:+.2f}" for c in cols) + " |")
    lines += ["", f"Part 2: closed-loop coding at ~{a.target_bpw} bits/weight (entropy-coded, incl. permutation), "
              f"ImageNetV2 subset n={base['n']} (original top-1 {base['top1']:.3f}).", "",
              "| method | bits/weight | weight MSE | V2 top-1 | agree |", "|---|---|---|---|---|"]
    for r in rd:
        lines.append(f"| {r['method']} | {r['bpw']:.3f} | {r['weight_mse']:.3e} | {r['top1']:.3f} | {r['agreement']:.1%} |")
    (out / "results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
