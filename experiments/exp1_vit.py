"""Experiment 1 on a pretrained ViT: compress its existing weight matrices, no training.

Linear layers of the same role (qkv, attn proj, fc1, fc2) across all transformer blocks form
a group. Each group is factorised at a parameter budget by every method in
compression.factorize.METHODS. Calibration inputs come from Imagenette train images and
evaluation uses held-out val images. Reported:
  * per-group relative layer-output error on held-out activations
  * end-to-end: every group compressed at once, top-1 accuracy (1000-way) and
    agreement with the uncompressed model's predictions.
"""
from __future__ import annotations
import argparse, collections, json, pathlib, time
import torch
import timm

from compression.factorize import METHODS, fit_group
from experiments.vit_data import load_split

ROLES = {"attn.qkv": "qkv", "attn.proj": "proj", "mlp.fc1": "fc1", "mlp.fc2": "fc2"}


def linear_groups(model) -> dict[str, list[tuple[str, torch.nn.Linear]]]:
    groups = collections.defaultdict(list)
    for name, mod in model.named_modules():
        for suffix, role in ROLES.items():
            if name.endswith(suffix) and isinstance(mod, torch.nn.Linear):
                groups[role].append((name, mod))
    return dict(groups)


@torch.no_grad()
def input_grams(model, mods: dict[str, torch.nn.Linear], x: torch.Tensor, bs: int) -> dict[str, torch.Tensor]:
    """Average input Gram X^T X / n of every listed linear layer (n = tokens)."""
    acc, cnt, hooks = {}, collections.Counter(), []
    for name, m in mods.items():
        def hook(_m, inp, _out, name=name):
            a = inp[0].reshape(-1, inp[0].shape[-1]).cpu().double()  # float64 on CPU (consumer GPUs: fp64 at 1/64 rate)
            acc[name] = acc.get(name, 0) + a.T @ a
            cnt[name] += a.shape[0]
        hooks.append(m.register_forward_hook(hook))
    dev = next(model.parameters()).device
    for i in range(0, len(x), bs):
        model(x[i:i + bs].to(dev))
    for h in hooks:
        h.remove()
    return {n: (acc[n] / cnt[n]).float().cpu() for n in mods}


@torch.no_grad()
def predict(model, x, bs):
    return torch.cat([model(x[i:i + bs]).argmax(-1) for i in range(0, len(x), bs)])


def rel_out_err(w, w_hat, g):
    e = (w - w_hat).double(); g = g.double(); w = w.double()
    return (torch.trace(e @ g @ e.T) / torch.trace(w @ g @ w.T)).sqrt().item()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="vit_tiny_patch16_224.augreg_in21k_ft_in1k")
    p.add_argument("--data", required=True, help="path to imagenette2-320")
    p.add_argument("--calib", type=int, default=256)
    p.add_argument("--eval", type=int, default=1000)
    p.add_argument("--budgets", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    p.add_argument("--methods", nargs="+", default=list(METHODS))
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--results", default="results/exp1_vit")
    a = p.parse_args()
    torch.manual_seed(0)
    torch.set_grad_enabled(False)

    model = timm.create_model(a.model, pretrained=True).eval()
    cfg = timm.data.resolve_data_config({}, model=model)
    tf = timm.data.create_transform(**cfg)
    xc, _ = load_split(a.data, "train", a.calib, tf)
    xe, ye = load_split(a.data, "val", a.eval, tf)

    groups = linear_groups(model)
    mods = {n: m for g in groups.values() for n, m in g}
    t0 = time.time()
    g_cal = input_grams(model, mods, xc, a.bs)
    g_val = input_grams(model, mods, xe, a.bs)
    orig = {n: m.weight.detach().clone() for n, m in mods.items()}
    base_pred = predict(model, xe, a.bs)
    base_acc = (base_pred == ye).float().mean().item()
    dense_total = sum(w.numel() for w in orig.values())
    print(f"{a.model}: baseline top-1 {base_acc:.4f} on {a.eval} val images; "
          f"{dense_total:,} params in {len(mods)} grouped linears ({time.time()-t0:.0f}s)")

    rows = []
    for frac in a.budgets:
        for method in a.methods:
            stored, group_err = 0, {}
            for role, layers in groups.items():
                names = [n for n, _ in layers]
                w_hat, params, rank = fit_group(method, [orig[n] for n in names], frac,
                                                [g_cal[n] for n in names])
                stored += params
                group_err[role] = {"rank": rank, "output_err": sum(
                    rel_out_err(orig[n], h, g_val[n]) for n, h in zip(names, w_hat)) / len(names)}
                for n, h in zip(names, w_hat):
                    mods[n].weight.copy_(h)
            pred = predict(model, xe, a.bs)
            for n, m in mods.items():
                m.weight.copy_(orig[n])
            row = {"budget": frac, "method": method, "params": stored, "ratio": dense_total / stored,
                   "top1": (pred == ye).float().mean().item(),
                   "agreement": (pred == base_pred).float().mean().item(), "groups": group_err}
            rows.append(row)
            print(f"budget {frac:.0%} {method:15s} top1 {row['top1']:.4f} agree {row['agreement']:.4f} "
                  + " ".join(f"{r}:{e['output_err']:.3f}(k={e['rank']})" for r, e in group_err.items()), flush=True)

    out = pathlib.Path(a.results); out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(
        {"config": vars(a), "baseline_top1": base_acc, "dense_params": dense_total, "rows": rows}, indent=2))
    roles = list(groups)
    lines = [f"Model `{a.model}` — baseline top-1 **{base_acc:.4f}** ({a.eval} Imagenette val images, "
             f"1000-way); {dense_total:,} weights in grouped linears.", "",
             "| budget | method | ratio | top-1 | agree | " + " | ".join(f"{r} out-err (k)" for r in roles) + " |",
             "|---|---|---|---|---|" + "---|" * len(roles)]
    for r in rows:
        lines.append(f"| {r['budget']:.0%} | {r['method']} | {r['ratio']:.2f}x | {r['top1']:.4f} | {r['agreement']:.4f} | "
                     + " | ".join(f"{r['groups'][g]['output_err']:.3f} ({r['groups'][g]['rank']})" for g in roles) + " |")
    (out / "results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
