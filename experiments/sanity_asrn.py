"""Sanity check: is the ~1% accuracy of ASRN + quantization a bug or a real effect?

Builds ASRN variants with the same code used for retraining (experiments/step2_retrain.build)
and isolates each component:
  asrn-full-c16-b16   full-rank shared basis, no quantization  -> must equal the original model
  asrn-full-c8-b8     + 8-bit coefficients and basis           -> should be close to original
  asrn-full-c4-b16    + 4-bit coefficients only
  asrn-full-c16-b4    + 4-bit basis only
  asrn-0.75-c16-b16   rank reduction only (75% params)
  asrn-0.5-c16-b16    rank reduction only (50% params)
  asrn-0.5-c6-b8      the Step-2 configuration (rank 50% + 6-bit coefficients + 8-bit basis)
  int4                reference
Also checks numerically that the full-rank reconstruction matches the original weights.
"""
from __future__ import annotations
import argparse, copy, json, pathlib
import torch
import timm

from experiments.benchmark import calibration_grams
from experiments.exp1_vit import linear_groups
from experiments.step2_retrain import build, size_mb
from training.evaluate import Evaluator
from training.qat import ASRNLinear

DEFAULT = ["asrn-full-c16-b16", "asrn-full-c8-b8", "asrn-full-c4-b16", "asrn-full-c16-b4",
           "asrn-0.75-c16-b16", "asrn-0.5-c16-b16", "asrn-0.5-c6-b8", "int4"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="vit_tiny_patch16_224.augreg_in21k_ft_in1k")
    p.add_argument("--root", default="data")
    p.add_argument("--eval-limit", type=int, default=2000)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--variants", nargs="+", default=DEFAULT)
    p.add_argument("--results", default="results/sanity_asrn")
    a = p.parse_args()
    torch.set_num_threads(a.threads); torch.set_grad_enabled(False)
    teacher = timm.create_model(a.model, pretrained=True).eval()
    tf = timm.data.create_transform(**timm.data.resolve_data_config({}, model=teacher))
    groups_t = linear_groups(teacher)
    g_cal = calibration_grams(teacher, groups_t, tf, a.root, 256, 64)
    ev = Evaluator(teacher, tf, a.root, sets=("imagenetv2",), limit=a.eval_limit, workers=1)
    orig = {n: l.weight.detach().clone() for g in groups_t.values() for n, l in g}

    rows = [{"variant": "original", "metrics": ev(teacher)["imagenetv2"]}]
    print(f"original: V2 top1 {rows[0]['metrics']['top1']:.4f} (n={rows[0]['metrics']['n']})", flush=True)
    for v in a.variants:
        s = copy.deepcopy(teacher); g = linear_groups(s)
        holders = build(s, v, g, g_cal)
        # reconstruction check: compare effective weights with the originals
        rel = []
        for name, mod in s.named_modules():
            if isinstance(mod, ASRNLinear):
                w_hat = mod.group[0].weight(mod.index)
                rel.append(((w_hat - orig[name]).norm() / orig[name].norm()).item())
            elif hasattr(mod, "bits") and name in orig:
                from training.qat import fake_quant
                rel.append(((fake_quant(mod.weight, mod.bits) - orig[name]).norm() / orig[name].norm()).item())
        m = ev(s)["imagenetv2"]
        row = {"variant": v, "size_mb": size_mb(s, holders, g), "weight_rel_err_mean": sum(rel) / len(rel),
               "weight_rel_err_max": max(rel), "metrics": m}
        rows.append(row)
        print(f"{v:20s} {row['size_mb']:.2f} MB  weight err mean {row['weight_rel_err_mean']:.2e} "
              f"max {row['weight_rel_err_max']:.2e}  V2 top1 {m['top1']:.4f} agree {m['agreement']:.4f} kl {m['kl']:.3f}", flush=True)

    out = pathlib.Path(a.results); out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"config": vars(a), "rows": rows}, indent=2))
    lines = [f"ASRN collapse investigation — ImageNetV2 subset (n={rows[0]['metrics']['n']}).", "",
             "| variant | size (MB) | rel. weight error (mean / max) | V2 top-1 | agree w/ original | KL |", "|---|---|---|---|---|---|",
             f"| original | 22.87 | 0 | {rows[0]['metrics']['top1']:.3f} | 100% | 0 |"]
    for r in rows[1:]:
        lines.append(f"| {r['variant']} | {r['size_mb']:.2f} | {r['weight_rel_err_mean']:.2e} / {r['weight_rel_err_max']:.2e} | "
                     f"{r['metrics']['top1']:.3f} | {r['metrics']['agreement']:.1%} | {r['metrics']['kl']:.3f} |")
    (out / "results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
