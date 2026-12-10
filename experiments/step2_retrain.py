"""Retraining Step 2 — fair go/no-go: quantization-aware distillation for every method.

Every variant gets the identical recipe (training/distill.py: same 12k unlabeled images,
augmentation, epochs, optimiser, LR schedule, KL-to-teacher loss), then is evaluated on
ImageNetV2 (1000 classes), held-out images and Imagenette. Sizes are whole-model (block
linears at their compressed size + everything else at fp16), counted exactly.
Variants:
  int4 / int3              uniform b-bit weights (fp16 scale per 64), trained with fake quantization
  asrn-F-cBC-bBB           ASRN: 2 contiguous groups of blocks per role share an input basis B
                           (W_i = C_i B); rank from F = fraction of dense params; coefficients at
                           BC bits, basis at BB bits; all trained with fake quantization
"""
from __future__ import annotations
import argparse, copy, json, math, pathlib, time
import torch
import timm

from compression.adaptive import cluster_layers
from compression.svd_initializer import shared_input_basis
from experiments.benchmark import calibration_grams
from experiments.exp1_vit import linear_groups
from training.distill import distill
from training.evaluate import Evaluator
from training.qat import ASRNGroup, ASRNLinear, ASRNVQGroup, GroupLinear, QuantLinear, VQGroup, set_module


def build(model, variant, groups, g_cal):
    """Replace block linears in `model` (in place). Returns the list of modules holding compressed weights."""
    holders = []
    if variant.startswith("int"):
        bits = int(variant[3:])
        for layers in groups.values():
            for name, lin in layers:
                q = QuantLinear(lin, bits); set_module(model, name, q); holders.append(q)
        return holders
    if variant.startswith("vq-"):  # vq-d2-6: blocks of 2, 6-bit index, one codebook per role
        _, d, bits = variant.split("-")
        for layers in groups.values():
            grp = VQGroup([lin.weight for _, lin in layers], [g_cal[n].diagonal() for n, _ in layers], int(bits), int(d[1:]))
            model.add_module(f"vq_{layers[0][0].replace('.', '_')}", grp); holders.append(grp)
            for j, (name, lin) in enumerate(layers):
                set_module(model, name, GroupLinear(grp, j, lin.bias))
        return holders
    if variant.startswith("asrnvq-"):  # asrnvq-0.75-d2-8-b8: rank 75%, coeffs VQ pairs 8-bit idx, basis int8
        _, f, d, bits, bb = variant.split("-")
        f, d, bits, bb = float(f), int(d[1:]), int(bits), int(bb[1:])
        for layers in groups.values():
            for idx in cluster_layers(len(layers), 2):
                sub = [layers[i] for i in idx]
                ws = [lin.weight.detach().double() for _, lin in sub]
                gs = [g_cal[name].double() for name, _ in sub]
                out_f, in_f = ws[0].shape
                k = int(f * len(sub) * out_f * in_f) // (in_f + len(sub) * out_f)
                k = max(8, min(in_f, k // 8 * 8))
                b, cs = shared_input_basis(ws, k, gs)
                grp = ASRNVQGroup(b, [c.float() for c in cs], [(b @ g @ b.T).diagonal().float() for g in gs], bb, bits, d)
                model.add_module(f"asrnvq_{sub[0][0].replace('.', '_')}", grp); holders.append(grp)
                for j, (name, lin) in enumerate(sub):
                    set_module(model, name, GroupLinear(grp, j, lin.bias))
        return holders
    if variant.startswith("asrn"):
        _, f, cb, bb = variant.split("-")
        full = f == "full"  # k = in_features: exact reparameterisation (sanity check)
        f, cb, bb = (1.0 if full else float(f)), int(cb[1:]), int(bb[1:])
        for layers in groups.values():
            n = len(layers)
            for idx in cluster_layers(n, 2):
                sub = [layers[i] for i in idx]
                ws = [lin.weight.detach().double() for _, lin in sub]
                gs = [g_cal[name].double() for name, _ in sub]
                out_f, in_f = ws[0].shape
                k = int(f * len(sub) * out_f * in_f) // (in_f + len(sub) * out_f)
                k = in_f if full else max(8, min(in_f, k // 8 * 8))
                b, cs = shared_input_basis(ws, k, gs)
                grp = ASRNGroup(b, cs, bb, cb)
                model.add_module(f"asrn_{sub[0][0].replace('.', '_')}", grp)  # register shared params once
                holders.append(grp)
                for j, (name, lin) in enumerate(sub):
                    set_module(model, name, ASRNLinear(grp, j, lin.bias))
        return holders
    raise ValueError(variant)


def size_mb(model, holders, groups):
    block_w = sum(lin.weight.numel() for layers in groups.values() for _, lin in layers)
    total = sum(p.numel() for p in timm.create_model(model.default_cfg["architecture"]).parameters())
    other = total - block_w  # embeddings, norms, biases, head: stored at fp16
    return (sum(h.storage_bits() for h in holders) + other * 16) / 8 / 1e6


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="vit_tiny_patch16_224.augreg_in21k_ft_in1k")
    p.add_argument("--root", default="data")
    p.add_argument("--variants", nargs="+", default=["int4", "int3"])
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--train-limit", type=int, default=None)
    p.add_argument("--eval-limit", type=int, default=None)
    p.add_argument("--sizes-only", action="store_true", help="print variant sizes and exit")
    p.add_argument("--skip-before", action="store_true", help="skip the before-training evaluation")
    p.add_argument("--results", default="results/step2_retrain")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    torch.manual_seed(0)
    torch.set_grad_enabled(False)

    teacher = timm.create_model(a.model, pretrained=True).eval()
    cfg = timm.data.resolve_data_config({}, model=teacher)
    tf = timm.data.create_transform(**cfg)
    groups_t = linear_groups(teacher)
    g_cal = calibration_grams(teacher, groups_t, tf, a.root, 256, a.bs)

    if a.sizes_only:
        for v in a.variants:
            s = copy.deepcopy(teacher); g = linear_groups(s)
            print(f"{v:22s} {size_mb(s, build(s, v, g, g_cal), g):.3f} MB")
        return

    ev = Evaluator(teacher, tf, a.root, limit=a.eval_limit, bs=a.bs, workers=a.workers)
    out = pathlib.Path(a.results); out.mkdir(parents=True, exist_ok=True)
    ckpt = pathlib.Path(a.root) / "checkpoints"; ckpt.mkdir(parents=True, exist_ok=True)
    res_file = out / "results.json"
    rows = json.loads(res_file.read_text())["rows"] if res_file.exists() else []
    for v in a.variants:
        t0 = time.time()
        student = copy.deepcopy(teacher)
        g = linear_groups(student)
        holders = build(student, v, g, g_cal)
        mb = size_mb(student, holders, g)
        student.to(a.device); teacher.to(a.device)
        before = None if a.skip_before else ev(student)
        if before:
            print(f"{v}: {mb:.3f} MB, before: V2 top1 {before['imagenetv2']['top1']:.4f}", flush=True)
        for prm in student.parameters():
            prm.requires_grad_(True)
        hist = distill(student, teacher, cfg, a.root, a.epochs, a.lr, a.bs, a.workers, limit=a.train_limit,
                       log=lambda s: print(s, flush=True))
        after = ev(student)
        torch.save(student.state_dict(), ckpt / f"{v}.pt")
        teacher.cpu()
        row = {"variant": v, "size_mb": mb, "before": before, "after": after, "history": hist,
               "recipe": {"epochs": a.epochs, "lr": a.lr, "bs": a.bs, "train_limit": a.train_limit},
               "minutes": (time.time() - t0) / 60}
        rows = [r for r in rows if r["variant"] != v] + [row]
        res_file.write_text(json.dumps({"rows": rows}, indent=2))
        print(f"{v}: {mb:.3f} MB, after: V2 top1 {after['imagenetv2']['top1']:.4f} "
              f"agree {after['imagenetv2']['agreement']:.4f} ({row['minutes']:.1f} min)", flush=True)
        write_table(rows, out)


def write_table(rows, out):
    lines = ["After identical quantization-aware distillation. Main score: ImageNetV2 top-1 (10k images, 1000 classes, ±~0.01).",
             "Original model: 22.87 MB, V2 top-1 0.628.", "",
             "| variant | size (MB) | V2 top-1 before | V2 top-1 after | V2 top-5 after | agrees with original | held-out agree | Imagenette top-1 |",
             "|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: -r["size_mb"]):
        b = f"{r['before']['imagenetv2']['top1']:.3f}" if r["before"] else "—"
        v2, dv, ie = (r["after"][s] for s in ("imagenetv2", "distill_val", "imagenette_val"))
        lines.append(f"| {r['variant']} | {r['size_mb']:.2f} | {b} | **{v2['top1']:.3f}** | {v2['top5']:.3f} | "
                     f"{v2['agreement']:.1%} | {dv['agreement']:.1%} | {ie['top1']:.3f} |")
    (out / "results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
