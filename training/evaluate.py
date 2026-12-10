"""Evaluation harness: compare a (compressed / retrained) student against the original teacher.

For each evaluation set it reports
  top1 / top5   accuracy against ground-truth labels (sets with labels only)
  agreement     fraction of images where student and teacher predict the same class
  kl            mean KL(teacher || student) over the 1000-way output distribution (lower = closer)
Teacher logits are computed once per set and cached on disk.
"""
from __future__ import annotations
import pathlib
import torch
import torch.nn.functional as F

from experiments import datasets as D

EVAL_SETS = {"imagenetv2": D.imagenetv2, "distill_val": D.distill_val, "imagenette_val": D.imagenette_val}


@torch.no_grad()
def logits(model, ds, bs=64, workers=4):
    out, labels = [], []
    dev = next(model.parameters()).device  # runs on whatever device the model is on (cpu / cuda)
    for x, y in D.loader(ds, bs, workers):
        out.append(model(x.to(dev, non_blocking=True)).float().cpu()); labels.append(torch.as_tensor(y))
    return torch.cat(out), torch.cat(labels)


class Evaluator:
    def __init__(self, teacher, transform, root="data", sets=tuple(EVAL_SETS), limit=None,
                 cache_dir="data/cache", bs=64, workers=4, tag=None):
        if tag is None:  # cache key must identify the teacher model (ViT-Tiny keeps its historical name)
            arch = getattr(teacher, "default_cfg", {}).get("architecture", "")
            tag = "teacher" if arch in ("", "vit_tiny_patch16_224") else f"teacher-{arch}"
        self.sets = {s: EVAL_SETS[s](root, transform, limit) for s in sets}
        self.bs, self.workers = bs, workers
        self.teacher = {}
        cache = pathlib.Path(cache_dir); cache.mkdir(parents=True, exist_ok=True)
        for s, ds in self.sets.items():
            f = cache / f"{tag}_{s}_{len(ds)}.pt"
            if f.exists():
                self.teacher[s] = torch.load(f)
            else:
                self.teacher[s] = logits(teacher.eval(), ds, bs, workers)
                torch.save(self.teacher[s], f)

    def __call__(self, model) -> dict:
        model.eval()
        res = {}
        for s, ds in self.sets.items():
            z, y = logits(model, ds, self.bs, self.workers)
            zt, _ = self.teacher[s]
            m = {"n": len(ds), "agreement": (z.argmax(1) == zt.argmax(1)).float().mean().item(),
                 "kl": F.kl_div(F.log_softmax(z, 1), F.log_softmax(zt, 1), log_target=True,
                                reduction="batchmean").item()}
            if (y >= 0).all():
                m["top1"] = (z.argmax(1) == y).float().mean().item()
                m["top5"] = (z.topk(5, 1).indices == y[:, None]).any(1).float().mean().item()
            res[s] = m
        return res
