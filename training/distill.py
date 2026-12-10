"""Knowledge distillation: train a student to match the teacher's output distribution.

Loss: KL(teacher || student) on softened logits (temperature T, scaled by T^2). No labels are used.
The same recipe (data, augmentation, steps, optimiser, schedule) is used for every method.
"""
from __future__ import annotations
import math, time
import torch
import torch.nn.functional as F
from torchvision import transforms as T

from experiments import datasets as D


def train_transform(cfg):
    return T.Compose([T.RandomResizedCrop(cfg["input_size"][-1], scale=(0.35, 1.0),
                                          interpolation=T.InterpolationMode.BICUBIC),
                      T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(cfg["mean"], cfg["std"])])


def distill(student, teacher, cfg, root="data", epochs=2, lr=1e-4, bs=64, workers=3, temperature=1.0,
            limit=None, log_every=50, log=print):
    ds = D.distill(root, train_transform(cfg), limit)
    dl = D.loader(ds, bs, workers, shuffle=True)
    steps = epochs * len(dl)
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, steps // 20)) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    teacher.eval(); student.train()
    step, t0, run = 0, time.time(), 0.0
    history = []
    for _ in range(epochs):
        for x, _ in dl:
            x = x.to(next(student.parameters()).device, non_blocking=True)
            with torch.no_grad():
                zt = teacher(x)
            with torch.enable_grad():
                zs = student(x)
                loss = F.kl_div(F.log_softmax(zs / temperature, 1), F.log_softmax(zt / temperature, 1),
                                log_target=True, reduction="batchmean") * temperature ** 2
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step()
            step += 1
            run = 0.9 * run + 0.1 * loss.item() if step > 1 else loss.item()
            if step % log_every == 0 or step == steps:
                history.append({"step": step, "loss": run})
                log(f"  step {step}/{steps} loss {run:.4f} ({time.time()-t0:.0f}s)")
    student.eval()
    return history
