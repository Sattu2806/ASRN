"""Streaming image datasets for distillation and evaluation (nothing is preloaded into RAM)."""
from __future__ import annotations
import pathlib
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from experiments.vit_data import IMAGENETTE


class Files(Dataset):
    """Image files with optional integer labels (-1 = unlabeled)."""

    def __init__(self, paths, labels=None, transform=None):
        self.paths = list(paths)
        self.labels = list(labels) if labels is not None else [-1] * len(self.paths)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = Image.open(self.paths[i]).convert("RGB")
        return (self.transform(im) if self.transform else im), self.labels[i]


def imagenetv2(root="data", transform=None, limit=None):
    """ImageNetV2 matched-frequency: folder name = ImageNet-1k class index."""
    d = pathlib.Path(root) / "imagenetv2-matched-frequency-format-val"
    files = sorted(d.glob("*/*"), key=lambda p: (int(p.parent.name), p.name))
    files = _subsample(files, limit)
    return Files(files, [int(p.parent.name) for p in files], transform)


def distill(root="data", transform=None, limit=None):
    return Files(_subsample(sorted((pathlib.Path(root) / "prepared/distill").glob("*.jpg")), limit), None, transform)


def distill_val(root="data", transform=None, limit=None):
    return Files(_subsample(sorted((pathlib.Path(root) / "prepared/distill_val").glob("*.jpg")), limit), None, transform)


def imagenette_val(root="data", transform=None, limit=None):
    d = pathlib.Path(root) / "imagenette2-320/val"
    files = _subsample(sorted(p for w in IMAGENETTE for p in (d / w).glob("*.JPEG")), limit)
    return Files(files, [IMAGENETTE[p.parent.name] for p in files], transform)


def _subsample(files, limit):
    """Deterministic, class-balanced-ish subsample: every k-th file of a sorted list."""
    if limit is None or limit >= len(files):
        return files
    step = len(files) / limit
    return [files[int(i * step)] for i in range(limit)]


def loader(ds, bs=64, workers=4, shuffle=False):
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers,
                      persistent_workers=False, drop_last=shuffle)
