"""Imagenette (10-class ImageNet subset) loader with ImageNet class indices, for pretrained ViTs."""
from __future__ import annotations
import pathlib, random
import torch
from PIL import Image

# WordNet id -> ImageNet-1k class index
IMAGENETTE = {"n01440764": 0, "n02102040": 217, "n02979186": 482, "n03000684": 491, "n03028079": 497,
              "n03394916": 566, "n03417042": 569, "n03425413": 571, "n03445777": 574, "n03888257": 701}


def load_split(root: str, split: str, n: int, transform, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    files = sorted((wnid, p) for wnid in IMAGENETTE for p in (pathlib.Path(root) / split / wnid).glob("*.JPEG"))
    random.Random(seed).shuffle(files)
    files = files[:n]
    x = torch.stack([transform(Image.open(p).convert("RGB")) for _, p in files])
    y = torch.tensor([IMAGENETTE[w] for w, _ in files])
    return x, y
