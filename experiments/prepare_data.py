"""Build the Step-1 datasets used for retraining (distillation) and 1000-class evaluation.

Outputs (under --root, default ./data):
  prepared/distill/       12,000 unlabeled training images: mini-ImageNet train, 120 per class x 100 classes
  prepared/distill_val/    2,000 held-out images: mini-ImageNet validation, 20 per class x 100 classes
  imagenetv2-matched-frequency-format-val/   ImageNetV2 (10,000 images, 1000 classes; folder = class index)
Images are resized so the short side is 256 px (JPEG q90), which makes training I/O cheap.
Imagenette (from get_data.sh) is kept only for continuity with Experiments 1-3; it is NOT used
for distillation, so retraining cannot specialise on the 10 Imagenette classes.
mini-ImageNet shards are class-sorted, so every shard is read and subsampled per class, then deleted.
"""
from __future__ import annotations
import argparse, collections, io, pathlib, subprocess, tarfile
import pyarrow.parquet as pq
from PIL import Image

HF = "https://huggingface.co/datasets"
MINI = HF + "/timm/mini-imagenet/resolve/main/data/{split}-{i:05d}-of-{n:05d}.parquet"
V2 = HF + "/vaishaal/ImageNetV2/resolve/main/imagenetv2-matched-frequency.tar.gz"


def fetch(url: str, dest: pathlib.Path):
    if not dest.exists():
        subprocess.run(["curl", "-sSfL", "--retry", "4", "-o", str(dest) + ".part", url], check=True)
        pathlib.Path(str(dest) + ".part").rename(dest)


def resize(data: bytes, short: int = 256) -> Image.Image:
    im = Image.open(io.BytesIO(data)).convert("RGB")
    s = short / min(im.size)
    return im.resize((max(short, round(im.width * s)), max(short, round(im.height * s))), Image.BICUBIC)


def build_mini(root: pathlib.Path, split: str, shards: int, per_class: int, out: pathlib.Path, keep_raw: bool):
    out.mkdir(parents=True, exist_ok=True)
    raw = root / "raw"; raw.mkdir(exist_ok=True)
    counts = collections.Counter(int(p.name.split("_")[0]) for p in out.glob("*.jpg"))
    for i in range(shards):
        f = raw / f"mini-{split}-{i:05d}.parquet"
        fetch(MINI.format(split=split, i=i, n=shards), f)
        t = pq.read_table(f)
        for img, label in zip(t["image"].to_pylist(), t["label"].to_pylist()):
            if counts[label] >= per_class:
                continue
            resize(img["bytes"]).save(out / f"{label:03d}_{counts[label]:04d}.jpg", quality=90)
            counts[label] += 1
        if not keep_raw:
            f.unlink()
        print(f"{split} shard {i + 1}/{shards}: {sum(counts.values())} images, {len(counts)} classes", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="data")
    p.add_argument("--train-per-class", type=int, default=120)
    p.add_argument("--val-per-class", type=int, default=20)
    p.add_argument("--keep-raw", action="store_true")
    a = p.parse_args()
    root = pathlib.Path(a.root)
    build_mini(root, "train", 13, a.train_per_class, root / "prepared/distill", a.keep_raw)
    build_mini(root, "validation", 3, a.val_per_class, root / "prepared/distill_val", a.keep_raw)
    v2 = root / "imagenetv2-matched-frequency-format-val"
    if not v2.exists():
        tar = root / "raw/imagenetv2.tar"
        fetch(V2, tar)  # despite the .tar.gz name the file is a plain tar
        with tarfile.open(tar) as t:
            t.extractall(root, filter="data")
        tar.unlink()
    print("ImageNetV2 images:", sum(1 for _ in v2.glob("*/*")))


if __name__ == "__main__":
    main()
