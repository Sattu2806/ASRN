#!/usr/bin/env bash
# Download all datasets into ./data (about 2.5 GB on disk when done; ~7.5 GB is streamed and discarded).
#   imagenette2-320/    Imagenette, 10 ImageNet classes (Experiments 1-3, continuity only)
#   prepared/distill/   12,000 mini-ImageNet train images, 100 classes (retraining data, unlabeled)
#   prepared/distill_val/ 2,000 held-out mini-ImageNet images
#   imagenetv2-matched-frequency-format-val/  ImageNetV2, 10,000 images, 1000 classes (main test)
set -euo pipefail
mkdir -p data
if [ ! -d data/imagenette2-320 ]; then
  curl -fL -o data/imagenette2-320.tgz https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz
  tar xzf data/imagenette2-320.tgz -C data && rm data/imagenette2-320.tgz
fi
python -m experiments.prepare_data --root data
