#!/usr/bin/env bash
# Download Imagenette (10-class ImageNet subset, ~340 MB) into ./data
set -euo pipefail
mkdir -p data && cd data
curl -fL -o imagenette2-320.tgz https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz
tar xzf imagenette2-320.tgz && rm imagenette2-320.tgz
