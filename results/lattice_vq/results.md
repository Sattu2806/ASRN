Lattice VQ on ViT-Tiny block linears, no training. ImageNetV2 subset n=2000 (original top-1 0.623). Bits/weight include fp16 scales and coding tables.

| method | bits/weight (order-0) | with left-neighbour ctx | with up-neighbour ctx | layer out-err | V2 top-1 | agree |
|---|---|---|---|---|---|---|
| vq-pairs-6bit (Exp 2) (entropy-coded idx: 2.947) | 3.064 | — | — | 0.1603 | 0.465 | 57.2% |
| z1-aw | 2.500 | 2.509 | 2.498 | 0.2188 | 0.267 | 30.9% |
| d4-aw | 2.500 | 2.505 | 2.492 | 0.2257 | 0.243 | 28.0% |
| e8-aw | 2.499 | 2.507 | 2.497 | 0.2186 | 0.298 | 34.0% |
| e8 | 2.499 | 2.506 | 2.504 | 0.2249 | 0.232 | 26.9% |
| z1-aw | 2.999 | 3.014 | 3.002 | 0.1529 | 0.499 | 61.1% |
| d4-aw | 2.999 | 3.010 | 2.994 | 0.1568 | 0.491 | 62.8% |
| e8-aw | 3.000 | 3.012 | 2.999 | 0.1495 | 0.512 | 63.2% |
| e8 | 3.000 | 3.010 | 3.007 | 0.1534 | 0.510 | 64.0% |
