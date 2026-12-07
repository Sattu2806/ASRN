ASRN-Flow on ViT-Tiny block linears. Part 1: open-loop prediction gain in dB (variance removed; +6 dB ≈ 1 bit/weight saved, 0 = no predictability).

| role | rows-pde | rows-pde-sorted | rows-stencil3 | rows-stencil3-sorted | cols-pde | cols-pde-sorted | cols-stencil3 | cols-stencil3-sorted |
|---|---|---|---|---|---|---|---|---|
| qkv | -1.25 | -0.40 | +0.00 | +0.36 | -1.26 | -0.91 | +0.00 | +0.08 |
| proj | -1.27 | -0.85 | +0.00 | +0.11 | -1.25 | -0.80 | +0.00 | +0.13 |
| fc1 | -1.23 | -0.35 | +0.00 | +0.39 | -1.29 | -0.91 | +0.00 | +0.09 |
| fc2 | -1.27 | -0.98 | +0.00 | +0.06 | -1.25 | -0.34 | +0.00 | +0.41 |

Part 2: closed-loop coding at ~3.0 bits/weight (entropy-coded, incl. permutation), ImageNetV2 subset n=2000 (original top-1 0.623).

| method | bits/weight | weight MSE | V2 top-1 | agree |
|---|---|---|---|---|
| direct | 2.999 | 7.880e-05 | 0.541 | 69.2% |
| pde-sorted | 2.998 | 9.711e-05 | 0.512 | 64.0% |
| stencil3-sorted | 2.998 | 7.879e-05 | 0.543 | 67.4% |
