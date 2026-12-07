Before retraining — `vit_tiny_patch16_224.augreg_in21k_ft_in1k`. Main score: ImageNetV2 (10000 images, 1000 classes); ± is the 95% interval. Agreement/KL compare with the original model's predictions.

| variant | what changed | size (MB) | V2 top-1 | V2 top-5 | V2 agree | V2 KL | held-out agree | Imagenette top-1 |
|---|---|---|---|---|---|---|---|---|
| original-fp32 | unmodified pretrained model | 22.87 | 0.628 ± 0.009 | 0.849 | 100.0% | 0.000 | 100.0% | 0.791 |
| int8 | uniform 8-bit rounding | 6.29 | 0.628 ± 0.009 | 0.849 | 98.6% | 0.001 | 99.2% | 0.792 |
| int4 | uniform 4-bit rounding | 3.64 | 0.584 ± 0.010 | 0.817 | 77.4% | 0.266 | 84.6% | 0.758 |
| int3 | uniform 3-bit rounding | 2.97 | 0.178 ± 0.007 | 0.368 | 20.1% | 3.307 | 25.9% | 0.257 |
| vq-3bit | learned vector codebook, ~3 bits/weight | 2.85 | 0.458 ± 0.010 | 0.705 | 55.6% | 1.009 | 67.9% | 0.608 |
| lowrank-75 | per-layer activation-aware low-rank, 75% params, fp16 | 8.77 | 0.136 ± 0.007 | 0.337 | 15.3% | 3.268 | 26.6% | 0.226 |
| asrn-2basis-75 | ASRN 2 shared bases (blocks 0-5, 6-11), 75% params, fp16 | 8.76 | 0.201 ± 0.008 | 0.423 | 22.6% | 2.722 | 34.3% | 0.251 |
