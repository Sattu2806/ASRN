Original vs compressed — `vit_tiny_patch16_224.augreg_in21k_ft_in1k`, 3925 Imagenette val images (1000-way top-1, 95% CI).

| variant | what changed | size (MB) | smaller than original | top-1 | accuracy kept | agrees with original |
|---|---|---|---|---|---|---|
| original-fp32 | Unmodified pretrained model (32-bit) | 22.87 | 1.0x | 0.791 ± 0.013 | 100% | 100.0% |
| fp16 | Original weights stored at 16-bit (lossless reference size) | 11.43 | 2.0x | 0.791 ± 0.013 | 100% | 100.0% |
| int8 | Exp 2: uniform 8-bit rounding | 6.29 | 3.6x | 0.792 ± 0.013 | 100% | 99.5% |
| int4 | Exp 2: uniform 4-bit rounding | 3.64 | 6.3x | 0.758 ± 0.013 | 96% | 85.2% |
| vq-3bit | Exp 2: learned vector codebook, ~3 bits/weight | 2.85 | 8.0x | 0.617 ± 0.015 | 78% | 66.8% |
| lowrank-75 | Exp 1: per-layer activation-aware low-rank, 75% params, fp16 | 8.77 | 2.6x | 0.516 ± 0.016 | 65% | 51.8% |
| asrn-2basis-75 | Exp 3: ASRN 2 shared bases (blocks 0-5, 6-11), 75% params, fp16 | 8.76 | 2.6x | 0.591 ± 0.015 | 75% | 59.8% |
