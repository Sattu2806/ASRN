`vit_small_patch16_224.augreg_in21k_ft_in1k`, no training. EVERY parameter counted. Coded = all 48 block linears + patch-embed + head (21,912,576 weights); pos_embed int8; norms/biases/cls fp16. V2 = ImageNetV2 first 2000; dev = held-out distill_val.

| arm | coded bpw | size (MB) | V2 top-1 | dev agree | dev KL |
|---|---|---|---|---|---|
| gptq4 (emb/head int8) | 4.367 | 12.163 | 0.6955 ± 0.020 | 94.7% | 0.0349 |
| gptq4 (all int4) | 4.250 | 11.842 | 0.6920 ± 0.020 | 93.8% | 0.0395 |
| wsic-uniform-2.5 | 2.503 | 7.056 | 0.6070 ± 0.021 | 83.0% | 0.3027 |
| wsic-alloc-2.5 | 2.503 | 7.056 | 0.6485 ± 0.021 | 87.3% | 0.1792 |
| wsic-alloc-seq-2.5 | 2.503 | 7.056 | 0.6530 ± 0.021 | 87.3% | 0.1736 |
| wsic-uniform-3.0 | 3.004 | 8.429 | 0.6850 ± 0.020 | 89.2% | 0.1126 |
| wsic-alloc-3.0 | 3.004 | 8.430 | 0.6970 ± 0.020 | 92.9% | 0.0665 |
| wsic-alloc-seq-3.0 | 3.004 | 8.430 | 0.6940 ± 0.020 | 92.9% | 0.0643 |
| wsic-uniform-3.5 | 3.506 | 9.803 | 0.6935 ± 0.020 | 92.9% | 0.0510 |
| wsic-alloc-3.5 | 3.506 | 9.804 | 0.6950 ± 0.020 | 94.6% | 0.0299 |
| wsic-alloc-seq-3.5 | 3.506 | 9.804 | 0.6995 ± 0.020 | 94.2% | 0.0301 |
