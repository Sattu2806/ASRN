`vit_tiny_patch16_224.augreg_in21k_ft_in1k`, no training. EVERY parameter counted. Coded = all 48 block linears + patch-embed + head (5,647,872 weights); pos_embed int8; norms/biases/cls fp16. V2 = ImageNetV2 first 2000; dev = held-out distill_val.

| arm | coded bpw | size (MB) | V2 top-1 | dev agree | dev KL |
|---|---|---|---|---|---|
| gptq4 (emb/head int8) | 4.479 | 3.264 | 0.6045 ± 0.021 | 86.8% | 0.1379 |
| gptq4 (all int4) | 4.250 | 3.102 | 0.6010 ± 0.021 | 86.3% | 0.1479 |
| wsic-uniform-2.5 | 2.513 | 1.876 | 0.4595 ± 0.022 | 66.0% | 0.7438 |
| wsic-alloc-2.5 | 2.512 | 1.875 | 0.4685 ± 0.022 | 68.8% | 0.6877 |
| wsic-alloc-seq-2.5 | 2.512 | 1.875 | 0.4730 ± 0.022 | 69.4% | 0.6669 |
| wsic-uniform-3.0 | 3.018 | 2.232 | 0.5670 ± 0.022 | 82.4% | 0.2613 |
| wsic-alloc-3.0 | 3.017 | 2.232 | 0.5735 ± 0.022 | 83.1% | 0.2233 |
| wsic-alloc-seq-3.0 | 3.017 | 2.232 | 0.5780 ± 0.022 | 83.2% | 0.2379 |
| wsic-uniform-3.5 | 3.526 | 2.591 | 0.5885 ± 0.022 | 88.0% | 0.1171 |
| wsic-alloc-3.5 | 3.525 | 2.590 | 0.6045 ± 0.021 | 88.6% | 0.1006 |
| wsic-alloc-seq-3.5 | 3.525 | 2.590 | 0.6040 ± 0.021 | 89.6% | 0.0984 |
