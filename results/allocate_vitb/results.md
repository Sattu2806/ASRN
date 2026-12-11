`vit_base_patch16_224.augreg2_in21k_ft_in1k`, no training. EVERY parameter counted. Coded = all 48 block linears + patch-embed + head (86,292,480 weights); pos_embed int8; norms/biases/cls fp16. V2 = ImageNetV2 first 2000; dev = held-out distill_val.

| arm | coded bpw | size (MB) | V2 top-1 | dev agree | dev KL |
|---|---|---|---|---|---|
| gptq4 (emb/head int8) | 4.309 | 46.882 | 0.7495 ± 0.019 | 98.0% | 0.0152 |
| gptq4 (all int4) | 4.250 | 46.242 | 0.7500 ± 0.019 | 97.8% | 0.0163 |
| wsic-uniform-2.5 | 2.502 | 27.392 | 0.7400 ± 0.019 | 95.6% | 0.0612 |
| wsic-alloc-2.5 | 2.502 | 27.391 | 0.7500 ± 0.019 | 96.7% | 0.0341 |
| wsic-alloc-seq-2.5 | 2.502 | 27.391 | 0.7475 ± 0.019 | 96.9% | 0.0336 |
| wsic-uniform-3.0 | 3.004 | 32.798 | 0.7460 ± 0.019 | 96.5% | 0.0301 |
| wsic-alloc-3.0 | 3.004 | 32.798 | 0.7515 ± 0.019 | 97.8% | 0.0204 |
| wsic-alloc-seq-3.0 | 3.004 | 32.798 | 0.7550 ± 0.019 | 97.9% | 0.0191 |
| wsic-uniform-3.5 | 3.505 | 38.211 | 0.7565 ± 0.019 | 97.6% | 0.0173 |
| wsic-alloc-3.5 | 3.505 | 38.208 | 0.7540 ± 0.019 | 98.5% | 0.0116 |
| wsic-alloc-seq-3.5 | 3.505 | 38.207 | 0.7555 ± 0.019 | 98.4% | 0.0116 |
