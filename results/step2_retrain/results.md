After identical quantization-aware distillation. Main score: ImageNetV2 top-1 (10k images, 1000 classes, ±~0.01).
Original model: 22.87 MB, V2 top-1 0.628.

| variant | size (MB) | V2 top-1 before | V2 top-1 after | V2 top-5 after | agrees with original | held-out agree | Imagenette top-1 |
|---|---|---|---|---|---|---|---|
| int4 | 3.64 | 0.584 | **0.592** | 0.822 | 78.8% | 88.7% | 0.753 |
| int3 | 2.97 | 0.178 | **0.440** | 0.710 | 54.1% | 79.3% | 0.605 |
