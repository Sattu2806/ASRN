# Council brief — make "ASRN" (or its successor) beat state-of-the-art model compression

## The goal (from the project owner)
Find a weight-compression method that beats quantization and every other established technique by
**at least 30–50%**. Concretely: at the SAME accuracy, the compressed model must be 30–50% SMALLER
than the best established baseline (e.g. if a strong 3-bit method holds accuracy X at 2.9 MB, we
want ≤ 1.5–2.0 MB at accuracy X), or equivalently a clearly better accuracy-vs-size curve.
The original architecture and even the name "ASRN" are NOT sacred: any change is welcome.
The long-term target is tiny on-device models (eventually a small image generator running offline
on a CPU), so peak RAM and decode speed matter too, not just file size.

## Original ASRN idea
Adaptive Shared-Representation Network: W_i ≈ B · Q(C_i) + A_i D_i — a basis B shared across layers,
per-layer coefficients C_i compressed with learned codebooks, optional low-rank per-layer corrections,
then distillation. Combination of known ideas (Basis Sharing ICLR'25, codebook/VQ, SVDQuant-style
low-rank residuals, distillation).

## Testbed and fair protocol (all numbers below use it unless stated)
- Model: pretrained timm `vit_tiny_patch16_224.augreg_in21k_ft_in1k` (5.7M params; 48 block linears =
  5.31M weights; non-block params kept at fp16 ≈ 0.82 MB in every size figure).
- Main metric: ImageNetV2 matched-frequency top-1 (10k images, 1000 classes; ±~1 pt).
  Original fp32 model: 22.87 MB, top-1 0.628.
- Calibration / retraining data: 12k unlabeled mini-ImageNet images (100 classes), never evaluated.
- Retraining recipe (same for every method): KL distillation to the original model, AdamW lr 1e-4,
  cosine, 2 epochs (374 steps, bs 64), random-resized-crop + flip, fake-quant with STE.
- Compute: 4-core CPU, no GPU here (owner also has an RTX 5080 laptop and an 8 GB Mac).

## Results so far (whole-model sizes)
| method | size | V2 top-1 |
|---|---|---|
| original fp32 | 22.87 MB | 0.628 |
| int8 RTN (group 64) | 6.29 MB | 0.628 |
| int4 RTN (group 64) | 3.64 MB | 0.584 |
| int4 + QAT distillation (2 epochs) | 3.64 MB | 0.593 |
| int3 RTN | 2.97 MB | 0.178 |
| entropy-coded uniform scalar quant, ~3.0 bits/weight, per-matrix step (no training) | ≈2.8 MB | ≈0.54 (2k-image subset) |
| pairwise vector codebook (2 weights / 6-bit index, act-weighted k-means, per-role shared codebook) | 2.85 MB | 0.458 |
| per-layer activation-aware low-rank, 75% params, fp16 | 8.77 MB | 0.136 |
| ASRN 2 shared input-side bases (blocks 0–5 / 6–11), 75% params, fp16 | 8.76 MB | 0.201 |
| ASRN 50% rank + 6-bit coeffs + 8-bit basis (before retraining) | 2.96 MB | 0.005 |

Key findings:
1. Shared bases beat per-layer low-rank at equal params (0.201 vs 0.136), so cross-layer structure is
   real — but rank reduction itself is devastating on ViT-Tiny: 75% params → 0.17, 50% → 0.006.
2. Input-side sharing (W_i ≈ C_i B) works; output-side (W_i ≈ B C_i) is worst. Contiguous block groups
   beat similarity clustering. Per-layer low-rank residuals did not beat a bigger shared basis.
3. Full-rank shared basis is exact (verified), 8-bit basis+coeffs is lossless; 4-bit COEFFICIENTS are
   worse than 4-bit weights (0.473 vs 0.585) — the reparameterisation hurts quantization.
4. Quantization depends little on calibration data; low-rank depends heavily on it (earlier results
   calibrated on the test classes were inflated 2×).
5. Distillation recovered only ~1 pt for int4 in 2 epochs (loss still falling).
6. Fluid/advection-diffusion and 3-tap stencil predictors of weights from neighbouring rows: ~0 dB
   prediction gain (≤0.4 dB after row reordering) — no spatial locality in weight matrices.
7. Neighbour-context entropy coding of quantized symbols saved ~0 bits.
8. Lattice (D4/E8) quantization with entropy coding: in progress.
9. Entropy coding alone made uniform scalar quantization much stronger at 3 bits (0.54 vs 0.18 for RTN-3).

## Repository
/home/user/ASRN (read-only for you). README.md has full write-ups; results/ has tables; code in
compression/, training/, lattice/, experiments/. docs/ has the original brainstorming chats.

## Rules for council members
- Do NOT modify anything in /home/user/ASRN and do NOT launch heavy compute (the CPU is busy with
  experiments). Reading files, short calculations, and web research are fine.
- Be rigorous and honest: cite real published results (with year/venue) for the state of the art,
  and say clearly when something is a hypothesis. Do not invent numbers.
- Write your proposal to /tmp/claude-0/s/281625351208/scratchpad/council/<your-id>.md.
