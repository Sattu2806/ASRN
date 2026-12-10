# c02-infotheory — Round 2

## 1. Critique

**Strongest**
- **c08's measurement:** rotation does *not* lower the entropy-coded rate at equal MSE (3.550 vs 3.569 bpw). This matches theory. WaterSIC distortion depends only on det Σ, so it is rotation-invariant. Under entropy-coded, column-waterfilled quantization, rotation adds about 0. Rotation pays off only for *fixed-rate* codes (TCQ/E8, no scale overhead).
- **c04's baseline repair:** absmax scales, a wasted grid level, 374 steps, and int2/int3 never QAT'd. Together with c09's rule (same budget, dev split, measured bytes, two accuracy targets), a claim cannot be falsified without these.
- **c05 S2 / c04 S3 (change the function: depth-sharing, bigger model at lower bits):** the only ideas not capped by the ~0.25-bit rate-distortion headroom. They are data-limited here, though.

**Weakest, wrong, or double-counted**
- **Rotation claims of 0.3–0.7 bit/weight (c03 S1, c05 E1 "+3–8 pts"):** contradicted by c08's data and by rotation invariance. Any rotation gain is really "drop group scales" or "GPTQ became robust", and those are counted elsewhere.
- **c01 S1, "TCQ 0.25–0.4 bit over our ECSQ":** at 2 bpw on a Gaussian, ECSQ reaches MSE ≈0.08–0.09 (not the Lloyd-Max 0.118), against 0.069 for TCQ. That is ≤0.1–0.18 bit. c01's 3.25 → 2.2 bpw compares against *fixed-rate* GPTQ, so most of it is entropy coding plus scale removal.
- **c04 S2 "15–30%":** includes entropy coding (10–13%) and scale removal (8%). A strong entropy-coded baseline already has both. The incremental part is the rate penalty only.
- **The same item claimed by several members:**
  - GPTQ error feedback: c01, c02, c07, c08, c10.
  - Scale overhead: c01, c04, c06, c08, c10, c02.
  - Non-block parameters: everyone.
  - Sensitivity allocation: c01 S2, c02, c03 S2, c10 S1, and implicitly c04 S2.
  - Dead-zone rounding (c07): at ~3 bpw the RD dead-zone gain is a few hundredths of a bit; it lives inside entropy coding.

  Each of these may be counted once, and the first three belong to the *baseline*.
- **c10 S3 (MIRACLE stochastic coding):** high compute, no transformer evidence, and its space-filling 0.25-bit target overlaps with TCQ/lattice.

## 2. My revision
My Round-1 "0.60 bit/weight" was measured against per-matrix ECSQ. Split per layer (using my Round-1 decomposition):
- GPTQ-style feedback with a uniform step accounts for 0.42 bit. That is **baseline** (Huffman-GPTQ).
- WaterSIC column waterfilling accounts for only **0.18 bit**.

I therefore now count as genuinely above a strong baseline:
- 0.18 bit (in-layer waterfilling);
- 0.1–0.3 bit (cross-layer allocation by KL sensitivity), a hypothesis;
- the rate-penalized QAT increment, 5–15% (hypothesis).

I drop rotation from the entropy-coded path. TCQ should be kept only as a deployment format (fixed rate, low RAM), not counted as a size gain.

## 3. Combined plan and arithmetic
**Strong baseline:** Huffman-GPTQ, per-row scales, LSQ-QAT at an equal (saturated) budget, non-block parameters at 6 bits (≈0.25 MB).

Example at ~2.6 block bpw: 1.73 MB of block weights + 0.25 MB non-block = 1.98 MB.

**Plan:**
- (a) WaterSIC + cross-layer KL allocation: −0.28 to −0.48 bpw, i.e. 11–18% of block bits.
- (b) Rate-penalized KD on that grid: a further 5–15% of block bits.

Combined effect on block bits: 0.82–0.89 × 0.85–0.95 ≈ **0.70–0.85**.

Whole model: (0.70–0.85 × 1.73 + 0.25) / 1.98 ≈ **0.74–0.87, i.e. 13–26% smaller** (central estimate about 20%).

**Novelty:** WaterSIC (ICML'26) and entropy-penalized training (Oktay ICLR'20, DiffQ) are established. The combination of waterfilled SIC as the QAT grid, a KL-sensitivity cross-layer split, and a rate penalty during distillation on ViTs is new, but incremental. To reach ≥30% we need a functional lever stacked on top: c05 depth-sharing or c04 ViT-S low-bit, both GPU-scale.

## 4. Vote
1. **One quantizer harness, no training.** Compare entropy-coded RTN, fixed-rate GPTQ, Huffman-GPTQ, and WaterSIC (each ± rotation) at 2.0/2.5/3.0 bpw. Use real rANS bytes and non-block parameters at 6 bits in every arm. This merges c01 E0/E1, c07 E1, c08 E1 and my E1, and settles the "feedback vs waterfilling vs rotation" accounting.
2. **KL/Fisher cross-layer allocation** on top of the best quantizer from #1 (c10 E1, c01 E2, my E2).
3. **Equal-budget QAT:** LSQ fixed-grid (the c04 fixes, as the strong baseline) against the same run plus a rate penalty, with measured bytes on a dev split.
   - Also run, in parallel, c09's 10-minute check of MobileViT-XXS at int8/int4.

**Probability that the combined plan is ≥30% smaller at equal accuracy against the strong baseline: about 12%.** That rises to roughly 30% if a GPU-trained functional lever (depth-sharing or a bigger low-bit model) is added.
