# c10-wildcard — Round 2

## 1. Critique

**Strongest ideas**
1. **c02's measured WaterSIC decomposition** (0.21 per-column step + 0.39 GPTQ feedback + 0.18 waterfilling = 0.60 bpw over per-matrix ECSQ). It is the only gain estimate measured on our own Gram matrices, so it is the best map we have. Caveat: the 0.39 from GPTQ belongs to the *baseline*. The novel part is about 0.2–0.35 bpw, and that is under the high-rate assumption with layer-MSE as the target.
2. **c08's measurement that rotation does not lower the entropy-coded rate** (3.550 vs 3.569 bpw at equal step). Our weights are already close to Gaussian (kurtosis 3–4). Incoherence therefore only buys three things: dropping group scales, more robust feedback, and making fixed-rate trellis codes usable. This invalidates c03 S1 (0.3–0.7 bit from rotation), c05 E1 (+3–8 pts) and the incoherence half of my own S2.
3. **c09's protocol and c04's recipe bugs.**
   - c09: a dev split, real round-trip bytes on disk, two accuracy targets (a1/a2), and equal budgets for every arm.
   - c04: the absmax-every-step scales and the wasted grid level mean the int3 numbers mostly measure a broken quantizer. This has to be fixed before any comparison means anything.
   - c09 S2 (check MobileViT-XXS at int8 first) is the cheapest reality check on the owner's real goal.

**Weakest ideas, and claims I think are wrong**
- **c01 S1's "0.25–0.4 bit TCQ gain over ECSQ".** For a Gaussian at 2 bits, ECSQ distortion ≈ (πe/6)·2^(−2R) = 0.089, against 0.069 for TCQ. That is 0.18 bit, and less still against ECSQ with entropy-coded trellis. The space-filling ceiling is 0.254 bit, so 0.4 is impossible.
- **Double counting in several gain estimates.**
  - The "group scale removal, 0.25 bpw" saving appears in c01, c02, c04, c06 and c08.
  - The non-block saving (0.5–0.6 MB) appears in c02, c03, c06 and c07.
  - c04 S2's 15–30% includes entropy coding (10–13%) and scale removal (8%). Both are in any strong baseline (c09's baseline already includes entropy-coded SQ with allocation), so the true margin is the residual, perhaps 5–15%.
- **Cross-layer tying and sharing as post-hoc compression: dead.** This covers c03 S3, c05 S2 at our budget, and ASRN. c05's probe found 0.99 relative error between adjacent layers, i.e. R² ≈ 0.02, which is worth ≈0.01 bit. MiniViT needed full-ImageNet training.
- **c07 S3 (structured MLP pruning).** Finding 1 shows ViT-Tiny has no spare rank or width. c07's own literature (Kuzmin '23) favours quantization.

## 2. Revision

- **Drop permutation bits-back** (0.3%, as I said in Round 1).
- **Downgrade MIRACLE (my S3).** Its practical form is the rate-penalized QAT of c02-B, c04-S2 and c09-S1. Its claimed 0.25-bit space-filling gain overlaps with trellis coding.
- **Keep two things:**
  1. Exact attention-gauge canonicalization. This is about 5.6% of block weights; it is an exact, novel add-on, but only if conditioning survives quantization.
  2. Rate-penalized QAT as the place where sensitivity allocation is learned rather than computed.
- My headline number does not change.

## 3. Combined plan

**Strong baseline.** GPTQ with per-row scales, entropy coding and per-layer allocation, plus LSQ-QAT with the same budget. Non-block weights at 6 bits in every arm. I assume this needs about 2.6 bpw at a2.

**Stacked gains, discounted for overlap:**

| component | saving | status |
|---|---|---|
| per-column waterfilling (WaterSIC) over GPTQ | 0.20 bpw | established, 2026 |
| entropy-coded TCQ | 0.12 bpw | established |
| attention gauge | 0.12 bpw (5.6% of 2.2) | novel-ish (rotational bits-back, NeurIPS'24) |
| RD-QAT, net of overlap with waterfilling | 0.15–0.25 bpw | known, untested on ViT |
| **total** | **≈0.6–0.7 bpw** | |

That takes block weights from 2.6 to about 1.95 bpw, a 25% cut. Whole model: baseline 1.72 + 0.25 = 1.97 MB, ours 1.29 + 0.25 = 1.54 MB, i.e. **about 22% smaller**.

Almost all of it is established technique. The only novel piece is the gauge canonicalization (plus the combination itself). Beyond weight coding, the only lever with more headroom is c04 S3, a bigger model at a lower bit-width. That needs the GPU and is a function-level change.

## 4. Vote

1. **Strong-baseline harness plus WaterSIC.** Fixed GPTQ-3 g128, GPTQ+ECSQ and WaterSIC with KL-sensitivity allocation, run at 2.3, 2.6 and 3.0 bpw, with real bytes and non-block at 6 bits everywhere (c01 E0, c02 E1/E2, c06 E1). This decides how big the real margin is.
2. **Fixed QAT recipe, then RD-QAT against fixed-step QAT at equal steps** (c04 E0/E1, c09 S1). Go only if RD-QAT is ≥15% smaller.
3. **MobileViT-XXS / MobileNetV3 at int8/int4 on V2** (c09 S2, about 10 minutes). Then the attention-gauge canonical form, scored on H-weighted MSE under 3-bit quantization.

**Probability** that the combined plan reaches ≥30% smaller at equal accuracy against the strong, equally trained baseline: **about 12%**. Against the current table it is about 85%, but that comparison is not the claim the owner wants.
