# c04-training — Round 2: critique, revision, vote

## 1. Critique

**Strongest ideas**
- **c02's measured WaterSIC budget.** The per-role table is computed from our own Gram matrices with a stated formula, and its bound is proven. It is the only quantitative estimate of headroom on our testbed.
- **c09's protocol.** Two accuracy targets (0.618 / 0.598), a dev split instead of tuning on V2, real encode→decode bytes, an equal and saturated training budget, and McNemar tests. Without this, every other number is uninterpretable.
- **c08's and c05's negative measurements.**
  - c08: rotation leaves the entropy-coded rate unchanged at equal step (3.550 vs 3.569 bits). So rotation helps only fixed-rate or grouped coders.
  - c05: adjacent-layer tying error is ≈0.99, so weight sharing has to be re-learned rather than fitted.
- **Rate-penalized QAT** reached consensus: c02-B, c09-S1 and my own S2.

**Weakest ideas, and claims I think are wrong or double-counted**
- **c01 overstates TCQ.** It claims 0.25–0.4 bit gain over ECSQ. ECSQ is already ≤0.254 bit from the rate–distortion bound (c02, c08, c09 agree), and at 2 bits Gaussian ECSQ distortion is about 0.085–0.09 vs about 0.07 for TCQ, which is about 0.15 bit. On top of that, c01 adds the group-scale saving separately.
- **The 0.25 bpw group-scale saving is claimed by c01, c02, c06, c08 and c10.** It can be counted once. Against a k-quant-style baseline it is only about 0.1–0.15.
- **c02's "0.60 bpw" is measured against per-matrix ECSQ.** 0.39 of it is GPTQ error feedback, which is established, so the gain over a strong baseline is about 0.2 plus cross-layer allocation.
- **Non-block 0.82 MB (everyone):** compress it on both sides. It is not a gain.
- **Missing everywhere: PTQ gains are not additive with long QAT.** Error feedback, Hessian rounding and clipping are mostly initialisation advantages, and they shrink once both arms are trained to saturation (the QAT literature shows LSQ ≈ PTQ+tuning at ≥3 bits). Only *format* gains survive training: entropy coding, fractional and sensitivity-based rate allocation, scale overhead, and gauge removal. PTQ-only estimates (c01, c02, c07, c08) will therefore shrink against an equally-trained baseline.
- **Weak strategies:**
  - c05-S2 / MiniViT tying and c07-S3 MLP-channel pruning: finding 1 plus the 0.99 probe, with 12k images.
  - c10-S3 MIRACLE: unproven on transformers, compute-heavy, and largely subsumed by rate-penalized QAT.
  - c03-S1 rotation for ECSQ: refuted by c08's measurement.

## 2. Revision
- **Demote my S3 (ternary ViT-S).** It costs 4× compute and decode time, which works against the CPU goal. c09-S2 (MobileViT-XXS at int8/int4, 10 min) tests "change the function" much more cheaply. ViT-S stays GPU-only and optional.
- **Promote S2 (rate-penalized QAT)** and initialise it from WaterSIC (c02-A), so allocation and training compose.
- **Insist that the baseline be a saturated LSQ/GPTQ-init QAT.** That means k-quant scales, non-block weights at 6–8 bits, and a budget curve.

## 3. Combined plan and arithmetic

**Strong baseline (B):** GPTQ-init plus LSQ QAT, fixed-rate with k-quant scales and HAWQ-style integer mixed precision, at an equal saturated budget. I assume B needs about 3.0 bpw of block weights at a2.

| component (over B, after equal training) | bpw saved | status |
|---|---|---|
| per-column steps, no group scales | 0.10–0.15 | established |
| entropy coding of trained integers vs fixed-rate | 0.25–0.35 | established (DeepCABAC) |
| fractional water-filled allocation beyond integer mixed precision | 0.10–0.20 | WaterSIC'26, new for ViTs |
| rate penalty during QAT (weights move to cheap symbols) | 0.10–0.30 | hypothesis; Oktay'20 / ECQ |
| canonical QK/VO gauge (c10) | 0.05–0.15 | exact 5.6%; conditioning risk |
| TCQ/lattice | ~0 extra | does not stack with entropy coding |

- **Total:** 0.6–1.15 bpw, i.e. 20–38% of block bits, central estimate about 0.85 (28%).
- **Whole model:** with non-block at about 0.25 MB on both sides, B ≈ 1.99 + 0.25 = 2.24 MB and ours ≈ 1.43 + 0.25 = 1.68 MB, which is **about 25% smaller (range 17–34%)**.
- **What is new:** jointly training a water-filled, entropy-coded representation with a rate penalty, evaluated against a saturated QAT baseline. Every component is published on its own, so it is incremental, not a new paradigm.

## 4. Vote (CPU)
1. **Strong-baseline battery + budget curve.** Run MSE-clip/GPTQ-init LSQ int3/int2 at 2 vs 6 epochs, with non-block weights at int8. This defines B and measures how much of the PTQ gain survives training.
2. **WaterSIC vs GPTQ+entropy coding vs ECSQ** (c02-E1), no training, measuring real coded bytes. This is the cheap test of allocation headroom over GPTQ.
3. **Rate-penalized QAT vs fixed-step QAT then entropy-coded,** equal steps, same init, 3 λ values. Go if ≥15% smaller at matched dev accuracy.

**Free side check:** MobileViT-XXS at int8 (c09).

**P(combined plan ≥30% smaller at equal accuracy vs strong, equally-trained baseline) ≈ 0.2.**
