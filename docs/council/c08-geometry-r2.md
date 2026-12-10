# c08-geometry — Round 2: critique, revision, vote

## 1. Critique

### Strongest ideas

**c02 WaterSIC / per-column steps with error feedback.** This is the only gain estimate *measured on our model*: 0.60 bpw over per-matrix ECSQ, of which GPTQ feedback is 0.39. It also has a proven bound of 0.255 bit to the limit for any Σ, and it needs no rotation or group scales. It supersedes my S1.
- Caveat: the high-rate formulas overstate gains near 2.5 bpw.

**c04 recipe diagnosis.** The absmax step and the wasted negative grid level explain most of RTN-3's 0.18. So no claim may be made against RTN-3 or 2-epoch int4.
- c04-S3 (bigger ViT-S at ~1.2 bpw, the ParetoQ thesis) is the one idea that can move the *function* rather than the code. It needs the GPU.

**c09 success definition**, together with **c06/c09 accounting**:
- measured rANS bytes;
- targets a1/a2;
- a dev split;
- non-block parameters quantized in *both* arms.

**c10 attention gauge** (GL(64) on QKᵀ and VOᵀ). It is exact, 5.6% of block weights, and orthogonal to every other lever. It is small but genuinely additive.

### Weakest ideas and wrong numbers

**c03-S1, "rotation is worth 0.3–0.7 bit".** This contradicts my measurement:
- weight kurtosis is already 3.1–4 in most blocks;
- at equal step (equal MSE), ECSQ rate is 3.550 bpw unrotated vs 3.569 rotated.

Rotation will rescue *absmax RTN* (max/rms drops from 6–16 to about 4.5), but MSE-optimal clipping does the same. That improves a straw man, not the frontier. c05's E1 forecast (+3–8 points from rotation + ECSQ) is wrong for the same reason.

**c01-S1, "TCQ is worth 0.25–0.4 bit over our ECSQ, plus 0.25 for scales".**
- TCQ and entropy coding are *alternatives*. Over ECSQ only granular gain remains, ≤0.17 bit (c02 agrees).
- The 0.25 bit/weight for scales is counted by c01, c02, c04, c06, c08 and c10. Against a strong baseline that uses k-quant two-level scales (about 0.08 bpw), the true saving is about 0.15 bpw, and it counts once.

**c05-S2 (MiniViT tying) and c07-S3 (MLP channel pruning).**
- c05's own probe gives about 0.99 relative error between layers.
- Finding 1 shows there is no structural slack.
- MiniViT used full ImageNet; we have 374 steps.

These have a low prior here.

**c10-S3 (MIRACLE).** Its theoretical target is right, but no transformer evidence exists and training is costly. It should come last.

### Overlaps (not additive)

| lever | appears in |
|---|---|
| GPTQ/SIC error feedback | c01, c02, c07, c08, c10 |
| sensitivity allocation | c01-S2, c02-E2, c03-S2, c10-S1, c04-S2 |
| RD-penalised QAT | c02-B, c04-S2, c09-S1 |

RD-penalised QAT largely *is* learned allocation, so its extra gain over water-filling is only the weight movement.

## 2. Revision

- **Lattice/E8 and TCQ:** dropped as *size* levers. The ceiling is ≤0.1–0.17 bpw over ECSQ, and the D4 result already lost to Z. TCQ survives only as an optional *fixed-rate deployment* format (c06-S3) once the entropy-coded design is settled.
- **Rotation:** demoted to a single ablation arm inside the WaterSIC experiment. That arm tests whether rotating the input-side Hessian helps SIC on block-0 proj/fc2 (kurtosis 8).
- **SpinQuant-style learned R1:** low priority.
- **New geometric contribution I back:** c10's gauge canonicalisation. The QR form must be checked for conditioning, so I take half credit, about 3%.

## 3. Combined plan and arithmetic

**Strong baseline:** GPTQ + Huffman/rANS, per-matrix step, k-quant scales, equal-budget LSQ QAT. Non-block parameters at 6–8 bit (about 0.25 MB) in both arms. Its effective rate at accuracy a2 is about 2.9 bpw.

Stack, with no double counting:

| component | saving |
|---|---|
| per-column steps + SIC replacing GPTQ (c02's 0.21 + part of the feedback gap; GPTQ's own 0.39 is already in the baseline) | ≈0.25 |
| drop residual scales | 0.10 |
| cross-layer KL water-filling | 0.15 |
| gauge canonicalisation | 0.08 |
| RD-QAT weight movement beyond allocation | 0.15 |
| **total** | **≈0.75 bpw** |

- **Block weights:** 2.9 → 2.15 bpw, i.e. −26%.
- **Whole model:** (1.43 + 0.25) / (1.93 + 0.25) MB = −23%.
- With optimistic values for every term (1.0 bpw), the result is about −31%.

**Established vs novel:**
- **Established:** GPTQ, entropy coding, LSQ, water-filling, non-block quantization.
- **Moderately novel:** WaterSIC on ViTs, combined with KL-based cross-layer allocation and RD-QAT.
- **Novel:** gauge canonicalisation combined with low-bit entropy coding.

## 4. Vote

1. **E-WS:** the strong baseline vs GPTQ+rANS vs WaterSIC (plus a rotation arm) at 2.5 and 3.0 bpw, with real coded bytes and non-block parameters at 6–8 bit in both arms. No training, CPU, under 1 h.
2. **E-KL:** per-layer KL sensitivity (noise injection) and cross-layer water-filling on top of the winner of E-WS.
3. **E-QAT:** equal-budget LSQ QAT, fixed-step vs rate-penalised (3 λ values), applied to both the baseline and the winner. This decides whether the gains survive training.
   - GPU follow-up: ViT-S at about 1.2 bpw.

**Probability that the combined plan reaches ≥30% smaller at equal accuracy:**
- vs a strong, equally trained baseline: **15%**;
- vs fixed-rate GPTQ+QAT without entropy coding: about 50%.
