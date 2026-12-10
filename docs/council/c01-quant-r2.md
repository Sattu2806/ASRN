# c01-quant — Round 2: critique, revision, vote

## 1. Critique

**Strongest ideas**
- **c02's measured decomposition.** Using our own Gram matrices, c02 estimates about 0.60 bpw saved over per-matrix ECSQ: 0.21 from a per-column step, 0.39 from GPTQ feedback and 0.18 from waterfilling. WaterSIC's 10–15% over QTIP on Llama-3.2-1B is the only published "beyond SOTA" anchor any of us found. Rate allocation is where the room is.
- **c08's measurement that rotation does not lower the entropy-coded rate.** At equal MSE it costs 3.550 bpw unrotated and 3.569 rotated, and D4 lost to Z. This refutes part of my own Round 1.
- **c04's recipe bugs and c09's protocol.**
  - c04 found that scales are absmax-recomputed and that one grid level is wasted. So the int3 row (0.178) is a broken baseline, not a real data point.
  - c09 asks for a dev split, two accuracy targets, bit-exact coded bytes and paired statistics.
  - c09's 10-minute MobileViT-XXS check may matter most for the owner's real goal.

**Weakest ideas**
- **c05 S2 (MiniViT tying) and c04 S3 (ViT-S ternary).**
  - c05's own probe shows 0.99 relative error between adjacent blocks, so tied weights must be re-learned with full-ImageNet, GPU-scale compute.
  - c04 S3 compares a larger model trained harder against an under-trained baseline.
  - Neither can be tested fairly on our CPU budget.
- **c10 S3 (MIRACLE coding).** It is unproven on transformers and needs heavy variational training. Its "+0.25 bit space-filling" is the same headroom that TCQ, lattices and E8 claim, so it must not be added on top of them.
- **c07 S3 (MLP channel pruning).** Finding 1 already says ViT-Tiny has no structural slack.

**Double counting to avoid**
- **Non-block compression.** c02-C, c03, c06-S1, c10 and I each claim 15–20%. It applies to both arms, so it contributes 0% to the relative claim.
- **Dropping group scales (0.125–0.25 bpw).** Counted by me, c02, c04, c06 and c08.
  - It is also partly implied by the per-column step.
- **c04 S2's "15–30%".** It re-counts entropy coding, scale removal and allocation, which overlaps c02's 0.60.
- **The 0.39 GPTQ term.** It is a gain over ECSQ, but zero against a GPTQ baseline.
- **Space-filling (≤0.17–0.25 bpw).** Claimed separately by TCQ (me), E8/Leech (c08) and MIRACLE (c10). Count it once.

## 2. Revision

- **My TCQ claim was wrong.** I credited TCQ with 0.25–0.4 bpw over ECSQ by comparing it to fixed-rate scalar quantization. Over ECSQ it is ≤0.17 bpw.
- **Incoherence helps only indirectly.** It makes error feedback robust and removes scales. It does not reduce the entropy-coded rate.
- **TCQ is demoted** from size lever to deployment format: fixed rate, so RAM equals file size and decode is fast.
- **New main bet:** WaterSIC-style entropy-coded SIC with per-column steps, then KL-sensitivity cross-layer allocation, then rate-penalized KD.
  - Keep rotation only if c08-E1 shows it helps GPTQ.

## 3. Combined plan and arithmetic

**Baselines.** Non-block parameters at int8 (0.41 MB) in both arms; same KD in every arm.
- **B1:** GPTQ, 3-bit, g128, fixed rate (3.125 bpw). Block weights 2.07 MB, whole model 2.48 MB.
- **B2:** strongest established method, i.e. entropy-coded GPTQ or QTIP. About 0.35 bpw better than B1, so 2.24 MB.

**Savings against B1, in bpw at equal accuracy (high-rate estimates):**

| component | saving (bpw) |
|---|---|
| entropy coding | 0.30 |
| no group scales | 0.12 |
| per-column step + waterfilling (c02: 0.39, discounted for low rate and overlap) | 0.25 |
| cross-layer KL allocation (hypothesis) | 0.15 |
| rate-penalized KD, differential over equal-budget QAT (hypothesis) | 0.12 |
| exact attention-gauge canonicalization (c10, 5.6% of numbers) | 0.10 |
| **total** | **≈1.05** |

That takes B1's 3.125 bpw to about 2.1 bpw, or 1.39 MB of block weights plus 0.41 MB = **1.80 MB**.
- **Against B1: 27% smaller.**
- **Against B2: 20% smaller.**

**Caveat:** the allocation terms overlap one another, and the high-rate formulas overstate the gain near 2 bpw. A realistic range is 15–30% against B1 and 10–22% against B2.

**What is novel vs established**
- **Genuinely new, but modest:**
  - WaterSIC on ViTs;
  - KL-driven cross-layer waterfilling inside SIC;
  - gauge canonicalization combined with RD-QAT.
- **Established:** everything else.

## 4. Vote

1. **E-base:** fix the QAT grid and scales, then run GPTQ W2/2.5/3 in two forms, fixed-rate and entropy-coded, with non-block int8 everywhere. Use a dev split and measured bytes. This sets B1 and B2.
2. **E-WaterSIC (c02 E1, with c08-E1's rotation ablation):** SIC with per-column steps and entropy coding at 2.0–3.0 bpw, no training, compared with B1 and B2.
3. **E-alloc+RDQAT:** KL noise-injection sensitivity, then cross-layer allocation, then 374-step rate-penalized KD against equal-budget QAT of B2.
   - Side check (10 min): MobileViT-XXS at int8/int4 (c09).

**Probability that the combined plan is ≥30% smaller at equal accuracy:**
- **against B1** (GPTQ fixed-rate, same KD): about 35%;
- **against B2** (strongest established, same KD): about 10%.
