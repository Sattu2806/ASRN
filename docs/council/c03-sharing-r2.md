# c03-sharing — Round 2: critique, revision, vote

## 1. Critique

**Strongest ideas**
1. **c02's measured Hessian/waterfilling headroom.** c02 measured 0.60 bpw over per-matrix ECSQ on our own Gram matrices, with WaterSIC (ICML'26) as the published anchor. This is the only gain estimate grounded in our model rather than in LLM folklore. Caveat: the GPTQ error-feedback part (0.39 of the 0.60) belongs to the *baseline*. Only the per-column step and waterfilling parts (≈0.2–0.3) count as new.
2. **Rate-penalised QAT at an equal, saturated budget (c04 S2, c09 S1, c02 B).** It attacks function-level slack, which is the lever theory leaves open. The fairness rules from c04 and c09 also matter: the same steps for everyone, a dev split, real rANS bytes, McNemar tests.
3. **Change-the-function checks (c04 S3: ViT-S at low bits; c09 S2: MobileViT at int8).** These are cheap sanity checks on whether weight coding is even the right lever for the owner's goal.

**Weakest / overstated**
1. **Double counting.** "Drop group scales (0.25 bpw)" appears in c01, c02, c04, c06 and c08. It is only a gain against fixed-rate g64. ECSQ never paid it, and a strong k-quant baseline pays about 0.1. Likewise, quantizing the non-block parameters (~0.5 MB) appears in six proposals. Applied to both arms it is worth **0%** relative. c01's "TCQ is 0.25–0.4 bpw over ECSQ" is too high: for a Gaussian at 2 bits, ECSQ gives D ≈ 0.089 and TCQ 0.069, which is ≈1.1 dB ≈ 0.18 bpw. TCQ and entropy coding are also substitutes, not stackable.
2. **Rotation as a rate saver for ECSQ, including my own S1.** c08 measured 3.550 vs 3.569 bpw at equal step size: zero gain. Rotation only helps fixed-rate codes and GPTQ robustness.
3. **Cross-layer weight sharing and delta coding (my S3, c05 S2 as a post-hoc fit).** c05's probe found W_{i+1} ≈ diag(a)·W_i·diag(b) has relative error 0.99, i.e. R² ≈ 0.02. c10 showed permutation freedom is worth only 0.02 bpw, so alignment cannot rescue it. c05's "−40% vs int4 QAT" for MiniViT-style tying is against the weak baseline. It also ignores that a tied weight sums the Hessians of its g uses, so it needs more bits. MIRACLE (c10 S3) is unproven on transformers and costs too much compute here.

## 2. Revision
- I kill S3 (delta coding). c05's data answers it.
- I demote S1 (shared rotation) to a deployment option, used only if the final format is fixed-rate (trellis/E8 for RAM and decode speed, c06/c08).
- My surviving contribution is narrow. It is a **sharing role inside WaterSIC/RD-QAT**: per-column steps and per-column entropy tables create side information that c09 rightly says must be counted. One parametric (Laplace/GG) prior per *role*, shared across the 12 blocks, with per-column scale only, keeps the table cost at about 0.01 bpw instead of the 0.05–0.1 that per-column histograms would cost. That is small but real.
- **Function-level sharing** (recursive/tied ViT plus per-layer LoRA/scales, as in Relaxed Recursive Transformers, ICLR'25) stays as a **GPU-scale** bet for the future generator only. The control must be an *equal-parameter unshared smaller model* trained with the same budget.

## 3. Combined plan and arithmetic
**Strong baseline:** GPTQ act-order, 3-bit, k-quant scales (≈3.1 bpw), non-block parameters at 6 bit (≈0.30 MB), the same saturated KD budget. That gives ≈2.06 + 0.30 = **2.36 MB at accuracy A**. Entropy-coded GPTQ / QTIP are within about 0.1–0.2 bpw of this.

Stackable increments, in block bpw at equal accuracy (non-overlapping by construction):
| component | saving | status |
|---|---|---|
| entropy coding of GPTQ symbols vs fixed-rate | 0.15–0.35 | established (Huffman-GPTQ, QTIP-level) |
| WaterSIC per-column step and in-matrix waterfilling | 0.15–0.3 | ICML'26, new on ViTs |
| cross-layer KL-sensitivity allocation, combined with RD-QAT (overlapping, so counted jointly) | 0.2–0.45 | hypothesis |
| role-shared priors (side-info saving) | 0.03–0.08 | my sharing contribution |
| gauge canonicalisation (c10, 5.6% of weights) | 0–0.1 | risky (conditioning) |
| **total** | **0.5–1.2 bpw** | |

The block weights go from 3.1 to 1.9–2.6 bpw. Whole model: 0.33–0.80 MB saved out of 2.36 MB, i.e. **14–34%**, with a central estimate of about 22%. Against QTIP / EC-GPTQ, drop the first row: **8–26%**. The only novel part is the combination (SIC + KL-waterfilling + RD-QAT + shared priors) on a tiny ViT. Every individual component is published.

## 4. Vote
1. **E-SIC:** GPTQ fixed-rate 3/2.5-bit vs EC-GPTQ vs WaterSIC with role-shared Laplace priors, at 2.5/3.0 bpw. Real rANS bytes, non-block parameters quantized in both arms, 2k dev subset. This is the decisive test of rows 1–2 and 4.
2. **E-alloc:** layer-wise noise-injection ΔKL sensitivity → per-layer c_l, run on E-SIC's best setting. This tests row 3a.
3. **E-RDQAT:** 374-step QAT with and without the λ·rate term, at equal steps, measured in real coded bytes. Go if it is ≥10% smaller at equal dev accuracy. A side check costing ~10 min: MobileViT-XXS at int8/int4 (c09 S2).

**P(≥30% smaller at equal accuracy vs the strong, equally-trained baseline) ≈ 12%.** Against QTIP/EC-GPTQ it is ≈7%.
