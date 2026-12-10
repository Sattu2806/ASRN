# c07-sparsity — Round 2: critique, revision, vote

## 1. Critique

**Strongest ideas**
- **c02's measured WaterSIC decomposition.** It is computed from *our* Gram matrices, not borrowed from LLM papers, so it is the best-grounded number in the council. Relative to per-matrix ECSQ (entropy-coded uniform scalar quantization), it attributes 0.21 bpw to per-column steps, 0.39 to error feedback and 0.18 to water-filling, 0.60 in total. Caveat: these are high-rate formulas on layer-output MSE, so they will overstate the gain near 2 bpw.
- **c04's recipe bugs.** The step is recomputed as absmax/qmax each pass, one grid level is wasted, and no scales are learned. These are real, and they explain RTN-3 = 0.178. Combined with c09's protocol (dev split, two accuracy targets, real rANS bytes, equal budget), this is what makes the "strong baseline" meaningful.
- **c04-S3, a bigger model at fewer bits (ParetoQ).** This is the only function-level lever that can beat a baseline which already uses entropy coding. The sparsity literature agrees: Zhu & Gupta (ICLR-W 2018) find large-sparse beats small-dense at equal non-zeros.

**Weakest ideas and wrong numbers**
- **c01's "QTIP 2-bit vs GPTQ 3.25-bit = 38%".** This is a 7B-LLM result and does not transfer to a 5.7M-parameter ViT. c01-S1 also stacks "TCQ +0.25–0.4 bpw" on top of "−0.25 for group scales" *relative to ECSQ*. Two problems:
  - ECSQ already captures the shaping gain, so TCQ adds only granular gain of ≤0.17 bpw (c02), and c08 expects 0.1–0.2.
  - ECSQ with a per-matrix step has no group scales to drop. The 0.25 bpw is saved only against an int-g64 baseline.
- **c03-S1's prediction that rotation alone lifts ECSQ to 0.57–0.60.** c08 measured that at equal MSE the ECSQ rate is unchanged by rotation (3.550 vs 3.569 bpw). Rotation helps only fixed-rate grids and GPTQ conditioning.
- **c05-S2 (MiniViT tying in 374 steps) and c10-S3 (MIRACLE).** c05's own probe gives 0.99 relative error between adjacent layers. Both ideas need a pretraining-scale budget, and MIRACLE's claimed 10–20% largely overlaps with water-filling.
- **Double counting across members.** The "drop group scales 0.25 bpw" item appears in c01, c02, c04, c06, c08 and c10 and must be counted once. Error feedback (c01/c02/c07/c08/c10) must also be counted once. Water-filling (c01-S2, c03-S2, c10-S1) and RD-QAT's automatic allocation (c02-B, c04-S2, c09-S1) overlap heavily.

## 2. Revision of my own proposal
- **My S1 is a subset of c02's WaterSIC-ViT.** I now treat "pruning as the zero symbol" (rate-distortion dead-zone rounding) as an arm inside WaterSIC. I expect it to add ≤0.05–0.1 bpw.
- **S2 (SparseGPT-joint) becomes a 10-minute control arm** in the same harness.
- **S3 (MLP channel pruning) moves down in priority.** Findings 1 and 5 make equal accuracy at 374 steps unlikely. I would revisit it only together with c04-S3, by pruning or low-bit quantizing a *larger* ViT-S down to the ViT-T byte budget. That is where sparsity research actually shows wins.

## 3. Combined plan and arithmetic
**Strong baseline:** fixed-rate GPTQ W3 g64 with a fixed grid, MSE-optimal clipping and the same QAT budget, about 3.25 bpw. Non-block parameters go to int8 in both arms, about 0.42 MB.

| component (vs that baseline) | bpw saved |
|---|---|
| entropy coding, fixed-rate → ECSQ (an established method, e.g. DeepCABAC/NNC) | 0.30–0.40 |
| no group scales; per-column step instead | 0.20–0.30 (counted once) |
| water-filling within layers and across layers by KL sensitivity | 0.15–0.35 |
| RD-QAT (entropy-penalized KD) beyond fixed-grid QAT | 0.05–0.30 |
| TCQ or dead-zone/sparsity | 0.00–0.10 |
| **total** | **0.70–1.45, central about 1.1** |

- **Central case:** blocks go from 2.16 MB to 1.43 MB, so the whole model goes from 2.58 MB to 1.85 MB. That is **28% smaller** (range 17–39%).
- **If the baseline is also entropy coded and scale-free,** only allocation and RD-QAT remain. The saving is then about 0.3–0.6 bpw, i.e. 10–20%.
- **Novelty:** almost every ingredient is established (GPTQ, ECQ, DeepCABAC, HAWQ, WaterSIC'26). The modest novelty is the integrated Hessian-SIC + KL-water-filled RD-QAT for ViTs. Only the larger-model/low-bit route (c04-S3) could plausibly exceed 30% against a fully strong baseline.

## 4. Vote
1. **Strong-baseline construction.** Fix the scale and grid bugs, run GPTQ W3/W2.5 g64, then the same KD, with non-block parameters at int8. Without this, every later ratio is meaningless.
2. **WaterSIC-ViT harness, no training, measured rANS bytes.** Arms: ECSQ → +GPTQ → +per-column step + water-filling → +dead-zone, plus a SparseGPT 30/50% control. Rates 2.5 and 3.0 bpw.
3. **Cross-layer KL allocation + RD-QAT.** 374 steps, 3 λ values, compared at matched dev accuracy against item 1 trained identically. A ViT-S low-bit run on the GPU follows if items 2–3 stall near 20%.

**P(combined plan reaches ≥30% smaller at equal accuracy):**
- vs the fixed-rate GPTQ+QAT baseline: **0.30**;
- vs a baseline that also uses entropy coding: **0.10**.
