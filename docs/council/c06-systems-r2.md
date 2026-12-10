# c06-systems — Round 2: critique, revision, vote

## 1. Critique

**Strongest ideas**
- **c02 WaterSIC-ViT, measured on our own Gram matrices.** It is the only gain estimate computed on our model: 0.60 bpw over per-matrix ECSQ. It is also honest that high-rate formulas overstate the gain near 2 bpw.
- **c08's measurement that rotation does not lower the entropy-coded rate** (3.550 vs 3.569 bpw at equal step). This takes the rotation gains that c03 S1 (0.3–0.7 bit) and c05 E1 (+3–8 pts) proposed off the table. Rotation still helps in two places: it lets fixed-rate formats drop group scales, and it makes trellis codes applicable.
- **c09's protocol and c09 S2.** The protocol: a dev split, two accuracy targets, measured on-disk bytes, and an equal training budget. S2 checks MobileViT-XXS/MobileNetV3 at int8/int4. For the owner's real goal (a small model on CPU), S2 could make the whole weight-coding exercise moot.
- **c04's bug list.** absmax scales and a wasted grid level explain RTN-3's 0.178. The strong baseline must have these fixed.

**Weakest ideas and wrong numbers**
- **c01 "30–40% realistic vs GPTQ".** The 38% figure is QTIP-2 vs GPTQ-3.25 on a 7B LLM, after fine-tuning. c01 also claims 0.25–0.4 bit from TCQ over ECSQ. Its own numbers (ECSQ 0.095 vs TCQ ≈0.072 at 2 bits, about 1.2 dB) give ≈0.2 bit, and c02/c08/c09 bound it at ≤0.17–0.25. With entropy coding already in place, TCQ adds roughly 0.
- **c10 S3 (MIRACLE).** The decoded weights are continuous Gaussian samples, so the execution format is fp16 and RAM grows about 4× over int4. That is a systems failure even if the file shrinks. It is also untested beyond VGG, and needs posterior training in 374 steps.
- **c04 S3 (ViT-S ternary) and c05 S2 (tied MiniViT).**
  - ViT-S ternary: about 4× FLOPs and latency, and a packed RAM of about 5.3 MB vs 2.8 MB.
  - Tied MiniViT: c05's own probe shows 0.99 relative error between adjacent layers, so the shared weights must be learned from scratch on 12k images.
  - Both are judged against baselines with less training.

**Double counting**
- **Non-block compression** (raised by 8 members): about 0.5 MB, but it goes into both arms, so the relative gain is 0.
- **Group-scale removal** (5 members): 0.25 bpw against g64 fp16 scales, but only about 0.1 bpw against k-quant super-block scales.
- **GPTQ error feedback** (c02 0.39 bpw, c07, c08, c10): this is the baseline, so 0.
- **Sensitivity allocation** (5 members): counted once. It overlaps with WaterSIC's per-column steps.

## 2. Revision

- **I drop my S3** (E8 vector code as a size lever). It is worth ≤0.1 bit over ECSQ.
- **Systems correction to my own S2.** ECSQ at about 2.3 bpw entropy uses roughly 9–15 levels. Decoding it to a fixed-rate format therefore means **4-bit packed in RAM, more than a 3-bit fixed-rate baseline**. So "entropy-coded storage" wins on file size only. Matching RAM needs per-layer streaming decode on every forward pass. I estimate that at about 5–10 ms per pass for ViT-T (needs E2 to confirm); it is fine for a classifier but costly over 20–50 diffusion steps on a 100M+ model.
- Every claim must therefore report file size and peak RAM separately.

## 3. Combined plan and arithmetic

**Strong baseline:** GPTQ (act-order), learned clipping, symmetric grid, super-block scales, fixed 3-bit (≈3.1 bpw), non-block at int6 (≈0.31 MB), same QAT.
Size: 5.31M × 3.1 / 8 = 2.06 MB + 0.31 MB = **2.37 MB**.

**Ours:** the same non-block params, the same QAT budget, then these block-bit savings on top:

| component | saving (bpw) |
|---|---|
| entropy coding vs fixed-rate (Gaussian theory ~0.4, finding 9) | 0.30–0.40 |
| WaterSIC per-column steps + cross-layer waterfilling beyond GPTQ (c02's 0.39, discounted for low rate) | 0.20–0.30 |
| per-row scales instead of super-block scales | ~0.08 |
| rate-penalised QAT vs equal-budget plain QAT (hypothesis) | 0.10–0.30 |
| canonical attention gauge (c10; conditioning risk) | 0–0.10 |
| lattice/TCQ | 0 (overlaps entropy coding) |
| **total, before overlap** | **0.7–1.2** |

After allowing for overlap, block bits go from 3.1 to about 2.0–2.4 bpw:
- 1.33–1.59 MB of blocks + 0.31 MB non-block = 1.64–1.90 MB.
- That is **20–31% smaller file, best guess ~23%**. RAM ≈ equal to the baseline, or worse without streaming decode.

**Novelty:** every component is established (WaterSIC 2026, Oktay et al. 2020/ECQ, rANS). The combination applied to ViT, and an honest storage/execution split, is new-ish but not a new method.

## 4. Vote

1. **Strong-baseline harness.** GPTQ fixed-rate 2.5/3/4-bit with the c04 fixes, super-block scales, non-block int6, same QAT. Measure on-disk bytes, peak RSS and latency. Nothing can be claimed without it.
2. **c02 E1, WaterSIC-ViT with a real rANS round-trip.** At 2.3/2.6/3.0 bpw against #1 at equal dev accuracy, logging decode time and peak RSS with per-layer decode.
3. **c09 S2, efficient architectures.** MobileViT-XXS/MobileNetV3 at int8/int4 on V2, about 10 min each. It might beat every compressed ViT-T on size, RAM and latency at once.

(Next would be rate-penalised QAT; c02 E3 / c09 S1.)

**P(combined plan ≥30% smaller file at equal accuracy vs the strong baseline): ~15%.** P(≥30% on peak RAM as well): ~5%.
