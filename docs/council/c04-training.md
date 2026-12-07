# c04-training — Round 1 proposal (QAT / distillation)

## 1. What published QAT achieves, and what is weak in our recipe

**Published (ImageNet-1k, all W+A quantized, so harder than our weight-only setting):**
- OFQ (Liu et al., ICML 2023, Table 2). DeiT-T (FP 72.02) reaches **75.46 at W4A4, 72.72 at W3A3, 64.33 at W2A2**. LSQ baseline: 72.46 / 68.09 / 54.45. Q-ViT* (NeurIPS 2022, re-run by OFQ): 71.63 / 67.12 / 50.37. Setup: **300 epochs** of full ImageNet with KD from a *larger* teacher.
- Q-ViT (Li et al., NeurIPS 2022). DeiT-S (FP 79.9) gets 80.9 / 79.0 / 72.1 at 4/3/2 bits (LSQ: 79.6 / 77.3 / 68.0), with 300 epochs and distribution-guided attention distillation.
- ParetoQ (Liu et al., Meta, arXiv 2025). For LLMs, ternary, 2-bit and 3-bit QAT beat 4-bit on size versus accuracy. There is a "learning transition" between 2 and 3 bits: at 3 bits and above the model stays near the pretrained weights, while at 2 bits and below its representations change a lot and need much more QAT budget.
- Takeaway: with enough training, **3-bit weights on a tiny ViT cost about 0 points and 2-bit costs a few points**. That bar is the established baseline we have to beat. RTN is not.

**Problems in our recipe (training/qat.py, training/distill.py):**
1. **Scales are not learned.** The step is recomputed as absmax/qmax every forward pass. At 3 bits, absmax badly over-ranges heavy-tailed ViT weights, and this alone explains most of the RTN-3 result of 0.178. LSQ, LWC or OmniQuant-style learned clipping is standard.
2. **Wasted level in the grid.** The signed grid is [-qmax-1, qmax] with scale = absmax/qmax, so the negative end level is almost never used. At 3 bits that leaves effectively 7 levels, and at 2 bits it is close to 1.5 bits. Use a symmetric odd grid or SEQ (ParetoQ) at 2 bits or fewer.
3. **Group scale overhead.** One fp16 scale per 64 weights adds 0.25 bit/weight, which is 8% of a 3-bit budget. QAT can recover per-row scales.
4. **The budget is about 0.1% of published runs.** We train 374 steps at batch 64, against roughly 375k steps at batch 1024. Our loss was still falling. int3 and int2 have **never been QAT-trained**, so the table has no real low-bit QAT baseline.
5. **Logit-only KL with 12k images from 100 classes.** That is a sparse signal on a narrow distribution. Fixes: per-block output/feature MSE (BRECQ, EfficientQAT Block-AP), attention-map distillation (Q-ViT), mixup/cutmix teacher targets, and more unlabeled images. A 1000-class ImageNet-train subset is fair because we evaluate on V2.
6. **STE oscillation.** Weights near rounding thresholds flip back and forth, which OFQ shows hurts most at 2–3 bits. There is no freezing or annealing at the end of training.

## 2. Strategies where training is the lever

**S1: A properly trained low-bit QAT pipeline (prerequisite, and the real baseline).**
- Steps: MSE-optimal clip initialisation, then LSQ+ learned per-row (or per-group) scales, then block-wise reconstruction on calibration data (cheap on CPU), then end-to-end KD with logits plus per-block feature loss and mixup, then a short oscillation freeze at the end.
- Expected: int3 at about 0.60–0.62 and int2 at about 0.50–0.57 on V2. These are hypotheses scaled from OFQ/LSQ deltas.
- What it buys: ~2.6 MB at int4-QAT accuracy, which is ~30% smaller than our current int4. But this is the established method. It defines the bar rather than beating it.
- Compute: CPU for block-wise reconstruction (~1–2 h). For end-to-end, the GPU (12k images for 50 epochs is under 1 h on a 5080).

**S2: Rate–distortion QAT (entropy-penalised training plus entropy coding; DiffQ (TMLR 2022), Oktay et al. (ICLR 2020), ECQ (Wiedemann 2020)).**
- Mechanism: learned step per matrix or row, plus a differentiable rate term (−log₂ p(q) under a learned Laplacian or histogram prior, or DiffQ's noise proxy with per-group learned bit depth). Weights are pushed onto few, skewed symbols that rANS then codes. Sweeping λ traces the curve. Bits are allocated by sensitivity automatically, which absorbs mixed precision.
- Expected gain over fixed-width S1 at equal accuracy: **15–30%** (hypothesis). My arithmetic:
  - Entropy coding a Gaussian at 2–3 bits saves ~10–13% at equal MSE.
  - Heavy-tailed weights save more.
  - Dropping per-group scales saves 8%.
  - Learned sensitivity allocation is extra.
  - Our own no-training ECSQ at ~3.0 bits already gave 0.54 versus 0.18 for RTN-3.
- Risks: the rate proxy can disagree with the real coded size (always measure real rANS bytes). The λ schedule can collapse layers. Decoding variable-length codes at load adds a little latency, but peak RAM is unchanged if we decode one layer at a time.
- Compute: same as S1.

**S3: A bigger model at a lower bit-width with the same bytes (ParetoQ's thesis applied to ViTs).**
- Instead of ViT-T at 3–4 bits, distill a pretrained ViT-S (`augreg_in21k_ft_in1k`, ~81% IN-1k against ViT-T's ~75.5%) to ternary or 2-bit with entropy coding. ViT-S block weights are about 21M; at about 1.1–1.3 bits after entropy coding that is ~3.0–3.5 MB.
- Mechanism: excess parameters tolerate quantization better than bits tolerate pruning.
- Expected: if ViT-S ternary holds ≥0.63 on V2 at a size near int4 ViT-T, the curve shifts substantially (hypothesis). The comparison must still be against equally-trained ViT-T low-bit.
- Risks: below 2 bits the model needs heavy retraining (the ParetoQ transition), so 12k images will not be enough; plan on ImageNet-train scale. Compute and decode time are 4× ViT-T. It works against the CPU-speed goal unless we use ternary kernels.
- Compute: GPU only. Roughly 30 min/epoch on 1.28M images, so 5–10 epochs means a few hours.

## 3. Cheapest decisive experiments

- **E0 (CPU, ~10 min, no training):** MSE-optimal per-group clipping plus a symmetric grid for int3 and int2. Expect int3 to jump from 0.18 to roughly 0.45–0.52. If it does not, the quantizer and not the training is the bottleneck.
- **E1 (CPU, ~2 h):** int3 under the current 374-step recipe, compared with LSQ scales plus per-block feature MSE under the same steps. Expect +3 to +8 points from the second arm. Then on the GPU, a budget curve of 2/10/50 epochs for int4, int3 and int2 to see where it saturates.
- **E2 (GPU, ~3 h):** RD-QAT with 3 λ values against the fixed-width S1 curve, at the same steps and the same data, measured in real coded bytes. Go if size is ≥15% smaller at equal V2 top-1. Kill if it is under 8%.
- **E3 (GPU, ~1 day):** ViT-S ternary/2-bit plus entropy coding against ViT-T int3/int2 at matched MB, both with the same KD budget.

## 4. Feasibility verdict

- **Against our current table** (RTN or 2-epoch int4): 30–50% is **easy** with S1 alone. But S1 is established QAT, so it is not a win under the brief.
- **Against a properly trained low-bit QAT baseline:** training alone gives **15–30%** (S2), which is probably short of 30%.
- **Reaching 30–50%** most plausibly needs S2 + S3 combined, or S2 plus another member's representation idea (lattice/VQ) trained the same way. I put that at ~25–35% probability.
- **The main risk** is that every new idea gets only 374 steps while the baselines it is compared against were tuned for 300 epochs.
- **Rule I'd propose:** every method, baseline included, gets the same and saturated training budget before anyone claims a gain.
