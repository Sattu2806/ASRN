# c09-skeptic — Round 1: what "30–50% better" must mean, and whether it is reachable

## 1. Falsifiable success definition

**Metric.** For accuracy target a, let S_X(a) = smallest *whole-model* size (all bytes needed to rebuild the
weights: codes, scales, codebooks, indices, entropy-coder tables/headers, non-block params) at which method X
reaches V2 top-1 ≥ a. **Success:** S_new(a) ≤ 0.70·min_B S_B(a) (≤0.50 for the strong claim) at **two**
targets: a1 = fp − 1 pt (0.618, "near-lossless") and a2 = fp − 3 pt (0.598). Report full accuracy-vs-size
curves (≥4 points per method, 1.5–5 bits/weight), plus block-only bits/weight, so that a reader can tell
whether the gain is in the block weights or in bookkeeping.

**Baseline set B (all at the same budget):**
- RTN g64/g128 (present); GPTQ (Frantar et al., ICLR 2023) with act-order; AWQ-style scaling (Lin et al., MLSys 2024).
- Entropy-coded uniform scalar quant with **per-layer bit/step allocation** (Hessian- or KL-sensitivity-based).
  Results already show it is the strongest cheap baseline (0.54 vs 0.18 at ~3 bits).
- QAT with learned step size (LSQ, Esser et al., ICLR 2020; ViT variants Q-ViT, NeurIPS 2022; OFQ, ICML 2023) at
  2/3/4 bits, **with and without entropy coding**.
- Optional VQ baseline (AQLM, ICML 2024 / QuIP#, ICML 2024) if a port is cheap.
- **Architecture baseline:** an efficient small model (e.g. timm MobileViT-XXS / MobileNetV3) at int8/int4.
  The owner wants a small on-device model, not "compressed ViT-Tiny" for its own sake.

**Budget fairness.** Every method gets the same distillation steps, data and lr sweep (≥3 lrs). If the new
method gets 20 epochs, so does every QAT baseline. Report wall-clock and peak RAM too.

**Statistics.** V2 n=10k has SE ≈ 0.5 pt per model. Use paired McNemar / paired bootstrap between models,
and ≥3 seeds for any trained result. The 2k-subset numbers (±~2 pt at 95%) cannot back a claim.

### Weaknesses in the current protocol
1. **Test-set reuse.** V2 is the only score and drives every decision, so selection overfits over dozens of
   variants. Make a dev split (e.g. 10k ImageNet-1k val images, or held-out KL/agreement) for tuning, and touch
   V2 only for the final curves.
2. **The baseline is weak.** "int4 + 2-epoch QAT" is far from the frontier: no GPTQ, no mixed precision, no QAT
   at 3/2 bits, no entropy-coded QAT. The QAT loss "was still falling", so the baseline is under-trained.
3. **The size floor hides the difficulty.** Non-block fp16 is 0.82 MB. 30% below 3.64 MB means block weights
   must shrink 39% (to ~2.6 bpw). 50% means 64% (to ~1.5 bpw). Either everyone quantizes non-block params
   (head and patch-embed at int8 are trivial) or the claim is stated on block bpw.
4. **Entropy cost is estimated, not measured** (`lattice/entropy.py` computes ideal empirical entropy plus 16-bit
   counts). Require a real encode→decode round trip that is bit-exact, with the coded file size measured on disk.
5. **The steep part of the curve inflates ratios.** Near 3 bits, accuracy moves ~40 pt per bit, so a size ratio
   "at equal accuracy" in that region says little. That is why the targets a1/a2 sit in the useful regime.
6. Calibration covers only 100 classes, which handicaps data-dependent methods (GPTQ, low-rank) more than RTN.
   Acceptable if applied equally, but note it.

## 2. Where 30–50% is and is not available (literature)
- **Over fp32 or naive RTN it is easy.** Deep Compression (Han et al., ICLR 2016) reached 35–49× over fp32 on
  over-parameterized AlexNet/VGG. Over RTN-3, entropy coding alone already gives a large gain here.
- **Over a good quantizer, at fixed distortion, it is close to impossible.** For a memoryless source, uniform scalar
  quantization plus entropy coding sits within 1.53 dB ≈ 0.254 bit/weight of the rate-distortion bound at high
  rate (Gish & Pierce, 1968). At 3 bpw that caps the gain at about 8%. E8/lattice granular gain recovers only
  ~0.65 dB of that (~0.1 bit), so lattice VQ (item 8) can win **≤3–5%**. Findings 6–7 (no spatial or context
  redundancy) rule out "free" structural redundancy.
- **The only levers that can exceed ~10%:** (a) the *distortion measure*: weighting errors by sensitivity
  (GPTQ/Hessian, mixed precision, pruning as zero-rate allocation); (b) *changing the weights* so they become
  compressible (QAT, rate-penalized training, e.g. Oktay et al., ICLR 2020 "entropy penalized reparameterization";
  PV-Tuning, NeurIPS 2024 showed fine-tuning dominates at ~2 bits); (c) *changing the function*: a smaller or
  better architecture.
- **Among strong methods, gains are small.** In LLMs, QTIP (NeurIPS 2024) vs QuIP# vs AQLM differ by perplexity
  margins that are modest at 3–4 bits. Big relative gains appear only at ~2 bits, and there the gap to fp is large.
  Nobody reports 30–50% fewer bits at matched near-lossless quality over GPTQ-class + fine-tuning.
- **Is ViT-Tiny the right testbed?** It is fast, CPU-friendly and honest (small models carry little redundancy,
  which is the *hard* case). It is not representative of the goal. Diffusion models have different baselines:
  SVDQuant (ICLR 2025), Q-Diffusion (ICCV 2023), BitsFusion (NeurIPS 2024, ~2-bit SD-1.5 UNet), and different
  metrics (FID/CLIP). Keep ViT-Tiny for iteration, but validate any winner early on a small DiT or UNet.
  Entropy coding also conflicts with decode speed and RAM: each layer must be decoded to int before matmul.

## 3. Strategy suggestions
**S1: Rate-aware QAT (entropy-penalized distillation).** Train with loss = KL + λ·(differentiable entropy estimate
of quantized weights), using learned per-layer steps. This exploits the one lever that worked here (entropy
coding) and lever (b) above.
*Cheapest decisive test:* 374 steps each, starting from entropy-coded SQ at ~3 bpw. Arms: (i) QAT at a fixed step
then entropy-code, vs (ii) QAT + rate penalty, swept over 3 λ values. Compare measured coded size at matched dev
accuracy. Continue only if (ii) is ≥15% smaller than (i) at the same accuracy.

**S2: Check whether weight compression is the right lever at all.** Evaluate stock efficient models at int8/int4 on
V2: timm MobileViT-XXS (~1.3M params, so ~1.3 MB at int8), MobileNetV3, EfficientFormer. This takes about 10
minutes of CPU per model. If one of them matches compressed ViT-Tiny accuracy at a smaller size, the owner's real
goal (a tiny on-device model) is better served by distill-into-small-architecture + int8/int4, as in BK-SDM
(ECCV 2024) and SnapFusion (NeurIPS 2023) for diffusion.

## 4. Verdict
- **30–50% better than RTN int4 / 2-epoch QAT:** likely, using *known* tools (entropy coding + mixed precision +
  longer QAT). That is not a new-method claim.
- **30–50% better than a properly tuned strong baseline (GPTQ/sensitivity allocation + equal-budget QAT + entropy
  coding) at near-lossless accuracy:** I estimate under 10–15% probability. A realistic ceiling is 10–20%,
  mostly from rate-aware training.
- **The ASRN low-rank/shared-basis path:** the evidence (rank reduction is devastating; 4-bit coefficients are worse
  than 4-bit weights) argues for dropping it as the main line.
- Any headline must state the baseline, the budget, the accuracy target and the measured on-disk bytes, or it is
  not falsifiable.
