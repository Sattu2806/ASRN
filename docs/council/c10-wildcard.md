# c10-wildcard — where the bits really go, and how to stop paying for them

## 1. Where the redundancy is (rough bit estimates)

ViT-Tiny blocks: per block qkv 576x192, proj 192x192, fc1 768x192, fc2 192x768 = 442k weights; 5.31M in all 12 blocks.

**Discrete symmetries are almost worthless.** log2(768!) = 6259 bits per MLP, and the MLP has 295k weights, so that is 0.021 bit/weight. Over 12 blocks it comes to 9.4 KB. The global residual-stream permutation is log2(192!) = 1184 bits. Head permutations (3! = 6) are nothing. Total: about 0.3% of a 2.8 MB model. Bits-back on permutations is elegant but not worth building. GELU is not homogeneous, so the MLP has no scale symmetry.

**Continuous attention gauges are worth about 5.6%.** Each head has W_q W_k^T invariant under GL(64), and likewise W_v W_o. A rank-64 192x192 product needs 2·192·64 − 64² = 20,480 numbers, not 24,576. That saves 4096 numbers × 2 (QK and VO) × 3 heads = 24.6k per block, or 5.6% of block weights. Prior work: He, Flamich & Hernández-Lobato, *Getting Free Bits Back from Rotational Symmetries in LLMs* (NeurIPS 2024), report 3–5% for free. So this is real but small.

**The accounting is the biggest single item, and it is not a new method.** Non-block parameters at fp16 take 0.82 MB, which is 29% of a 2.8 MB model. Most of it is head 192k + patch_embed 147k = 339k weights (0.68 MB). At 4 bits plus scales they would take about 0.18 MB, saving roughly 0.5 MB (about 18% of the whole model). Any baseline can do the same, so we should apply it to both sides. But if we leave it out, whole-model ratios will never reach 30–50%.

**Most of the remaining slack is distortion allocation, not structure.** Findings 6 and 7 (no spatial locality, no gain from context coding) say the quantized symbols are close to i.i.d. given their scale. What is left is:
- (a) **Sensitivity-weighted rate allocation (reverse water-filling).** Saving per weight = ½·log2(AM/GM) of the per-group products Fisher_i·σ_i². This is unknown for ViT-Tiny. For LLMs, WaterSIC/MIT-survey 2026 put GPTQ+rotation within about 0.1 bit of the water-filled optimum. BAQ (2025) and Radio report modest gains.
- (b) **Space-filling loss of scalar quantization:** at most 0.254 bit/weight (1.53 dB). Lattices recover part of it (E8 recovers about 0.65 dB, roughly 0.1 bit).
- (c) **Function-level slack.** Many weight settings give the same function on the data distribution. Only training (QAT or distillation) moves us to a quantization-friendly point. Finding 5 says our 2-epoch budget is far too small to show this.

## 2. Strategies

### S1. Fisher-water-filled ECSQ, with every linear layer quantized
**Mechanism.**
- Compute the diagonal Fisher of KL-to-teacher on calibration images.
- Choose a separate entropy-coded step size per output channel so the marginal ΔLoss/Δbit is equal across all channels (closed-form water-filling). Channels that are insensitive and have low variance get about 0–1 bit.
- Add GPTQ-style error feedback inside each matrix.
- Quantize head and patch_embed too (6 bits, using the same allocation).

**Expected gain.** If log2(AM/GM) of Fisher·σ² across channels is about 0.6, the saving is 0.3 bit/weight, which is 10% at 3 bits. Add 3–5% from GPTQ. Head and embedding give another 18% of whole-model size, but that is accounting.

**Prior work.** HAWQ-V3 (ICML 2021), BAQ (2025), Radio (2025), WaterSIC (2026). Known, but nobody has done it on our testbed.

**Risks.** Diagonal Fisher misranks sensitivities. Gains on LLMs were about 0.1 bit.

### S2. Spend the gauges instead of storing them
**Mechanism.**
- Fix the attention GL(64) gauge in a canonical form, e.g. QR so that W_k becomes [R; X] with R triangular. That saves 5.6% exactly.
- Spend the remaining freedom to whiten weights for quantization: a random or learned orthogonal rotation of the residual stream (fold the LayerNorm mean into the weights, as SliceGPT does) and Hadamard incoherence on the fc2 input.

**Expected gain.** 5.6% (exact) plus an incoherence gain, which is unknown for ViT-Tiny. QuIP# (ICML 2024) shows large gains at 2–3 bits, but on LLMs that have outliers.

**Prior work.** QuIP/QuIP# (2023/24), QuaRot (NeurIPS 2024), SpinQuant (ICLR 2025), the bits-back paper above.

**Risks.**
- A canonical triangular form can make quantization noise worse (conditioning).
- Hadamard on the fc2 input costs an online transform at inference.
- ViT-Tiny weights may already be close to Gaussian, so incoherence would buy about 0.

### S3. Pay KL, not bits: stochastic weight coding (the boldest)
**Mechanism.**
- Learn a per-weight posterior N(μ, s²) during distillation. Encode a *sample* using relative-entropy / minimal-random coding with a shared PRNG seed (MIRACLE, Havasi et al., ICLR 2019).
- The rate is ΣKL(q‖p). Insensitive weights become pure noise at about 0 bits.
- This automatically captures (a) per-weight water-filling (not just per-channel) and (b) the 0.254-bit space-filling loss, because a Gaussian test channel meets the rate-distortion bound.

**Expected gain over S1.** Up to 0.25 bit/weight (space-filling) plus per-weight allocation. That is 10–20% at 2–3 bits.

**Decoding.** For each 16–20-bit block, regenerate the sample from (seed, index). This is deterministic, fast, and needs little RAM if done block by block.

**Risks.**
- Posterior training needs a lot of compute; MIRACLE showed results on LeNet/VGG, not transformers.
- Gains may disappear once the weights have been retrained with QAT.

## 3. Cheapest decisive experiments (CPU, existing code)

- **E1 (≤30 min, no training): decides S1.** Compute the diagonal Fisher on 256 calibration images. Report predicted savings ½·log2(AM/GM) per matrix and per channel. Then run water-filled ECSQ against uniform-step ECSQ at equal total entropy (2.5 and 3.0 bits/weight) on the 2k V2 subset.
  - Expected: 0.1–0.3 bit saved, i.e. +3–8 pts accuracy at 2.5 bits.
  - If the predicted log2(AM/GM) is below 0.3, drop S1's allocation component.
- **E2 (≤20 min): decides the incoherence part of S2.** Apply a random Hadamard rotation to the inputs of qkv, fc1 and fc2 (fold the LN affine first), and report weight kurtosis plus ECSQ-3 accuracy.
  - Expected: kurtosis near 3 already, so less than 1 pt gain. Then keep only the exact canonical-gauge 5.6%.
  - Separately, measure the canonical-form QK product error under 3-bit quantization against plain W_q, W_k.
- **E3 (a few CPU-hours, 4 blocks only): decides S3.** Run a variational distillation with learned s² on blocks 0–3 (frozen elsewhere). Compare ΣKL bits against ECSQ bits at equal teacher-KL.
  - Kill S3 if the KL rate is not at least 15% below ECSQ.

## 4. Feasibility verdict

Against a *strong* established baseline (GPTQ/QuIP#-class 3-bit with rotations, entropy coding and a proper QAT budget, all linears quantized), my honest estimate is that S1+S2+S3 together give **15–25%**, not 30–50%. Information-theoretic headroom left after good scalar ECSQ is about 0.25–0.5 bit/weight at 3 bits. Symmetries add about 6%.

Against the baselines in our current table (int4 QAT at 3.64 MB / 0.593), **40%+ is very likely**, but almost all of it comes from established ingredients: entropy coding, quantizing head and embedding, Fisher allocation, and longer distillation.

To be honest: a 30–50% claim "vs SOTA" would need gains in the function itself (much longer QAT/distillation, or architecture changes for the generator), not cleverer weight coding. ASRN-style rank sharing is dead on this model (finding 1). I would not spend more on it.
