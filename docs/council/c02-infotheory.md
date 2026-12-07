# c02-infotheory: rate–distortion view of compressing ViT-Tiny

## 1. What theory says about the possible gain
Size bookkeeping: 5.31M block weights, so **1 bit/weight (bpw) = 0.66 MB**. At about 3 bpw the 0.82 MB of fp16 non-block parameters makes up about 30% of the file.

| step | theoretical gain | source |
|---|---|---|
| fixed-rate to entropy-coded uniform scalar quantization (ECSQ) | Gaussian: an entropy-coded uniform quantizer matches fixed 3-bit uniform SNR (14.3 dB) at about 2.6 bpw, so about 0.4 bpw. Heavier-tailed real weights gain more. Finding 9 confirms this. | high-rate theory: ECSQ sits 1.53 dB (0.254 bit) from R(D) |
| scalar to lattice/VQ/trellis, with entropy coding | **only space-filling gain remains**: E8 0.65 dB = 0.11 bit, Leech lattice 0.17 bit, trellis-coded quantization (TCQ) about 0.17 bit. At 3 bpw that is ≤4–6%. Shaping gain is already captured by the entropy coder. | Conway–Sloane; QTIP (NeurIPS'24) |
| uniform to sensitivity-aware (waterfilling + error feedback) | large and measurable (see below) | WaterSIC (Lifar, Savkin, Ordentlich, Polyanskiy, ICML'26 spotlight, arXiv 2603.04956) |

**Measured on our model** (64 calibration images, input Gram Σ of every block linear, 1% damping, high-rate formulas, layer-output MSE). All values are bpw saved at equal layer-output error, weighted by weight count:

| role | per-column step (diag Σ) | + GPTQ error feedback | + waterfilling (WaterSIC) | **total vs per-matrix ECSQ** |
|---|---|---|---|---|
| qkv | 0.10 | 0.38 | 0.11 | 0.49 |
| proj | 0.20 | 0.65 | 0.24 | 0.85 |
| fc1 | 0.12 | 0.31 | 0.11 | 0.42 |
| fc2 | 0.38 | 0.42 | 0.28 | 0.81 |
| **all** | 0.21 | 0.39 | 0.18 | **0.60** |

Formula: ½log₂(AM(diag Σ)/det(Σ)^{1/n}). WaterSIC proves its method stays within 0.255 bit of the limit for any Σ, while GPTQ's gap is ½log₂(AM(ℓᵢᵢ²)/GM(ℓᵢᵢ²)), which can be arbitrarily large. Two further sources are not included in the 0.60:
- **cross-layer allocation** of rate by end-to-end sensitivity (Fisher/KL) instead of layer-output MSE;
- **low-rate effects**: WaterSIC reports its biggest wins at 2 bits.

These could plausibly add another 0.2–0.4 bpw. That is a hypothesis.

**Estimate:** at equal accuracy, roughly **0.6–1.0 bpw** can be saved compared with our entropy-coded per-matrix ECSQ, i.e. ~3.0 to ~2.1–2.4 bpw. That is 0.4–0.6 MB, or 15–22% of the whole file. Compared with int4 RTN with group scales (4.25 bpw effective), the saving is about 2 bpw.

Published anchors (Llama-3.2-1B, from WaterSIC):
- WaterSIC at 2.5 bpw (PPL 11.83) beats Huffman-GPTQ at 2.97 bpw (13.99).
- Against QTIP: about 2.7 bpw vs 3.02 bpw at equal PPL, i.e. **~10–15% vs the strongest established method**.

## 2. Strategies
**A. WaterSIC-ViT.**
- Mechanism: entropy-coded successive-interference-cancellation quantization (GPTQ-like) with per-column step α_i = c/|ℓ_ii|.
- Drop all group scales: they cost 0.25 bpw, and with entropy coding outliers only pay for their own bits.
- Add a per-layer c_l from end-to-end sensitivity, chosen so all layers have equal dD/dR (reverse waterfilling across layers).
- Expected gain: 0.6–0.9 bpw vs ECSQ before retraining. Decoding is a table-driven range coder plus integer×scale, so it is cheap and needs low RAM.
- Risks: high-rate formulas overstate the gain near 2 bpw. The KL objective is not layer-output MSE.

**B. Rate-penalized distillation (entropy-penalized QAT).**
- Mechanism: train with KL + λ·R̂, where R̂ is a differentiable entropy of the quantized integers under a per-layer learned/Laplacian prior.
- References: Oktay et al. ICLR'20; ECQ/ECQˣ (Becking et al. 2022); DeepCABAC/NNR-style coding at the end.
- Training moves weights into flat directions and onto cheap symbols. It is the MDL/bits-back idea made practical, because the step map already plays the role of the posterior variance.
- Expected gain: an extra 10–25% at equal accuracy over A alone.
- Risk: 374 CPU steps may be too short (finding 5).

**C. Accounting hygiene (apply to the baselines too).**
- Entropy-code the non-block parameters at 6–8 bpw: patch embed, head, pos-embed. Keep LayerNorm and biases at fp16.
- Expected saving: about 0.4–0.5 MB.
- Not a new method, but at <2.5 MB it is 15–20% of the file. Report it separately so nobody is fooled.

**Do not invest** in lattice/VQ/trellis beyond the current run. The theoretical ceiling is ≤0.17 bit/weight. I predict that D4/E8 will give ≤0.1 bpw over z1 at equal error.

## 3. Cheapest decisive experiments
- **E1 (no training, minutes on 1 thread):**
  - Setup: implement SIC + per-column step from the existing `input_grams`, and code the integers with `lattice.entropy.static_bits` (per-column tables or a parametric Laplace prior per column to limit table cost). Bisect c to 2.5 and 3.0 bpw.
  - Compare with the "direct" ECSQ result (0.541 @ 3.0 bpw, n=2000) and with GPTQ + Huffman at a uniform step.
  - Expected: WaterSIC at ~2.4–2.5 bpw ≈ 0.54, and at 3.0 bpw ≈ 0.58–0.60.
  - Decisive: if ECSQ needs about 0.5 bpw more for equal top-1, A is confirmed.
- **E2 (cross-layer allocation):**
  - Measure each layer's sensitivity: inject Gaussian noise of known variance into one layer at a time, 48 × 500-image forward passes, and record ΔKL.
  - Set c_l ∝ 1/√s_l and rerun E1.
  - Expected: a further 0.1–0.3 bpw.
- **E3 (closing the accuracy gap):**
  - Run the standard 374-step distillation on the E1/E2 integer grid with STE, with and without the λ·R̂ term.
  - Target: top-1 ≥ 0.593 at ≤ 2.6 bpw, i.e. ≤ 2.55 MB with fp16 non-block parameters. That is **30% smaller than int4 + QAT (3.64 MB)**.
  - A stronger result would be ≥ 0.60 at ~2.3 bpw (~2.35 MB).

## 4. Verdict
- **Against the baselines in the table** (int4 RTN/QAT with group scales, fp16 non-block): 30% is **likely**, and 40–50% is possible with strategy C.
- **Against a properly configured established method** (GPTQ/QTIP with entropy coding, the same QAT, the same non-block treatment): theory and published LLM numbers point to **10–20%**. 30% is unlikely; 50% would need about 1.3–1.5 bpw at ≤1 pt loss on a small, dense 5.7M-parameter ViT, which I consider very unlikely.
- Most of the "beyond SOTA" margin is in **rate allocation**: entropy coding + waterfilling + sensitivity. It is not in fancier codebooks, shared bases or predictors; findings 6–7 already showed there is ~0 redundancy left to exploit there.

Calculation script: /tmp/claude-0/s/281625351208/scratchpad/c02/gain.py
