# c08-geometry — rotations, lattices, trellises (Round 1)

## 1. State of the art at 2–3 bits, and how much carries over to ViT-Tiny

**Published numbers.** Wikitext2 perplexity, ctx 4096, fine-tuned. Source: QTIP Table 5, NeurIPS'24 spotlight.

| Llama-2 | FP16 | AQLM (ICML'24) | QuIP# E8P (ICML'24) | QTIP trellis |
|---|---|---|---|---|
| 7B, 3-bit | 5.12 | 5.38 | 5.41 | 5.28 |
| 7B, 2-bit | 5.12 | 6.14 | 6.19 | 5.86 |
| 70B, 2-bit | 3.12 | 3.83 | 3.91 | 3.70 |

- **Distortion on a Gaussian source at 2 bits** (QTIP Table 1): QuIP# E8P 0.089, QTIP 256-D trellis 0.069, rate-distortion bound 0.063. A Lloyd–Max scalar quantizer gets 0.118.
- **LLVQ** (Leech lattice, 24-D; arXiv 2603.11021, ICML/NeurIPS'26) reports beating QTIP at 2 bits. I have not checked its tables.
- **GLVQ** (NeurIPS'25) learns a lattice generator matrix per weight group and adds companding. It targets below 3 bits. I did not verify its numbers.
- **QuaRot** (NeurIPS'24) and **SpinQuant** (ICLR'25) are mainly about W4A4. Their rotations help most where activations have outliers, and help much less for weight-only quantization.
- **RPFQ-ViT** (arXiv 2610.04457, NeurIPS'26 poster) does exist. It is QAT with paired-channel "phase-plane" codes. Its abstract reports DeiT-S at W2/A8 = 77.41% top-1 on ImageNet-1k. That uses a full ImageNet training budget, not our 2 epochs.

**What the geometry actually buys, in bits.** All of these gains are measured against fixed-rate scalar codes. Our strongest result so far is already entropy-coded scalar quantization (finding 9). At high rate that is only 1.53 dB (0.254 bit/weight) from the rate-distortion bound, and the gap is smaller at low rate. So:
- An E8 or Leech lattice can recover at most about 0.1–0.2 bit/weight over our baseline.
- A trellis can recover about 0.15–0.2 bit/weight over our baseline.

**Measured on our model** (short CPU check, `vit_tiny…augreg_in21k_ft_in1k`):
- **Weights are already close to Gaussian.** Kurtosis is 3.1–4 in mid and late blocks and 4–8 in block 0. A random orthogonal rotation brings it to 3.0 and max/rms from 5–16 down to about 4.5.
- **Rotation does not lower the entropy-coded rate.** At an equal quantization step, which means equal MSE, entropy-coded scalar quantization costs 3.550 bits/weight unrotated and 3.569 rotated. That is expected: at a fixed variance a Gaussian has the most entropy.
- **The aborted lattice run agrees.** D4 did worse than Z at 2.5 bits (0.10 vs 0.27 top-1).

**Transfer verdict.** In this setting, incoherence helps in three ways only:
- (a) per-group scales can be dropped (fp16 per 64 weights costs 0.25 bit/weight, about 8% of a 3-bit budget);
- (b) error-feedback rounding (GPTQ/LDLQ) behaves better against an outlier-heavy activation Hessian;
- (c) fixed-rate Gaussian codebooks such as a trellis become applicable.

Small matrices are not a problem. True Hadamard matrices exist for both sizes: 192 = H₁₂⊗H₁₆ and 768 = H₁₂⊗H₆₄. Expect at most 10–20% fewer weight bits from geometry, not 30–50%.

**Accounting warning.** The non-block parameters are a fixed 0.82 MB at fp16, which is 28% of a 2.9 MB model. A 40% whole-model reduction is impossible unless those are quantized too.

## 2. Strategies

### S1. Hessian-aware incoherent rounding, plus entropy coding or a trellis

**Mechanism.** QuIP#-style pipeline:
- apply a random Hadamard transform on both sides (equivalently, rotate the input side jointly with the Hessian H = E[xxᵀ], with x from the 12k calibration images);
- round with LDLQ/GPTQ error feedback under the H-weighted metric;
- use one scale per row instead of per group of 64;
- entropy-code the result (or use a trellis, S3).

Our current 3-bit entropy-coded result uses no error feedback. Feedback is the largest missing piece, and rotation is what makes it robust.

**Expected gain.** Hypothesis: at about 3.0 bits/weight, top-1 rises from 0.54 to about 0.58–0.60. Equivalently, the same accuracy at about 2.5–2.6 bits, i.e. 12–18% fewer weight bits.

**Risks.**
- The gain may come mostly from GPTQ, not from rotation. The ablation below separates them.
- Rotating H for small 192-dim inputs is cheap, but storing rotation seeds is free only if the rotation is regenerated at load time.

### S2. Learned rotations inside the network (SpinQuant-style), trained with the existing QAT distillation

**Mechanism.**
- Fold LayerNorm into RMSNorm form by absorbing the mean-centering into the weights that write to the residual stream (the SliceGPT trick).
- Learn R1, an orthogonal 192×192 rotation of the residual stream, plus a per-head R2 on V/O. Parameterise them with Cayley/Riemannian updates and optimise them jointly with the fake-quantised weights under the KL loss.
- After training, fuse R1 and R2 into the weights, so they cost nothing at inference. An optional online Hadamard before fc2 costs about 768·log 768 operations per token.

This is the correct form of finding 3's idea. An orthogonal map has condition number 1, so ‖W−Q(WR)Rᵀ‖ = ‖WR−Q(WR)‖ and quantisation error is never amplified. The ASRN basis had condition number much greater than 1, which explains why 4-bit coefficients did worse than 4-bit weights.

**Expected gain.** Hypothesis: +1–4 points over QAT without rotation at W3. Most of the effect comes through the activation-outlier Hessian in early blocks. The kurtosis of 8 in block-0 attn.proj points there.

**Risks.**
- SpinQuant's large gains were for activation quantisation. For weight-only quantisation the gain may be under 1 point.
- Optimisation on the Stiefel manifold with only 374 steps is short.

### S3. Fixed-rate bitshift trellis (QTIP, L≈12–16, compute-generated code) as the deployment format

**Mechanism.** After the rotation from S1, weights are i.i.d.-Gaussian-like. A trellis then reaches entropy-coded-level distortion, or better, at a **fixed** rate. That brings:
- random access;
- no ANS/Huffman decoding and no codebook in RAM;
- decoding a 256-weight tile with a few integer operations per weight.

That matters for the CPU / on-device goal: peak RAM and decode speed.

**Expected gain.** About 0.1–0.2 bit/weight over entropy-coded scalar quantization (3–7% size). The main win is deployment speed and RAM, not size.

**Risks.**
- The Viterbi encoder in Python is slow, though it runs offline. 5.3M weights × 2^L states needs vectorised numpy or C.
- Quality falls if the rotation leaves heavy tails.

## 3. Cheapest decisive experiments (CPU, no training, about 10–30 min each)

**E1 (decides S1).** On the 48 matrices, at an entropy-coded rate of 2.5 and 3.0 bits/weight, compare:
- entropy-coded scalar quantization, per-group scales (current baseline);
- the same plus GPTQ under H;
- RHT + GPTQ with per-row scales;
- RHT + GPTQ + E8.

Measure both the proxy tr(ΔW H ΔWᵀ) and V2 top-1 on the 2k-image subset.
- *Expected:* GPTQ gives +4–8 points at 3 bits, RHT plus dropping group scales gives another 0.2 bit/weight, and E8 gives at most 0.1 bit/weight.
- *Kill S1* if RHT+GPTQ does not beat GPTQ alone by at least 0.1 bit/weight at equal top-1.

**E2 (decides S3).** Take 4 matrices after RHT and run a vectorised L=12 bitshift TCQ against entropy-coded scalar quantization at 2 and 3 bits/weight. Compare the H-weighted MSE.
- *Expected:* TCQ matches or beats entropy-coded scalar quantization by about 0.5–1 dB.

**E3 (decides S2, about 1 h, run only after E1).**
- Do the LayerNorm fold.
- Verify the folded model is exact (top-1 0.628).
- Run 1 epoch of QAT at W3 for three cases: R1 = identity, random Hadamard, learned Cayley.
- *Expected:* learned R1 beats random by 1 point or more; if not, drop S2.

## 4. Feasibility verdict on 30–50%

**Honest answer: not from geometry alone.**
- **Against naive baselines:** relative to fixed-rate int3/int4 RTN, rotation, error feedback and a trellis together could plausibly give the 30–50%. Concretely, int4-QAT accuracy (0.59) at about 2.5 bits/weight would be about 35% smaller.
- **Against a strong baseline:** relative to GPTQ/QuIP#-class 3-bit quantization with entropy coding and QAT, geometry is bounded by about 0.25 bit/weight from rate-distortion theory and should yield 10–20%.
- **What would close the gap:** these must stack with orthogonal levers from other members, and the non-block 0.82 MB must also be compressed:
  - task-aware bit allocation;
  - much longer QAT (RPFQ-ViT's W2 result shows long QAT is the dominant lever for ViTs);
  - making the architecture more quantisation-friendly.
