# c03-sharing — Round 1 proposal (cross-layer sharing and low-rank structure)

## 1. Diagnosis: what kind of sharing can stack with low-bit quantization

**Sharing saves bits only to the extent that layers carry mutual information.** If W_i is coded given a shared component S, the rate saved is roughly I(W_i; S). For a Gaussian residual that is −½·log2(1−R²) bits/weight, where R² is the fraction of W_i's variance that S explains. To get 30% at 3 bits (0.9 bit/weight) you need R² ≥ 0.71. To get 50% (1.5 bit) you need R² ≥ 0.875. Pretrained transformer layers are nowhere near that. Neighbouring layers' weights are close to uncorrelated element by element. ALBERT-style tying (Lan et al., ICLR 2020) and Relaxed Recursive Transformers (Bae et al., ICLR 2025) only work because the model is *trained* tied, which takes pretraining-scale compute (billions of tokens of uptraining), not 374 steps.

**Why Basis Sharing (Wang et al., ICLR 2025) and our finding 1 work anyway.** What layers share is the *input subspace*: every input-side projection reads the same residual stream, so the activation covariance is shared. That explains why input-side sharing works and output-side sharing fails (finding 2). It is a shared *distortion metric*, not shared weight content. Once you are at full rank, a shared basis saves nothing: C_i has as many entries as W_i. It can also hurt, because an SVD basis concentrates energy in a few coefficient columns, leaving C_i heavy-tailed and badly scaled. That is finding 3: 4-bit coefficients scored 0.473, against 0.585 for 4-bit weights. Low-rank truncation then throws away real information, and ViT-Tiny has almost no spare rank (finding 1). CGC / "Rethinking Parameter Sharing as Graph Coloring" (Zhang et al., ICML 2026, arXiv 2511.06786) reports 28–50% *parameter* reduction on Swin and LLaMA-7B with little loss. Those are large, over-parameterised models, and the baseline is fp16, not a 3-bit quantizer. A 50% parameter cut in fp16 is still 5× larger than int3, so it does not compete with quantization.

**What does combine multiplicatively** is sharing things that cost bits per layer *without* carrying weight content, so the sharing makes each quantized bit worth more:
- **Shared rotations (incoherence processing).** QuIP (Chee et al., NeurIPS 2023), QuIP# (Tseng et al., ICML 2024), QuaRot (Ashkboos et al., NeurIPS 2024) and SpinQuant (Liu et al., ICLR 2025) use orthogonal transforms, randomized Hadamard or learned. SpinQuant's R1 is one rotation of the residual stream shared by *all* layers and folded into the weights, so it costs zero bytes and zero runtime. This is the full-rank, orthogonal version of ASRN's "shared input-side basis". Because the basis is orthogonal, quantization error maps isometrically and finding 3 cannot recur.
- **Shared codebooks and lattices.** QuIP# uses one fixed E8-based codebook for every layer. AQLM (Egiazarian et al., ICML 2024) pays for per-layer codebooks, and QTIP (Tseng et al., NeurIPS 2024) uses codebook-free trellis codes. On a 5.3M-weight model, per-layer codebook overhead is significant, so sharing pays off here.
- **Shared entropy models / priors.** One adaptive distribution per role (qkv/proj/fc1/fc2) across blocks, instead of a table per matrix.
- **Shared + low-bit residual** (BitDelta-style) pays off only if R² is high. That has to be measured (see S3) rather than assumed.

Caveat on the baseline: our table only has RTN. "Best established baseline" should mean GPTQ (Frantar et al., ICLR 2023) or QuIP#/QTIP-class quantizers with the same distillation-based retraining (QAT). Beating RTN-3 by 30–50% is not the claim the owner wants.

## 2. Strategies

**S1 — Shared Hadamard rotation of the residual stream plus per-matrix input rotations, then entropy-coded / lattice quantization.**
- Mechanism: fold LayerNorm's mean-centering and affine parameters into the adjacent linears (as in QuaRot), apply one shared random orthogonal Q (Hadamard-based) to the 192-d stream, and use Kronecker Hadamards for the 768-d fc2 input (H_12⊗H_64). Then quantize with the existing entropy-coded scalar quantizer or the D4/E8 lattice code.
- Cost: zero stored bytes (seed only). Runtime cost is an O(n log n) transform on fc2's input only.
- Expected gain (hypothesis): the weights become close to Gaussian with flat scales. The literature puts this at roughly 0.3–0.7 bit/weight of effective gain at 2–3 bits, i.e. about 10–25% size at equal accuracy over the same quantizer without rotation.
- Risks: ViT-Tiny may already have few weight outliers (int4 RTN loses only 4 pts), so the gain may be small. LayerNorm folding needs care.

**S2 — Role-shared codebook / lattice scale + shared entropy model, with curvature-guided bit allocation.**
- Mechanism: one codebook (or lattice scale family) and one probability model per role across all 12 blocks. Bits per matrix are allocated by Fisher/Hessian trace (CGC's curvature idea, applied to bits instead of bases).
- Expected gain: removes the codebook/table overhead (probably 2–5% of the size at 2.8 MB), and mixed-precision allocation typically gives another 5–15%. Hypothesis only.
- Risks: these gains are modest and incremental.

**S3 — Aligned cross-layer delta coding (go/no-go for every "shared + residual" idea).**
- Mechanism: align hidden units across blocks by permutation (Git Re-Basin weight matching, Ainsworth et al., ICLR 2023): the fc1 rows / fc2 columns and the heads. Then code W_i as Q(W_i − α·W_{i−1}).
- Expected gain: −½·log2(1−R²) bits/weight; it is real only if aligned R² > 0.5.
- Risk: I expect R² < 0.2. In that case this strategy, and ASRN's weight-sharing story, are dead.

## 3. Cheapest decisive experiments (CPU, minutes, no retraining)

1. **S3 first, no evaluation needed.** For each pair of adjacent blocks and each role, compute the Hungarian-aligned R² between W_i and W_{i−1}. Also compute the "best shared full-rank orthogonal basis" R² (Procrustes alignment). If max R² < 0.3, the saving is ≤0.26 bit/weight (<9% at 3 bits), and the sharing-of-weights branch should be killed. Prediction: R² ≈ 0.05–0.2.
2. **S1.** Apply a random Hadamard (input side, per matrix, merged on the fly) before the existing int3-RTN and the entropy-coded 3-bit quantizer. Evaluate on the 2k V2 subset. Prediction (hypothesis): int3 RTN rises from 0.18 to at least 0.40, and entropy-coded 3-bit rises from 0.54 to 0.57–0.60 at equal bits. Repeat with the D4/E8 lattice code once it lands.
3. **S2.** Compute per-matrix Fisher traces from the calibration set, then do greedy bit allocation at 2.5 average bits using the entropy-coded quantizer. Compare against uniform allocation at the same size.

Also, the 0.82 MB fp16 non-block parameters are 29% of a 2.8 MB model. Quantizing the head, patch embedding and position embedding to 4–8 bits is the largest single size lever left. It is fair only if baselines get the same treatment, so report it separately.

## 4. Verdict

- **30–50% smaller than a strong GPTQ/QuIP#/QTIP + QAT baseline from sharing: very unlikely (<10% chance).** Sharing of transforms, codebooks and priors realistically contributes 5–15%, and most of that is already standard practice in QuIP#/SpinQuant.
- **30–50% smaller than our current RTN or entropy-coded baselines: plausible**, but only by stacking rotation, lattice/trellis coding, entropy coding, mixed precision and longer distillation. In that stack, sharing is the enabling plumbing, not the gain.
- **What should survive of ASRN:** the insight that layers share an input geometry, recast as a *shared orthogonal rotation and shared quantization metric/codebook*.
- **What should be retired:** low-rank shared bases B·Q(C_i) as the main compression mechanism on ViT-Tiny. Revisit only for much larger models or for training a tied/recursive model from scratch, e.g. for the future image generator.
