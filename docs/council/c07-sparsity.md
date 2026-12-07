# c07-sparsity — Pruning and sparsity, alone and combined with quantization (Round 1)

## 0. Two accounting facts to settle first
- **The fixed fp16 overhead dilutes every saving.** Non-block parameters take 0.82 MB in every size figure. To make the whole model 30% smaller than int4-QAT (3.64 → 2.55 MB), the block weights have to shrink by 39%, to about 2.6 bits/weight including scales. To make it 50% smaller (1.82 MB), they have to shrink by 65%, to about 1.5 bits/weight. Against a stronger baseline, say GPTQ-3bit plus the same QAT at about 2.9 MB, a 30% saving means about 1.8 bits/weight at about 0.59 top-1.
- **Under entropy coding, pruning is just the zero symbol.** If weights are already entropy coded (finding 9), an unstructured pruning mask costs nothing extra. It is the "0" bin of a dead-zone quantizer. The mask's cost, H(p) bits/weight, is already paid inside the symbol entropy. So unstructured sparsity can only help by choosing *which* weights become zero (OBS/Hessian with error compensation) and by retraining. It does not help through any separate "free" storage effect. Fixed-format sparse storage costs more than this:
  - a bitmask costs 1 bit/weight;
  - 2:4 with optimal enumeration costs log2(6)/4 = 0.65 bits/weight;
  - NVIDIA's 2:4 metadata costs 2 bits per non-zero, i.e. 1 bit/weight.

  For example, 2:4 + int4 stored with NVIDIA's format is 3 bits/weight. That is the same as dense int3, which explains why GPUSQ-ViT (CVPR'23) reports only 37.5% storage saving for INT4 2:4 over INT4 dense.

## 1. What joint pruning + quantization has achieved
- **Deep Compression** (Han et al., ICLR'16): AlexNet 35×, VGG-16 49× smaller with no accuracy loss, from prune + k-means + Huffman. These ratios are against fp32, and the index cost was counted honestly (relative indices of 4–8 bits per non-zero). The models were heavily over-parameterised FC models, so the result tells us little about ViT-Tiny.
- **SparseGPT** (Frantar & Alistarh, ICML'23, §3.5 and Fig. 6): joint 50% sparsity + 4-bit, using GPTQ-style error compensation of the quantised-and-masked weights (Eq. 7), with a 1-bit mask. That equals 3-bit storage.
  - It beats GPTQ-3bit only for OPT models of **2.7B parameters and up** (175B: 8.29 vs 8.68 perplexity).
  - 50% + 3-bit (2.5 bits/weight) gives 8.60 vs GPTQ-2.5bit 8.94.
  - The advantage grows with model size. The paper itself notes that small models are much harder to prune.
- **Kuzmin et al.** ("Pruning vs Quantization: Which is Better?", NeurIPS'23) compared the two at equal compression on vision models, ViT-class included: *"in most cases quantization outperforms pruning"*. Pruning wins only at very high compression ratios.
- **Harma et al.** (ICLR'25, "Effective interplay between sparsity and quantization") show the errors of sparsity and quantization are not orthogonal: they compound. Order matters: sparsify first, then quantise.
- **Bayesian Bits** (NeurIPS'20) and **DJPQ** (CVPR'20) treat pruning as a 0-bit choice inside learned mixed precision. On ResNet18 and MobileNetV2 the gains over mixed precision alone are small, a few percent of the bit-operation count (BOPs). They are not large gains in storage.
- **Structured pruning of ViTs** (UVC ICLR'22, ViT-Slim CVPR'22, NViT CVPR'23, GPUSQ-ViT CVPR'23):
  - MLP hidden channels are the most prunable part of a ViT.
  - DeiT-Tiny, being narrow, loses noticeably under structured pruning even with 300-epoch retraining.
  - I am not aware of any small-ViT result showing joint pruning + quantization beating well-tuned low-bit quantization by 30% in storage at equal accuracy.

**Bottom line:** at matched storage with honest index accounting, joint pruning + quantization beats quantization alone only modestly, roughly 0.3–0.5 bits/weight. Even that holds only for large, redundant models. Small models like ViT-Tiny are the worst case.

## 2. Strategies

### S1. Hessian-aware, rate-distortion quantization with a dead zone ("joint pruning as the zero symbol")
- **Mechanism:**
  - GPTQ/OBC column-wise error compensation, using the activation Hessian from the calibration images.
  - Dead-zone rounding that is rate-distortion optimal: minimise D + λ·R with R the symbol entropy, so many weights fall to 0, which amounts to Hessian-chosen unstructured sparsity.
  - Entropy coding, with λ and step size allocated per layer by sensitivity.

  This is the joint-sparsity method from my specialty that stays honest under entropy coding.
- **Expected gain:** a hypothesis. In LLMs, GPTQ alone is worth far more than RTN at 3 bits. Rate-distortion dead-zoning adds roughly 0.2–0.4 bits/weight. I expect to match the current 0.54 at about 2.4–2.6 bits/weight instead of 3.0, i.e. 15–20% smaller block weights before QAT.
- **Risk:** most of the gain comes from GPTQ, which is an *established baseline*. The project must therefore also report GPTQ-3/4bit (fixed-length) with the same QAT, or any claimed saving is inflated.

### S2. SparseGPT-joint (30–50% unstructured + 3/4-bit), as a control
- **Mechanism:** Eq. 7 of SparseGPT. Cost counted as density·bits + H(p) + scales. Compare against dense GPTQ and S1 at equal total bits.
- **Expected gain:** a hypothesis, 0 to −10%; I expect dense to win or tie, per Kuzmin'23 and SparseGPT's small-model behaviour.
- **Value:** it settles whether explicit sparsity adds anything beyond S1.

### S3. Index-free structured pruning of MLP channels + mixed precision (0 bits = channel removed)
- **Mechanism:**
  - The MLP holds 2/3 of the block weights (2·192·768 per block).
  - Rank hidden channels by Wanda-style importance, ‖fc2[:,j]‖·‖act_j‖, plus a fc1 term.
  - Remove channels per block according to sensitivity. This has no index cost, and it shrinks RAM and FLOPs too, which matters for the CPU target.
  - Then apply S1 quantization and distillation.
- **Expected gain:** a hypothesis. 20–30% of MLP channels removed is −13–20% of block weights. That multiplies with S1, for a combined block-weight reduction of about 30%, or about 25% of whole-model size.
- **Risk:** finding 1 (rank reduction is devastating) suggests ViT-Tiny has little structural slack. A 2-epoch distillation may not recover the loss.

**Not recommended:** N:M sparsity for storage. On CPU it gives no speed without dedicated kernels, the index costs 0.65–1 bit/weight, and 2:4 ViTs need very long retraining (GPUSQ-ViT used 300 epochs).

## 3. Cheapest decisive experiments (CPU, existing code, minutes each)
1. **S1 vs GPTQ vs current entropy-coded scalar quant**, no training, on the 2k-image V2 subset.
   - Setup: reuse the entropy-coded scalar-quant code in `lattice/entropy.py`. Add a GPTQ loop using a 192×192 / 768×768 Hessian from about 512 calibration images, plus rate-distortion dead-zone rounding. Sweep λ for 2.0 / 2.5 / 3.0 bits/weight of entropy.
   - Decisive test: if S1 at 2.5 bits/weight does not reach about 0.54, unstructured joint sparsity cannot deliver 30%.
   - Also report fixed-length GPTQ-3bit, as the honest baseline.
2. **S2:** the same harness with SparseGPT masks at 30/50% density and 3/4 bits, with bit-accurate accounting (H(p), scales). Expected: no better than S1 at matched bits.
3. **S3:**
   - Prune 10/25/40% of MLP hidden channels (all blocks, then sensitivity-allocated). Evaluate without training, then with the existing 2-epoch KL distillation at int4 fake-quant.
   - Expected: 25% costs 1–3 points after distillation (a hypothesis).
   - Decision rule: the pruning is worthwhile if "25% pruned + int4" beats dense int3/int3.5 at the same size.

## 4. Feasibility verdict
- **Sparsity alone:** under honest accounting, I expect at most a 0–10% gain over strong quantization on ViT-Tiny. Unstructured pruning is mostly already subsumed by entropy-coded quantization.
- **The full combination** (S1 + S3 + longer distillation): I find 30% plausible versus the current int4-RTN/QAT baseline, but only 10–20% versus a strong baseline (GPTQ, or entropy-coded quant plus the same QAT).
- **50% at equal accuracy:** not credible on ViT-Tiny with pruning or sparsity.
- **Where the room is:** larger, more redundant models, such as the eventual image generator. There, SparseGPT-type joint gains scale up and are worth re-testing.
