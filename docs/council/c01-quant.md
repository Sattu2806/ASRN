# c01-quant — Round 1 proposal (extreme low-bit PTQ)

## 1. The real bar

**LLMs, where the strongest numbers are published (Llama-2-7B, WikiText2 ppl, ctx 4096, FP16 5.12):**
- GPTQ (ICLR'23) W3 g128 ≈ 6.29; AWQ (MLSys'24) W3 g128 ≈ 6.24; OmniQuant (ICLR'24) ≈ 6.03. These are ~3.25 bits/weight once group scales are counted. *(Figures from the OmniQuant tables, quoted from memory. Please verify.)*
- QTIP (NeurIPS'24, trellis-coded + incoherence, with fine-tuning; Table 5, checked): **2.00 bit → 5.86**, 3.00 bit → 5.28. On the same table, QuIP# (ICML'24) gets 6.19 and 5.41, and AQLM (ICML'24) gets 6.14 at "2+ε" bit and 5.38 at "3+ε" bit. VPTQ (EMNLP'24) and PV-Tuning (NeurIPS'24) are in the same 2-bit band.
- So **2-bit QTIP beats 3.25-bit GPTQ/AWQ: about 38% smaller at better quality.** A 30–50% gain over GPTQ-class quantization is already established in the literature. A 30–50% gain over QTIP/AQLM/PV-Tuning is not, and that is what "beats every established technique" would mean.

**Small ViTs:** I could find almost no published *weight-only* 2–3 bit results for tiny ViTs. The ViT PTQ literature quantizes weights and activations together:
- PTQ4ViT (ECCV'22) works at W6A6/W8A8.
- RepQ-ViT (ICCV'23): DeiT-T at W4A4 reaches 57.4 against 72.2 FP.
- ERQ (ICML'24) and DopQ-ViT: DeiT-T at W3A3 is around 40–46.
- Q-ViT (NeurIPS'22) is full QAT on all of ImageNet.

None of these is a usable reference for our weight-only, 2-epoch protocol. **The baseline has to be run on our testbed.** It should be **GPTQ W3 (g64/g128) with the same 2-epoch KD**. Ideally we also report QTIP-style 2- and 3-bit, because that is the honest "best established" bar.

**Where I expect GPTQ-3 to land (my hypothesis):**
- Our entropy-coded uniform quantizer at 3.0 bit, untrained, already gets ≈0.54, and int4 RTN gets 0.584.
- So GPTQ W3 g64 should give about 0.53–0.57 before KD and about 0.56–0.59 after.
- Size: 5.31M × 3.25 bit ≈ 2.16 MB, plus 0.82 MB non-block ≈ **2.98 MB at about 0.57**.

**An accounting trap:** the fp16 non-block parameters (0.82 MB, mostly the head and patch embedding) are 28% of that 2.98 MB.
- A 40% whole-model cut (to 1.79 MB) would leave 0.97 MB for the blocks, which is **1.46 bit/weight**.
- Non-block parameters must be quantized to 4–8 bit in *both* arms. Otherwise the comparison is either impossible or unfair.
- With non-block parameters at 4 bit (≈0.22 MB), the baseline is about 2.4 MB, and a 30–40% win means blocks at about **1.7–2.2 bit/weight**.

## 2. Strategies

**S1 — QTIP-style: incoherence + Hessian-aware trellis-coded quantization at 2–2.3 bit (main bet).**
- *Mechanism:*
  - Rotate each W with random orthogonal/Hadamard transforms on both sides. The 192 and 768 dimensions are tiny, so dense random orthogonal matrices are fine. This makes the weights i.i.d.-Gaussian-like and the Hessian incoherent, so only one scale per row is needed and there is no group overhead.
  - Quantize with LDLQ (GPTQ error feedback) and a bitshift trellis using a *computed* code (QTIP "1MAD/3INST"): no stored codebook, and fast decode on CPU.
- *Why it gains:*
  - For a Gaussian source at about 2 bit, a scalar Lloyd-Max quantizer reaches MSE 0.118 and entropy-coded uniform reaches about 0.095. A 256-state TCQ reaches about 0.07–0.075; the rate-distortion bound is 0.0625.
  - That is worth roughly 0.25–0.4 bit at equal distortion over our current entropy-coded uniform quantizer, and more over fixed-rate GPTQ.
  - Removing group scales saves another ~0.25 bit.
  - Together: plausibly 3.25 bit → about 2.2 bit at equal accuracy (≈30%).
- *Codebook VQ fails at this scale:* this explains why VQ failed here. An AQLM 1×16 codebook is 2¹⁶×8 fp16 = 1 MB, which is larger than our entire 2-bit block budget (1.33 MB). The 2-D/6-bit pair VQ (0.458) had neither incoherence nor error feedback. Computed-code TCQ is the right high-dimensional VQ for tiny models.
- *Risks:*
  - ViT-Tiny has far less redundancy than a 7B LLM. LLM results at 2 bit may not transfer, so the gain may only appear at about 2.5 bit.
  - The rotations must be fused into the weights or applied at runtime (an extra cost of O(d²) or O(d log d)).
  - The Viterbi search is CPU-heavy at L=16, so use L=8–10.

**S2 — Sensitivity-driven rate allocation + entropy coding (cheap complement).**
- *Mechanism:* diagonal-Fisher / Hessian-trace sensitivity per layer (HAWQ-V3, ICML'21; SqueezeLLM, ICML'24, adds sensitivity-weighted non-uniform levels), then reverse water-filling of bits across the 48 linears and the non-block parameters. Entropy coding makes fractional rates free.
- *Why:* ViT layer sensitivity varies by more than 10×: qkv and late fc2 layers are sensitive, mid-depth fc1 layers are not. Equal bits waste rate. Typically worth 0.2–0.4 bit at equal accuracy.
- *Risk:* the per-layer gains overlap with S1's, so the two won't add linearly.

**S3 — Train the codes, not just the scales (PV-Tuning-style), within the 2-epoch budget.**
- PV-Tuning showed that STE-only fine-tuning is suboptimal below 3 bit. Alternating continuous updates (scales, norms, biases) with discrete re-assignment of codes recovers a lot.
- Our int4 KD recovered only about 1 point, and the loss was still falling. At 2 bit the recoverable gap is larger, so this is where KD should pay off.
- *Risk:* the fixed 374-step budget. Report the curve as well.

## 3. Cheapest decisive experiments (CPU, minutes to ~1 h each)

- **E0 (mandatory baseline):** GPTQ W3/W2.5/W2 with g64 and g128, 256 calibration images. The largest Hessian is 768², so this runs in minutes on CPU. Then the standard 2-epoch KD. *Expect:* W3 at about 0.55–0.58; W2 below 0.2.
- **E1 (decides S1, no training):**
  - Rotation + LDLQ with (a) uniform + entropy coding and (b) TCQ at L=8, k=2, computed code, implemented as a vectorized numpy Viterbi (256 states × 5.3M weights ≈ 10¹⁰ operations).
  - Sweep 2.0 / 2.3 / 2.6 bit and evaluate on the 2k V2 subset.
  - *Decisive test:* does TCQ at ≤2.3 bit match GPTQ-W3 accuracy?
  - *Expect:* 2.0 bit at 0.40–0.50 and 2.3–2.5 bit near GPTQ-3. That is a 20–30% win on block bits before KD.
- **E2 (S2):** Fisher sensitivity from 512 images (one backward pass each), then a water-filling allocation applied to the E1 best quantizer. *Expect:* an extra 0.1–0.3 bit saved at equal accuracy.
- **E3:** E1+E2 at the best rate, plus 2-epoch KD (scales/norms trainable, codes fixed). Then a PV-style variant that re-quantizes the codes every 50 steps.

## 4. Verdict

- **Against GPTQ/AWQ/RTN-class 3-bit with group scales:** 30–40% smaller at equal accuracy is *realistic*. The literature already shows it (QTIP 2-bit vs GPTQ 3-bit), and S1 + S2 should reproduce it on ViT-Tiny, provided non-block parameters are handled fairly.
- **Against the true state of the art (QTIP / AQLM+PV-Tuning / VPTQ):** a 30–50% gain from quantization alone is *very unlikely*. Those methods sit within about 0.1–0.3 bit of the Gaussian rate-distortion bound for the weights they are given, which leaves about 10% headroom, not 40%.
- **Going beyond that** requires changing the *function* (more distillation, structural or architectural changes, sharing across layers), not the code.
- I recommend dropping the low-rank/shared-basis ASRN core, which the project's own data refutes, and building on S1.
