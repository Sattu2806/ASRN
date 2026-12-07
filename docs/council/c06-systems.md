# c06-systems — Round 1 proposal (efficient CPU inference of compressed models)

## 1. What deployed formats achieve, and what we must report

**Practical state of the art (published / shipped):**
- **llama.cpp k-quants**: Q4_K ≈ 4.5 bpw, Q3_K ≈ 3.4, Q2_K ≈ 2.6. The trick is two-level scales: 6-bit sub-block scales inside 256-weight super-blocks, so scale overhead is about 0.1–0.2 bpw. Our int4 g64 with an fp16 scale pays 0.25 bpw.
- **llama.cpp IQ quants** (2024): IQ3_XXS 3.06, IQ2_S 2.5, IQ2_XS 2.31, IQ2_XXS 2.06, IQ1_S 1.56 bpw. These are fixed-rate 8-dim vector codes. The grid is a subset of E8, stored as a ≤1–2 KB table, plus sign bits and an importance matrix (imatrix) used at quantization time. Decode is a table lookup plus a sign flip, and runs near Q4 speed. On large LLMs IQ3 is close to Q4. IQ2 is usable only at 13B+; small models degrade badly.
- **Research codes**: QuIP# (ICML'24, E8P, 2 bpw), AQLM (ICML'24, additive codebooks; its 1×16 codebook is about 1 MB per layer, which is CPU-unfriendly, so it offers a 2×8 variant for CPU), QTIP (NeurIPS'24, trellis codes whose codebook is computed from a few instructions, so there is no table at all). These are the strongest 2–3 bpw quality-per-bit results. All are fixed-rate, so they are fast to decode.
- **LUT kernels**: LUT-GEMM (ICLR'24) and T-MAC (EuroSys'25). T-MAC reports up to ~4× over llama.cpp dequant kernels for 1–4-bit weights on CPU, with cost scaling linearly in bits. Caveat for us: the gain comes from memory-bandwidth-bound GEMV (LLM decode). ViT-Tiny int4 is 2.8 MB, which fits in an M-series L2, and runs batched GEMM over 197 tokens. That is compute-bound, so for our testbed the right kernel is "unpack to int8, then sdot/i8mm".
- **Entropy coding** (ZipNN 2024, DFloat11 2025, EntroLLM 2025): a lossless 10–30% saving on top of a format. Every deployed variant decodes at load time or per block on the GPU. None runs entropy decode inside the GEMM inner loop on CPU.

**Metrics required for a credible "30–50%" claim:**
1. **File bytes, everything included**: scales, codebooks, headers, and the non-block params (patch embed, head, pos-embed, norms). Also report block bits per weight separately.
2. **Peak RSS** during load and during inference, measured with `ru_maxrss`, not computed analytically.
3. **Batch-1 latency** with 1 thread and with 4 threads, plus a one-off load/decode time, for the method **and** for the baseline in a real packed kernel. A ggml Q4_K/IQ3 kernel, or a numpy unpack-int8 reference implemented the same way for every method, is enough.
4. **The right baseline**: GPTQ or an IQ3/QuIP#-style vector code with imatrix and the same 374-step QAT, not int3 RTN. RTN-3 at 0.178 is a straw man. "30% smaller than RTN" will not survive review.

## 2. Strategies

**S1 — Stop paying for non-block params and scale overhead.**
Non-block params are about 0.41M (head 193k, patch embed 147k, pos 38k, norms and biases). At fp16 they cost 0.82 MB, which is 29% of a 2.85 MB model. Quantizing head and patch embed to 4–6 bits with sensitivity-based allocation would bring them to about 0.25 MB. K-quant-style super-block scales would cut 0.25 bpw to about 0.08 bpw.
*Gain:* about 0.6 MB at fixed accuracy, roughly 20% of the whole model at 3 bpw. This is arithmetic, not a hypothesis. *Risk:* the head may be sensitive. Also, it is only fair if the baseline gets it too. Then it is not "our win", but without it the 30–50% target is impossible: at 2.0 MB total, blocks would have to hit 1.78 bpw.

**S2 — Two formats: entropy-coded storage, fixed-rate execution.**
- On disk: rANS-coded symbols from a dead-zone or lattice quantizer, about 2.3–2.6 bits per weight. Finding 9 already shows entropy coding is the strongest lever we have.
- At load: decode **once, layer by layer**, into a fixed-rate packed format (4-bit, or a 3-bit IQ-style code) and run the int8 kernel.
- rANS decodes at roughly 0.5–1.5 G symbols/s per core (ryg_rans class), so 5.3M symbols take about 5–10 ms.
- Peak RAM is the execution format plus one layer's scratch buffer, so RAM stays at int4/int3 level while the file is smaller.
- For a diffusion model with 20–50 steps, **never** decode per step: decode once and cache.

*Gain:* hypothesis. Entropy-coded storage at about 2.5 bpw with accuracy near fixed-rate 3–4 bpw could give 20–35% file savings over a fixed-rate baseline. *Risk:* a file-only claim, with RAM equal to the baseline. It must be stated as such.

**S3 — Fixed-rate E8/trellis vector code with on-the-fly decode, trained jointly.**
- Replace the 6-bit pairwise codebook with an IQ2/QuIP#-style 8-dim E8-subset grid (≤2 KB, stays in L1), or with QTIP's computed codebook.
- Add an incoherence rotation (Hadamard) before quantizing. The kernel cost is an FWHT on activations, O(n log n), which is cheap.
- Fine-tune with the same QAT recipe.

*Gain:* matches the best published 2–2.5 bpw quality-per-bit while decode stays in the inner loop, so the file size equals the RAM size. This is the only option that wins on RAM as well as file size. *Risk:* ViT-Tiny at 2 bpw may simply break. Small models are much less compressible than 7B LLMs.

## 3. Cheapest decisive experiments (low CPU)

- **E1 (S1, minutes, no training):** quantize head and patch embed to 4/6/8-bit RTN on top of int8 blocks and measure V2 top-1. *Expected:* 6-bit loses < 0.5 pt and saves about 0.5 MB. Then re-state every table row with this applied.
- **E2 (S2):** take the existing entropy-coded scalar quantizer, add a 1-thread rANS decoder benchmark (pure numpy/numba is fine) and log `ru_maxrss` across load→infer. *Expected:* decode in tens of ms, RSS equal to the fixed-rate model. Then compare at equal V2 accuracy against **QAT int3 g64 with k-quant scales**, not RTN-3.
- **E3 (S3):** Hadamard rotation plus a 256-entry 8-dim E8-subset codebook (about 2 bpw incl. sign bits) on 2–4 layers, measuring per-layer output MSE against the current pairwise codebook at equal bits. Run full-model QAT only if MSE improves by ≥ 1.5 dB.

## 4. Verdict

**Feasibility:** 30–50% smaller at equal accuracy **against a strong baseline** (GPTQ/IQ3-class + QAT, with non-block and scale overhead fixed on both sides) is **unlikely**. I estimate 10–25% from entropy-coded storage plus a better vector code, and that is file size only, with RAM equal. Against the current RTN table, 30–50% is easy, but not meaningful. A real 30–50% probably needs more training (the QAT loss is still falling) than any format trick.

**Systems-unfriendly ideas in the brief:**
- **Shared basis plus coefficients (B·Q(C_i)):** inference needs either a reconstructed W_i, so RAM is fp16-sized, or two GEMMs with a rank ≥ d basis, so more FLOPs. Dead on both counts given findings 1 and 3.
- **Large learned codebooks (AQLM-1×16 style):** L1/L2 misses on CPU.
- **Context or neighbour entropy coding inside the GEMM:** serial and branchy, and it gave ~0 bits anyway (finding 7).
- **Stencil/fluid predictors:** serial decode with no gain.
- **Per-step decompression in a diffusion loop:** multiplies decode cost by the number of steps.

**Systems-friendly ideas:** fixed-rate lattice/trellis codes, rotations, entropy coding at load time only, and mixed-precision bit allocation.
