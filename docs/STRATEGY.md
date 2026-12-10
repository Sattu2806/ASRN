# Strategy council: how to make ASRN (or its successor) beat established compression

**Date:** 2026-12-07 to 2026-12-10

**Process:** 10 independent expert agents. Round 1: each wrote a proposal. Round 2: each read all ten,
critiqued them, revised its own and voted. Full texts are in [`docs/council/`](council/) (`cNN-*.md` for
round 1, `cNN-*-r2.md` for round 2) and the shared brief is [`council/BRIEF.md`](council/BRIEF.md).

**Goal set by the owner:** at least 30–50% smaller than the best established technique at equal accuracy.
Any architecture or name change is allowed.

| # | member | specialty |
|---|---|---|
| c01 | quant | SOTA quantization (GPTQ, QuIP#, AQLM, QTIP) |
| c02 | infotheory | rate–distortion, entropy coding |
| c03 | sharing | cross-layer sharing, low-rank (the original ASRN bet) |
| c04 | training | QAT, distillation |
| c05 | generative | hypernetworks, seed/PRNG weight generators |
| c06 | systems | CPU inference, RAM, decode speed |
| c07 | sparsity | pruning, joint prune + quantize |
| c08 | geometry | rotations, lattices, trellis codes |
| c09 | skeptic | evaluation methodology |
| c10 | wildcard | first-principles: symmetries, new representations |

## 1. Verdict

**Probability that the combined plan reaches ≥30% smaller at equal accuracy, against a strong, equally trained baseline:**

| c01 | c02 | c03 | c04 | c05 | c06 | c07 | c08 | c09 | c10 | median |
|---|---|---|---|---|---|---|---|---|---|---|
| 10% | 12% | 12% | 20% | 10% | 15% | 10% | 15% | 10% | 12% | **12%** |

- **Against the baselines we have today** (int4 RTN/QAT, fp16 non-block params), ≥30% is *likely* (≈85%, c10).
  However, almost all of that gain comes from known techniques, so it is not the claim the owner wants.
- **Realistic gain against a strong baseline:** ≈20% (range 13–26%), from a new combination of
  published components.
- **Going past 30% needs a change to the function itself, not a better coder.** The candidates are
  a bigger model quantized harder (ViT-S at about 1.2–2 bits per weight) or a depth-shared architecture
  trained by distillation. Both need ImageNet-scale distillation on a GPU (the owner's RTX 5080).
  c02 estimates ~30% probability with such a lever added.

## 2. Unanimous conclusions

1. **Retire low-rank shared bases (the original ASRN core).** Pretrained ViT layers barely share
   weight content: adjacent-layer R² ≈ 0.02 (c05 probe). Rank reduction is devastating on ViT-Tiny,
   and our own runs confirm it (`results/sanity_asrn`: 75% params gives 0.17 top-1, 50% gives 0.006).
   What layers *do* share is input geometry, so sharing survives only as shared codebooks and
   entropy models, not shared bases.
2. **The strong baseline must be built before any claim.** Our current baselines are weak because of
   bugs in our recipe (c04):
   - scales are recomputed as absmax/qmax every pass instead of being learned (LSQ);
   - one grid level is wasted;
   - scale overhead is 0.25 bit per weight;
   - the training budget is about 0.1% of published recipes.

   The baseline B\* is GPTQ, with and without entropy coding, plus a fixed LSQ-QAT recipe.
   It must also have:
   - non-block params quantized to 6–8 bits *in every arm*, since they are 28% of a 2.9 MB model;
   - real encode→decode bytes;
   - a dev split separate from the test set;
   - an equal training budget for every method;
   - several seeds and McNemar tests.
3. **Gains that are refuted or capped:**
   - **Rotation:** it does not lower the entropy-coded rate at equal error (3.550 vs 3.569 bits per weight, c08).
   - **Lattice, vector and trellis codes:** the space-filling gain over entropy-coded scalar quantization is at most about 0.1–0.18 bit per weight.
   - **Neighbour prediction:** the fluid/PDE predictors and context coding give ≈0.
   - **Permutation symmetry:** worth only 0.3% of the file.
   - **SeedLM-style generators:** they lose to RTN on these weights.
   - **Pruning:** with entropy coding, pruning is already "priced in", because a pruned weight is just a zero symbol.
4. **Double counting found across proposals:**
   - six members each claimed the 0.25 bpw scale saving;
   - 0.39 of c02's 0.60 bpw comes from GPTQ error feedback, which the strong baseline already has;
   - trellis gains overlap with entropy coding.

## 3. The plan the council would bet on

The remaining novelty lies in a specific *combination*, each part of which is established:

| component | source | est. gain vs strong baseline |
|---|---|---|
| per-column, sensitivity-weighted steps with error feedback and entropy coding (WaterSIC-style) | WaterSIC (ICML'26), c02 measurement on our Grams | ≈0.18 bpw (waterfilling only; feedback is in the baseline) |
| cross-layer bit allocation by end-to-end KL / Fisher sensitivity | c01, c02, c10 | 0.1–0.3 bpw (hypothesis) |
| rate-penalised QAT (train weights to be cheap to code) | Oktay et al. 2020, ECQ, DiffQ, c04, c09 | 5–15% (hypothesis) |
| attention gauge canonicalisation (store Q/K and V/O per head in canonical form) | He, Flamich & Hernández-Lobato (NeurIPS'24), c10 | ≈5% of block weights (exact) |
| shared per-role codebooks / entropy models | c03 | small |

**Combined:** ≈0.65–0.75 bits per weight saved, about 20–26% of the whole model. The surviving form
of "ASRN" could keep its acronym under a new reading:
**A**daptive **S**ensitivity-allocated **R**ate-coded **N**etwork.

## 4. Ranked experiments (votes)

Every member ranked the first experiment #1 or #2.

1. **Strong-baseline + WaterSIC harness (no training, CPU, < 1 h).** Compare entropy-coded RTN,
   fixed-rate GPTQ, entropy-coded GPTQ and WaterSIC (each with and without rotation) at 2.0, 2.5 and
   3.0 bits per weight. Use real rANS bytes, int6–8 non-block params in every arm, and a dev split.
   This settles how big the real margin is.
2. **Cross-layer allocation:** measure per-layer KL sensitivity by noise injection, then water-fill
   bits across layers on top of the winner of #1.
3. **Equal-budget LSQ-QAT:** fixed-step QAT then coding, against rate-penalised QAT (3 λ, 3 seeds).
   Go only if ≥15% smaller at equal dev accuracy.
4. **Side check (≈10 min):** MobileViT-XXS / MobileNetV3 at int8 and int4 on ImageNetV2. A stock
   efficient architecture may already beat every compressed ViT-Tiny on size, RAM and latency.
5. **GPU follow-up if 1–3 stall near 20%:** ViT-S at ≈1.2–2 bits per weight with full distillation,
   compared with ViT-T at matched bytes.

**Success definition (c09):** at 1 point (0.618) and 3 points (0.598) below the original
ImageNetV2 top-1, the whole model must be ≤0.70× the strong baseline's bytes, shown with full
accuracy-vs-size curves.

**Systems requirement (c06):** report file bytes, peak RSS, batch-1 latency with 1 and 4 threads,
and load/decode time. Entropy coding is decoded once at load into a fixed-rate packed format, never
per inference step.

## 5. Evidence from our own runs since the council started

- **Lattice VQ** (`results/lattice_vq`, 2k-image ImageNetV2 subset, no training). Activation-aware E8
  slightly beats the integer grid: 0.512 vs 0.499 at 3.0 bits per weight, and 0.298 vs 0.267 at 2.5.
  This matches the predicted ≤0.1–0.18 bit cap and is within noise at 3 bits. D4 is no better than Z.
  Neighbour-context coding saves nothing (±0.01 bits per weight).
- **Retraining** (`results/step2_retrain`, same 2-epoch recipe): int4 goes 0.584 → 0.592; int3 goes
  0.178 → 0.440. The large int3 recovery supports c04's point that our scale and grid recipe, not
  low bit-width itself, caused most of the int3 collapse.
