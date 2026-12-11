# ASRN — Adaptive Shared-Representation Network

A research project on compact neural networks. The target per-layer weight representation is

    W_i = B · Q(C_i) + A_i · D_i

- **B**: a basis shared across layers
- **Q(C_i)**: per-layer coefficients compressed with learned codebooks
- **A_i·D_i**: a small low-rank correction, added only where needed

ASRN combines existing techniques (Basis Sharing, codebook/vector quantization, SVDQuant-style
low-rank residuals, distillation). Whether the combination is an improvement is an open,
experimental question.

## Roadmap

| # | Experiment | Status |
|---|---|---|
| 1 | Shared-basis engine | **done** — synthetic (`exp1_shared_basis.py`) and pretrained ViT (`exp1_vit.py`) |
| 2 | Learned codebooks | **done** (`exp2_codebooks.py`) |
| 3 | Adaptive precision | todo |
| 4 | Low-rank residual correction | todo |
| 5 | Teacher-guided training (distillation) | todo |
| 6 | Packed-weight inference engine | todo |

## Layout

```
models/        shared_basis.py (SharedBasis, SharedBasisLinear)
compression/   svd_initializer.py, factorize.py, budget.py, metrics.py
experiments/   synthetic.py, exp1_shared_basis.py, vit_data.py, exp1_vit.py
training/ runtime/ configs/   (later experiments)
tests/         pytest suite
results/       experiment outputs
```

## Run

```bash
pip install -r requirements.txt   # CPU torch: --index-url https://download.pytorch.org/whl/cpu
python -m pytest -q tests
python -m experiments.exp1_shared_basis          # writes results/exp1/results.{md,json}
./get_data.sh                                    # all datasets into ./data (see below)
python -m experiments.exp1_vit --data data/imagenette2-320   # writes results/exp1_vit/
python -m experiments.exp2_codebooks --data data/imagenette2-320   # writes results/exp2_codebooks/
python -m experiments.compare --data data/imagenette2-320          # original vs best variants, all val images
python -m experiments.benchmark                                     # Step-1 benchmark (before retraining)
python -m experiments.exp3_adaptive --data data/imagenette2-320    # writes results/exp3_adaptive/ (~1 h on CPU)
```

## Experiment 1 — results (synthetic weights)

Setup: 12 layers of 256×256, compared at equal parameter budgets (10/25/50% of dense).
`shared frac` controls how much of each layer lives in a common subspace (0 = none).
The errors are relative: weight error is ‖W−Ŵ‖/‖W‖, output error is ‖X(W−Ŵ)ᵀ‖/‖XWᵀ‖.
Methods with `-aw` are fitted to layer outputs on anisotropic inputs instead of to raw weights.
The full table is in `results/exp1/results.md`.

Findings:
1. **Weight error**: the shared basis beats per-layer SVD once layers share structure
   (frac ≥ 0.5, budgets of 25% or more). At frac 0.9 and a 25% budget the error drops from 0.57 to 0.36.
   With no shared structure, sharing is worse, as expected.
2. **Output error**: here the shared basis loses. With a fair activation-aware baseline,
   independent-aw beats shared-aw in every setting tested (e.g. 0.21 vs 0.23 at frac 0.9 and a 25% budget,
   0.22 vs 0.42 at frac 0). Activation-awareness acts on the *input* side, but this basis is shared on
   the *output* (column) side, and each layer's inputs differ.
3. Implication for Experiment 2 onward: try sharing an input-side basis (W_i ≈ C_i·B), and
   whitening per group, before adding codebooks. These numbers come from synthetic data. Validate on
   real pretrained weights (small ViT/Transformer) before drawing conclusions.

## Experiment 1b — pretrained ViT-Tiny, no training

Model: `vit_tiny_patch16_224.augreg_in21k_ft_in1k` (timm). Its 48 block linears
(5.3M weights) are grouped by role across all 12 blocks: qkv, proj, fc1, fc2. Each group is
compressed and written back into the model, with no fine-tuning. Calibration uses input Grams
from 256 Imagenette train images. Evaluation uses 1000 held-out val images, with 1000-way top-1.
The uncompressed model scores **0.779**. The full table is in `results/exp1_vit/results.md`.

Methods: `independent` uses a per-layer SVD. `shared-out` uses W_i ≈ B·C_i, with the basis
shared on the output side. `shared-in` uses W_i ≈ C_i·B, with the basis shared on the input side.
The `-aw` variants are fitted to layer outputs using the calibration activations.

Average layer-output error (lower is better), and top-1 with every group compressed:

| budget | method | qkv | proj | fc1 | fc2 | top-1 |
|---|---|---|---|---|---|---|
| 50% | independent-aw | **0.348** | 0.358 | **0.342** | 0.390 | 0.151 |
| 50% | shared-out-aw | 0.453 | 0.488 | 0.445 | 0.506 | 0.000 |
| 50% | shared-in-aw | 0.379 | 0.369 | 0.382 | **0.370** | 0.020 |
| 75% | independent-aw | 0.232 | 0.243 | **0.218** | 0.258 | 0.525 |
| 75% | shared-in-aw | 0.232 | **0.231** | 0.233 | **0.249** | **0.527** |

Findings:
1. **Real ViT weights are close to full rank.** Even at 75% of the original size, plain SVD
   (fitted to the weights alone) destroys the model: top-1 drops to 0.005. Activation-aware fitting
   is essential, and with it the model keeps 0.53 top-1. Low-rank compression alone, without
   fine-tuning, cannot reach the large size reductions ASRN is aiming for.
2. **Output-side sharing (the original ASRN `B·C_i`) is the worst method here** at every budget.
3. **Input-side sharing works better.** `shared-in-aw` ties per-layer SVD end-to-end at 75%.
   It beats per-layer SVD for `fc2` at every budget, and for `proj` at 50% and 75%. It loses for
   `qkv` and `fc1` at low budgets. So the gain from cross-layer sharing depends on the layer's
   role, which suggests choosing the method per group.
4. Next steps: choose the method and rank per group, add Experiment 4's low-rank residual
   (W ≈ C_i·B + A_i·D_i), and add the sensitivity-based budget allocation from Experiment 3.
   Short distillation (Experiment 5) will likely be needed to recover accuracy at budgets below 75%.

## Experiment 2 — learned codebooks (pretrained ViT-Tiny, no training)

Every grouped block linear is quantized and written back into the model. Size counts every
stored bit: indices, fp16 scales and fp16 codebooks. The uncompressed model scores top-1 **0.779**
with 10.6 MB of block weights at fp16. The full table is in `results/exp2_codebooks/results.md`.

| method | bits/weight | size | top-1 |
|---|---|---|---|
| uniform 8-bit (`rtn-8`) | 8.25 | 5.47 MB | 0.781 |
| uniform 4-bit (`rtn-4`) | 4.25 | 2.82 MB | **0.734** |
| scalar codebook, 16 values (`km-4`) | 4.06 | 2.70 MB | 0.664 |
| uniform 3-bit (`rtn-3`) | 3.25 | 2.16 MB | 0.264 |
| scalar codebook, 8 values (`km-3`) | 3.06 | 2.03 MB | 0.441 |
| **vector codebook, pairs, 64 entries (`vq-d2-6`)** | 3.06 | 2.03 MB | **0.623** |
| vector codebook, pairs, 32 entries (`vq-d2-5`) | 2.56 | 1.70 MB | 0.240 |
| vector codebook, quads, 256 entries (`vq-d4-8`) | 2.07 | 1.38 MB | 0.121 |
| ASRN: shared basis (75%) + 4-bit codebooks | 3.06 | 2.03 MB | 0.012 |
| ASRN: shared basis (100%) + 3-bit codebooks | 3.06 | 2.03 MB | 0.004 |

Findings:
1. **At about 3 bits per weight, learned vector codebooks win clearly.** Pairs of weights sharing one
   6-bit index keep 62% top-1, compared with 44% for a scalar codebook and 26% for uniform rounding
   at the same size. Vector quantization captures correlations between neighbouring weights.
2. **At 4 bits, uniform rounding beats the scalar codebook** (73% vs 66%). Rounding uses a scale for
   every 64 weights, while the codebook uses one per row, so finer scales matter more than learned
   levels at this bit-width. This was not a fair test of codebooks. Adding group scales to the
   codebook is a next step.
3. **One codebook shared across all 12 layers costs little** (66.5% vs 66.4% at 4 bits, 38% vs 44% at
   3 bits), so codebook storage can be shared almost for free.
4. **Stacking the Step-1 shared basis with codebooks fails** (≈1% top-1). The errors compound: the
   basis already loses about 25% of output fidelity, and quantizing small basis and coefficient
   matrices adds more on top. With no training, the ASRN combination is worse than either part alone.
5. Below about 2.5 bits per weight everything collapses without training. Reaching ASRN's targets
   will therefore need quantization-aware fine-tuning or distillation (Step 5). That step is also
   where the shared basis and the codebooks could be learned jointly instead of stacked after the fact.

## Experiment 3 — output-optimised, residual and grouped shared bases (pretrained ViT-Tiny)

Real activations, no training. Every method stays within the parameter budget, with exact
counts of all bases, coefficients and residuals in `results/exp3_adaptive/results.md`.
The output-side shared basis is already the exact optimum of Σ‖Xᵢ(Wᵢ−BCᵢ)‖² via SVD, so
optimisation here targets the input-side basis, which Step 1 fitted only approximately.

Average layer-output error per role, and top-1 with every group compressed (uncompressed: 0.779):

| budget | method | qkv | proj | fc1 | fc2 | top-1 |
|---|---|---|---|---|---|---|
| 75% | independent-aw (per layer) | 0.232 | 0.243 | 0.218 | 0.258 | 0.525 |
| 75% | shared-in-aw (Step 1) | 0.232 | 0.231 | 0.233 | 0.249 | 0.527 |
| 75% | shared-in-opt (directly optimised) | 0.223 | 0.210 | 0.221 | 0.210 | 0.471 |
| 75% | opt + 25% residual | 0.224 | 0.226 | 0.222 | 0.234 | 0.491 |
| 75% | **2 bases, contiguous halves** | **0.215** | **0.207** | **0.211** | **0.208** | **0.586** |
| 75% | 4 bases, contiguous | 0.215 | 0.211 | 0.209 | 0.207 | 0.507 |
| 75% | 8 bases, contiguous | 0.222 | 0.225 | 0.209 | 0.214 | 0.569 |
| 75% | 2 bases, similarity-clustered | 0.215 | 0.205 | 0.227 | 0.212 | 0.409 |
| 50% | independent-aw | 0.348 | 0.358 | 0.342 | 0.390 | **0.151** |
| 50% | 4 bases, contiguous | **0.339** | **0.322** | **0.341** | **0.315** | 0.108 |

Findings:
1. **First real-model win for sharing.** At 75%, two shared bases (blocks 0–5 and 6–11) give lower
   output error than per-layer SVD for every role (by 7–19%) and higher top-1 (58.6% vs 52.5%).
   At 50%, grouped bases still give lower layer error for every role, but end-to-end top-1 is lower.
2. **Directly optimising the basis lowers layer error** for every role and budget compared with
   Step 1's approximate fit, so the objective you proposed works as intended.
3. **Lower layer error does not reliably mean higher accuracy.** For example, shared-in-opt has lower
   error than independent-aw everywhere at 75%, yet lower top-1. Each layer is fitted on its own,
   so errors that compound through the network are not controlled. Top-1 on 1000 images also carries
   about ±1.5 points of noise. Accuracy claims need a joint, end-to-end objective (distillation)
   and a larger evaluation set.
4. **Per-layer residuals did not beat spending the same budget on a bigger shared basis.**
5. **Clustering by similarity was worse than simple contiguous groups.** Adjacent blocks share the
   most useful structure, and contiguous groups also keep errors from spreading across distant
   layers. The 2/4/8-group trend is not monotonic, so the number of groups needs tuning per budget.
6. Conclusion: adaptive, activation-aware sharing is a real but modest effect, worth a few points
   at 75% with no training. The next step is to make the objective end-to-end, by distilling
   against the original model, to see whether the per-layer gains turn into accuracy gains.

## Original vs compressed — head-to-head (all 3925 val images)

`experiments/compare.py`; full table in `results/compare/results.md`. Sizes cover the whole
model: everything outside the block linears (embeddings, norms, biases, head) is kept at fp16.

| variant | size | top-1 (95% CI) | agrees with original |
|---|---|---|---|
| original fp32 | 22.9 MB | 0.791 ± 0.013 | 100% |
| int8 | 6.3 MB | 0.792 ± 0.013 | 99.5% |
| int4 | 3.6 MB | 0.758 ± 0.013 | 85.2% |
| vector codebook ~3 bit | 2.9 MB | 0.617 ± 0.015 | 66.8% |
| per-layer low-rank 75% | 8.8 MB | 0.516 ± 0.016 | 51.8% |
| ASRN 2 shared bases 75% | 8.8 MB | 0.591 ± 0.015 | 59.8% |

- The ASRN win from Exp 3 holds on 4× more images: +7.5 points over per-layer low-rank at
  the same size, which is well outside the confidence intervals.
- But plain quantization is far ahead on size/accuracy. int4 is 2.4× smaller than ASRN-75 and
  17 points more accurate. Without retraining, factorisation (shared or not) is not competitive
  with quantization on this model. To be useful, ASRN must combine with quantization *and*
  recover accuracy through training (Step 5).

## Retraining plan — Step 1: fair data and 1000-class evaluation

- **Retraining data** (`data/prepared/distill`): 12,000 mini-ImageNet images, 120 per class over
  100 classes. They are unlabeled, because the original model provides the targets. None are
  Imagenette or evaluation images.
- **Main test:** ImageNetV2 (10,000 new images, all 1000 classes). It catches a model that
  improves on a few classes while getting worse on the rest.
- **Also reported:** agreement and KL divergence with the original model on 2,000 held-out
  images, plus Imagenette top-1 for continuity.
- **Calibration activations now come from the retraining set**, not from Imagenette.
- Commands: `./get_data.sh`, then `python -m experiments.benchmark`. The full table is in
  `results/benchmark/results.md`.

Before retraining (ImageNetV2 top-1, ±0.01):

| variant | size | V2 top-1 | agrees with original | Imagenette top-1 |
|---|---|---|---|---|
| original fp32 | 22.9 MB | 0.628 | 100% | 0.791 |
| int8 | 6.3 MB | 0.628 | 98.6% | 0.792 |
| int4 | 3.6 MB | 0.584 | 77.4% | 0.758 |
| int3 | 3.0 MB | 0.178 | 20.1% | 0.257 |
| vector codebook ~3 bit | 2.9 MB | 0.458 | 55.6% | 0.608 |
| per-layer low-rank 75% | 8.8 MB | 0.136 | 15.3% | 0.226 |
| ASRN 2 shared bases 75% | 8.8 MB | 0.201 | 22.6% | 0.251 |

**Important correction to Experiments 1–3:** the low-rank and ASRN results there were
inflated. Their activations were calibrated on Imagenette *train* images, the same 10 classes
they were then tested on. With calibration on unrelated images, ASRN-75 on Imagenette drops
from 0.591 to 0.251, and per-layer low-rank from 0.516 to 0.226. Quantization barely moves
(vector codebook: 0.617 to 0.608), because it depends far less on calibration data.
The relative ranking still holds (ASRN beats per-layer low-rank, 0.201 vs 0.136 on V2), but
factorisation is much more fragile than it looked, and further behind int4.

Targets for Step 2 (retraining): at ~3.6 MB, beat **retrained** int4. At ~2.9 MB, beat retrained
int3 and the vector codebook.

## Parallel tracks (2026-12-07) — results

All console output is in `logs/`, with an index in `EXPERIMENT_LOG.md`.

- **ASRN collapse investigation** (`results/sanity_asrn`). This is not a bug: the full-rank shared
  basis reproduces the original exactly. The damage comes from rank reduction (75% → 0.17 top-1,
  50% → 0.006). Separately, 4-bit *coefficients* (0.47) are worse than 4-bit weights (0.585).
- **Flow / PDE weight predictor** (`results/flow_predictor`). Advection-diffusion row prediction is
  worse than no prediction (−1.25 dB). A learned stencil gives ≈0 dB, or ≤0.4 dB after reordering
  rows, which costs more to store than it saves. Closed-loop coding at 3 bits per weight ties direct
  entropy-coded quantization (0.543 vs 0.541). Weight matrices have no spatial locality.
- **Lattice VQ** (`results/lattice_vq`). E8 is about 1–3 points better than the integer grid at an
  equal entropy-coded rate (3.0 b/w: 0.512 vs 0.499; 2.5 b/w: 0.298 vs 0.267). This is close to the
  theoretical cap. Neighbour-context coding gives ≈0 gain. An earlier run was aborted because its
  coder ignored the D4/E8 parity structure; its log is kept, marked ABORTED.
- **Strong new baseline found in passing:** entropy-coded uniform scalar quantization at 3 bits per
  weight reaches ≈0.54 (2k subset) with no training. That is far above fixed-rate int3 (0.178) and
  the pairwise codebook (0.46).
- **Retraining contest** (`results/step2_retrain`): int4 0.584 → **0.592**, int3 0.178 → **0.440**.
  The ASRN runs were cut off by a time limit and have been relaunched.

## Strategy council (10 expert agents, 2 rounds) — see [docs/STRATEGY.md](docs/STRATEGY.md)

The council unanimously recommends three things:
- **Retire low-rank shared bases.**
- **Build a properly strong baseline first.** That means GPTQ, with and without entropy coding, plus
  a fixed LSQ-QAT recipe, and 6–8-bit non-block params in every arm.
- **Pursue sensitivity-allocated, entropy-coded quantization with rate-penalised training.**

The council expects about a 20% gain over a strong baseline. The median estimated chance of reaching
the owner's ≥30% target is 12%. Going past 30% likely needs a change to the function itself, such as a
bigger model compressed harder or a depth-shared architecture trained on a GPU.

## Strong baseline + WaterSIC-style quantizer (ViT-Tiny, no training)

`experiments/strong_baseline.py` (log `logs/2026-12-10_1544_strong_baseline.log`, table `results/strong_baseline/results.md`).
First step of the council plan (`docs/STRATEGY.md`): honest baselines and real coded bytes. All 48 block
linears are compressed; the rest of the model is identical in every arm (patch-embed + head int8, rest fp16:
0.421 MB). Entropy-coded sizes are real `constriction` range-coder bytes (tables and per-column fp16 steps
counted, decode round-trip checked). Calibration: 256 distillation images. ImageNetV2 = first 2000 images.

| method | 1.92 MB | 2.25 MB | 2.58 MB | 3.24 MB |
|---|---|---|---|---|
| RTN, fixed bits + group-64 scales | 0.004 | – | 0.378 | 0.591 |
| GPTQ, fixed bits + group-64 scales | 0.018 | – | 0.464 | 0.613 |
| RTN, entropy-coded | – | – | 0.562 | – |
| GPTQ, entropy-coded (one step/matrix) | 0.283 | 0.518 | 0.585 | – |
| **WaterSIC-style** (GPTQ, step_j ∝ U_jj, entropy-coded) | **0.363** | **0.547** | **0.589** | **0.616** |

Size needed to match a baseline's held-out KL (log-KL interpolated along the WaterSIC curve):

| baseline | its size | WaterSIC size at equal KL | smaller by |
|---|---|---|---|
| GPTQ 4-bit (KL 0.124) | 3.24 MB | 2.67 MB (3.39 bpw) | **18%** (20% of block weights) |
| RTN 4-bit (KL 0.196) | 3.24 MB | 2.49 MB (3.12 bpw) | 23% |
| GPTQ 3-bit (KL 0.711) | 2.58 MB | 2.07 MB (2.48 bpw) | 20% |

Findings:
1. **Entropy coding is the big lever.** At 2.58 MB, coded GPTQ gets 0.585 against 0.464 for fixed 3-bit GPTQ.
   A uniform grid plus a range coder beats a fixed 8-level grid with group scales by a wide margin.
2. **Per-column steps ∝ U_jj help on top**, most at low rate: at 1.92 MB 0.363 vs 0.283; at equal size, dev KL is
   20–32% lower than coded GPTQ.
3. **Against the strongest no-training baseline (GPTQ int4) the gain is ≈18–20% fewer bytes at equal quality.**
   That is real, but short of the 30–50% target. Top-1 on 2000 images has ±0.02 noise, so the KL numbers are
   the sharper comparison.
4. Below ≈2.25 bpw everything collapses without training (WaterSIC at 2.0 bpw gives 0.123).
5. The fixed 0.421 MB "rest of model" is now 16% of the 2.67 MB file, so compressing it is the next cheap win.

Next levers (no training): cross-layer rate allocation by output-KL sensitivity (currently every matrix gets
the same bpw), sequential (quantized-input) GPTQ statistics, coded embedding and head, column-bucket coding
contexts. Then the same harness on ViT-S/B, then QAT.

## No-training levers: cross-layer KL allocation, coded embedding/head, sequential grams

`experiments/allocate.py` (log `logs/2026-12-10_1636_allocate.log`, table `results/allocate/results.md`).
**Every parameter is now counted.** The previous section left out the block biases and LayerNorms (0.06 MB, the
same for every arm). Embedding and head are coded like every other layer; pos_embed is int8.
Per-layer sensitivity: each of the 50 layers is quantized alone at 2.5 and 3.5 bpw, giving the output KL on
128 distillation images. Model KL_l(r) = a_l·2^(−2r), fixed slope. (Fitting the slope from two noisy points starved
layers into the <2 bpw cliff in a 16-image smoke test, so the slope is fixed.) Rates are clipped to [2.25, 6].

| arm | size (MB) | V2 top-1 | dev KL |
|---|---|---|---|
| GPTQ int4 g64, emb/head int8 | 3.264 | 0.6045 | 0.138 |
| GPTQ int4 g64, everything int4 | 3.102 | 0.6010 | 0.148 |
| WaterSIC uniform 2.5 / 3.0 / 3.5 bpw | 1.876 / 2.232 / 2.591 | 0.460 / 0.567 / 0.589 | 0.744 / 0.261 / 0.117 |
| + KL allocation | 1.875 / 2.232 / 2.590 | 0.469 / 0.574 / **0.605** | 0.688 / 0.223 / **0.101** |
| + KL allocation + sequential grams | 1.875 / 2.232 / 2.590 | 0.473 / 0.578 / 0.604 | 0.667 / 0.238 / 0.098 |

Size at the KL of the best GPTQ int4 (log-KL interpolated, 3.0–3.5 bpw):

| method | size at KL 0.148 | vs GPTQ int4 (3.10 MB) |
|---|---|---|
| WaterSIC uniform | 2.49 MB | −20% |
| + KL allocation | **2.42 MB** | **−22%** (−25% vs GPTQ with int8 emb/head) |
| + allocation + sequential | 2.43 MB | −22% |

At 2.59 MB the allocated quantizer beats GPTQ int4 on top-1 (0.605 vs 0.601) and KL (0.101 vs 0.148) while being
16.5% smaller. KL allocation is worth 8–15% lower KL at equal size. Sequential grams help at 2.5 bpw but not
consistently above it. **Status: about 22–25% fewer bytes than GPTQ int4 at equal quality, with no training.**
The 30% target needs the next stage: rate-aware QAT and distillation on top (GPU).

## A. ASRN retraining on GPU — completed (2026-12-11)

`experiments/step2_retrain.py --variants asrn-0.5-c8-b8 asrn-0.75-c4-b8 asrn-0.5-c6-b8 --epochs 2 --lr 1e-4 --skip-before --device cuda`
(log `logs/2026-12-11_2042_step2_retrain_asrn_gpu.log`, table `results/step2_retrain/results.md`). Same recipe as the
int4/int3 rows: 2 epochs of quantization-aware distillation on the 12k unlabeled images. Run on an RTX 5070 Laptop GPU:
5.3 min per variant, where the cloud CPU had hit its 2 h limit. No device bug: every QAT parameter lives in a
registered submodule, so `.to(cuda)` moves it, and `training/qat.py` needed no change.

| variant | size (MB) | V2 top-1 after (10k) | V2 top-5 | agrees with original (V2) | held-out agree | Imagenette |
|---|---|---|---|---|---|---|
| int4 (retrained) | 3.64 | **0.592** | 0.822 | 78.8% | 88.7% | 0.753 |
| asrn-0.5-c8-b8 | 3.49 | 0.067 | 0.204 | 7.3% | 58.5% | 0.096 |
| asrn-0.75-c4-b8 | 3.32 | 0.217 | 0.508 | 25.7% | 72.6% | 0.355 |
| int3 (retrained) | 2.97 | **0.440** | 0.710 | 54.1% | 79.3% | 0.605 |
| asrn-0.5-c6-b8 | 2.96 | 0.065 | 0.199 | 7.2% | 58.3% | 0.087 |

Findings:
1. **ASRN fails even with retraining.** The best variant (0.217 at 3.32 MB) is half of retrained int3, which is
   smaller (2.97 MB, 0.440), and a third of int4. The 50%-rank variants do not recover at all (≈0.07).
2. **Retraining makes ASRN specialise.** On held-out images of the 100 retraining classes, ASRN agrees with the original
   58–73% of the time; on all 1000 ImageNetV2 classes, only 7–26%. The rank-reduced basis is re-learned for the 100
   classes it sees and the other 900 are forgotten. int4 shows the same effect only mildly (88.7% vs 78.8%).
3. Conclusion: the low-rank shared basis is retired, as the strategy council recommended. Its accuracy is now measured
   with training, not just predicted.

## B. Does the no-training gain grow with model size? ViT-Tiny → ViT-S → ViT-B (2026-12-11)

The same two harnesses on `vit_small_patch16_224.augreg_in21k_ft_in1k` (22.1M params) and
`vit_base_patch16_224.augreg2_in21k_ft_in1k` (86.6M params). Logs: `logs/2026-12-11_*_{strong_baseline,allocate}_vit{s,b}.log`;
tables: `results/{strong_baseline,allocate}_vit{s,b}/results.md`; equal-KL analysis: `experiments/equal_kl.py`
(log `logs/2026-12-11_2326_equal_kl.log`; it reproduces the ViT-Tiny numbers above exactly).
Forward passes (evaluation, Grams, sensitivity) ran on the GPU in full fp32 (TF32 off). The quantizer math stayed
float64 on the CPU, and the Grams are accumulated in float64 on the CPU. The ViT-S baselines reproduce bit-for-bit
from an earlier CPU-gram run. ViT-S per-layer sensitivities (`sensitivity.json`) were reused from the first, interrupted
run of the same code (all 50 layers were complete). Same evaluation sets as ViT-Tiny: ImageNetV2 first 2000 (±0.02)
and held-out distill_val.

**Main result: size at GPTQ int4's dev KL** (everything counted, `allocate`; log-KL interpolated between rates):

| model | fp16 V2 top-1 | GPTQ int4 (all int4) | WaterSIC uniform | + KL allocation | + allocation + sequential grams |
|---|---|---|---|---|---|
| ViT-Tiny | 0.624 | 3.10 MB, top-1 0.601, KL 0.148 | 2.49 MB, −19.9% | 2.42 MB, **−22.1%** | 2.43 MB, −21.8% |
| ViT-S | 0.711 | 11.84 MB, top-1 0.692, KL 0.040 | 10.25 MB, −13.5%* | 9.33 MB, **−21.2%** | 9.32 MB, −21.3% |
| ViT-B | 0.757 | 46.24 MB, top-1 0.750, KL 0.016 | 38.79 MB, −16.1%* | 34.95 MB, **−24.4%** | 34.49 MB, −25.4% |

\* extrapolated: uniform WaterSIC at 3.5 bpw is still above the baseline KL.
Against GPTQ with int8 embedding/head the savings are −25.0% / −21.6% / −24.0% (allocation).

Block linears only (`strong_baseline`, embed/head int8 in every arm; WaterSIC vs GPTQ int4 g64 at equal KL):
ViT-Tiny **−17.6%** (2.67 vs 3.24 MB), ViT-S **−16.7%** (10.09 vs 12.12 MB), ViT-B **−20.4%** (37.24 vs 46.79 MB).

ViT-B, selected arms (full tables in `results/`):

| arm | size (MB) | V2 top-1 | dev KL |
|---|---|---|---|
| fp16 | 171.54 | 0.757 | 0.0002 |
| GPTQ int4 g64 (all int4) | 46.24 | 0.750 | 0.0163 |
| GPTQ int3 g64 (blocks) | 36.18 | 0.736 | 0.0453 |
| entropy-coded GPTQ 3.25 bpw (blocks) | 36.18 | 0.755 | 0.0133 |
| WaterSIC 3.25 bpw (blocks) | 36.22 | 0.754 | 0.0102 |
| WaterSIC + allocation 3.5 bpw | 38.21 | 0.754 | 0.0116 |
| WaterSIC + allocation + seq 3.0 bpw | 32.80 | 0.755 | 0.0191 |
| WaterSIC + allocation 2.5 bpw | 27.39 | 0.750 | 0.0341 |
| WaterSIC 2.0 bpw (blocks) | 22.92 | 0.724 | 0.0939 |

Findings:
1. **The gain does not grow much with model size.** At equal KL the saving against GPTQ int4 is 22% (Tiny), 21% (S)
   and 24–25% (B). B is a few points better, but the trend is not monotonic and stays well short of 30%. The
   block-only comparison shows the same pattern: 18% / 17% / 20%.
2. **Bigger models are much more robust to quantization.** GPTQ int4's KL falls from 0.148 (Tiny) to 0.040 (S) and
   0.016 (B), which makes "equal KL" a harder target. That is why the KL-based saving stays flat even though ViT-B
   looks spectacular on top-1. At 27.4 MB (−41%) the allocated quantizer ties GPTQ int4's top-1 (0.750), but with
   twice its KL. Top-1 alone (±0.02) would overstate the gain, so the KL number is the honest one.
3. **KL allocation matters more on larger models.** Uniform → allocated gains: Tiny 20 → 22%, S 14 → 21%, B 16 → 24%.
   With embedding and head coded at the same low rate, uniform WaterSIC is worse than the block-only arms (e.g.
   ViT-B 3.5 bpw: KL 0.017 at 38.2 MB vs 0.010 at 36.2 MB). Allocation gives those layers the bits they need.
4. Sequential (quantized-input) Grams change the result by ≤1 point. That is within noise, as on ViT-Tiny.
5. Failures on the way (all logged in `EXPERIMENT_LOG.md`): the first ViT-B `allocate` run stalled because it
   accumulated Grams in float64 on the GPU (consumer GPUs run fp64 at 1/64 speed) and was killed. Running all five jobs
   at once also exhausted the 32 GB of RAM, mostly through Windows DataLoader worker processes. Both problems were fixed
   and every run was redone from scratch.

**Status:** no-training, entropy-coded, KL-allocated quantization gives a stable ≈21–25% saving over GPTQ int4 at
equal quality, across a 15× range of model size. Reaching 30% needs training (rate-aware QAT of the quantized model,
not the low-rank basis; see A), which is now practical on this GPU.
