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
| 1 | Shared-basis engine | **done** (`experiments/exp1_shared_basis.py`) |
| 2 | Learned codebooks for coefficients | todo |
| 3 | Adaptive precision | todo |
| 4 | Low-rank residual correction | todo |
| 5 | Teacher-guided training (distillation) | todo |
| 6 | Packed-weight inference engine | todo |

## Layout

```
models/        shared_basis.py (SharedBasis, SharedBasisLinear)
compression/   svd_initializer.py, budget.py, metrics.py
experiments/   synthetic.py, exp1_shared_basis.py
training/ runtime/ configs/   (later experiments)
tests/         pytest suite
results/       experiment outputs
```

## Run

```bash
pip install -r requirements.txt   # CPU torch: --index-url https://download.pytorch.org/whl/cpu
python -m pytest -q tests
python -m experiments.exp1_shared_basis          # writes results/exp1/results.{md,json}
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
