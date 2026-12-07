import torch
from compression.adaptive import cluster_layers, fit_grouped, fit_shared, optimise_input_basis, rel_out_err
from compression.svd_initializer import shared_input_basis


def _data(n=4, out_f=12, in_f=10):
    g = torch.Generator().manual_seed(0)
    ws = [torch.randn(out_f, in_f, generator=g, dtype=torch.float64) for _ in range(n)]
    grams = []
    for _ in range(n):
        x = torch.randn(200, in_f, generator=g, dtype=torch.float64) * torch.linspace(0.1, 2, in_f, dtype=torch.float64)
        grams.append(x.T @ x / 200)
    return ws, grams


def test_optimised_basis_not_worse_than_init():
    ws, grams = _data()
    b0, c0 = shared_input_basis(ws, 4, grams)
    b, cs = optimise_input_basis(ws, grams, 4, steps=100)
    e0 = sum(rel_out_err(w, c @ b0, g) for w, c, g in zip(ws, c0, grams))
    e1 = sum(rel_out_err(w, c @ b, g) for w, c, g in zip(ws, cs, grams))
    assert e1 <= e0 + 1e-9


def test_budgets_respected():
    ws, grams = _data()
    budget = 4 * 12 * 10 // 2
    for rf in (0.0, 0.5):
        _, p = fit_shared(ws, grams, budget, optimise=False, residual_frac=rf)
        assert p <= budget
    _, p, groups = fit_grouped(ws, grams, budget, 2, similarity=True, optimise=False)
    assert p <= budget and sorted(sum(groups, [])) == [0, 1, 2, 3]


def test_cluster_layers():
    assert cluster_layers(6, 3) == [[0, 1], [2, 3], [4, 5]]
    aff = torch.tensor([[1, .9, 0, 0], [.9, 1, 0, 0], [0, 0, 1, .8], [0, 0, .8, 1.]])
    assert sorted(cluster_layers(4, 2, aff)) == [[0, 1], [2, 3]]
