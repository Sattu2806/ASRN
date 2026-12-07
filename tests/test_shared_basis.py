import torch
from compression import budget as bd
from compression.svd_initializer import low_rank, shared_basis
from experiments.synthetic import weight_group
from models.shared_basis import SharedBasisLinear


def test_full_rank_shared_basis_is_exact():
    ws = weight_group(4, 32, 48, 8, 0.5)
    sb = shared_basis(ws, 32)
    for i, w in enumerate(ws):
        assert torch.allclose(sb.weight(i), w, atol=1e-4)


def test_linear_matches_reconstructed_weight():
    ws = weight_group(3, 16, 24, 4, 0.9)
    sb = shared_basis(ws, 8)
    bias = torch.randn(16)
    lin = SharedBasisLinear(sb, 1, bias)
    x = torch.randn(5, 24)
    assert torch.allclose(lin(x), x @ sb.weight(1).T + bias, atol=1e-5)


def test_shared_beats_independent_when_subspace_is_shared():
    ws = weight_group(8, 64, 64, 8, 1.0)
    budget = bd.dense_params(64, 64, 8) // 8
    k = bd.shared_rank_for_budget(64, 64, 8, budget)
    r = bd.rank_for_budget(64, 64, 8, budget)
    sb = shared_basis(ws, k)
    e_sh = sum((w - sb.weight(i)).norm() for i, w in enumerate(ws))
    e_in = sum((w - a @ d).norm() for w, (a, d) in zip(ws, (low_rank(w, r) for w in ws)))
    assert e_sh < e_in


def test_budget_counts():
    assert bd.shared_params(10, 20, 3, 4) == 10 * 4 + 3 * 4 * 20
    assert bd.independent_params(10, 20, 3, 2) == 3 * 2 * 30


def test_low_rank_aw_full_rank_is_exact():
    from compression.svd_initializer import input_whitener, low_rank_aw
    w = torch.randn(12, 10)
    s = input_whitener(torch.randn(200, 10))
    a, d = low_rank_aw(w, 10, s)
    assert torch.allclose(a @ d, w, atol=1e-3)


def test_shared_input_basis_full_rank_exact():
    from compression.svd_initializer import shared_input_basis
    ws = [torch.randn(10, 8, dtype=torch.float64) for _ in range(3)]
    grams = [(lambda x: x.T @ x / 100)(torch.randn(100, 8, dtype=torch.float64)) for _ in range(3)]
    for g in (None, grams):
        b, cs = shared_input_basis(ws, 8, g)
        for w, c in zip(ws, cs):
            assert torch.allclose(c @ b, w, atol=1e-6)


def test_fit_group_respects_budget():
    from compression.factorize import METHODS, fit_group
    ws = [torch.randn(24, 16) for _ in range(4)]
    grams = [torch.eye(16) for _ in range(4)]
    for m in METHODS:
        _, params, _ = fit_group(m, ws, 0.5, grams)
        assert params <= 0.5 * 4 * 24 * 16


def test_rtn_8bit_close_and_bits():
    from compression.quantization import rtn
    m = torch.randn(8, 128)
    q, bits = rtn(m, 8)
    assert (q - m).abs().max() < 0.05 and bits == 8 * 128 * 8 + 8 * 2 * 16


def test_codebook_exact_when_enough_entries():
    from compression.codebook import quantize_group
    m = torch.tensor([[1., -1., 2., -2.], [3., 3., -3., -3.]])
    (q,), _ = quantize_group([m], [torch.ones(4)], bits=3, dim=1)
    assert torch.allclose(q, m, atol=1e-4)


def test_vector_codebook_beats_or_matches_scalar_at_same_bits_on_correlated_pairs():
    from compression.codebook import quantize_group
    x = torch.randn(256, 64)
    m = torch.stack([x, x + 0.05 * torch.randn_like(x)], -1).reshape(256, 128)  # adjacent pairs correlated
    (s,), _ = quantize_group([m], [torch.ones(128)], bits=2, dim=1)
    (v,), _ = quantize_group([m], [torch.ones(128)], bits=4, dim=2)  # same 2 bits/weight
    assert (v - m).norm() < (s - m).norm()
