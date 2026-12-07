import torch
from lattice.entropy import static_bits
from lattice.lattices import nearest_d, nearest_e8, quantize


def test_d4_points_have_even_sum_and_are_nearest():
    x = torch.randn(2000, 4) * 3
    q = nearest_d(x)
    assert ((q.sum(1) % 2) == 0).all()
    # brute force over a neighbourhood of candidates
    base = x.floor()
    offs = torch.cartesian_prod(*[torch.tensor([-1., 0., 1., 2.])] * 4)
    cands = base[:, None, :] + offs[None]
    cands = cands[:, (cands.sum(-1) % 2 == 0).all(0)] if False else cands
    d = (cands - x[:, None]).pow(2).sum(-1)
    d[(cands.sum(-1) % 2) != 0] = float("inf")
    assert torch.allclose(d.min(1).values, (q - x).pow(2).sum(1), atol=1e-5)


def test_e8_membership_and_better_than_d8():
    x = torch.randn(5000, 8) * 2
    q = nearest_e8(x)
    frac = q - q.floor()
    assert ((frac == 0).all(1) | (frac == 0.5).all(1)).all()
    assert ((q.sum(1) % 2) == 0).all()
    assert (q - x).pow(2).sum(1).mean() <= (nearest_d(x) - x).pow(2).sum(1).mean()


def test_static_bits_uniform_and_context():
    s = torch.arange(1024) % 4
    assert abs(static_bits(s, table_bits=0) - 2048) < 1e-6
    assert static_bits(s, ctx=s, table_bits=0) < 1e-6  # fully predictable from context


def test_quantize_roundtrip_fine_step():
    m = torch.randn(8, 64, dtype=torch.float64)
    for lat in ("z1", "d4", "e8"):
        deq, coords, n = quantize(m, lat, step=1e-3)
        assert (deq - m).abs().max() < 1e-2 and n == 8
