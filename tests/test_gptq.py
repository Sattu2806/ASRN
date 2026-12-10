import numpy as np
import torch
from compression.gptq import gptq, rtn_fixed, watersic_steps
from compression.rans import decode, encode


def _data(rows=32, cols=64, n=2000, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, cols, generator=g, dtype=torch.float64) @ torch.randn(cols, cols, generator=g, dtype=torch.float64) * 0.3
    w = torch.randn(rows, cols, generator=g, dtype=torch.float64)
    return w, x, x.T @ x / n


def _err(x, w, q):
    return (x @ (w - q).T).pow(2).sum().item()


def test_gptq_beats_rtn_fixed():
    w, x, h = _data()
    q_g, _ = gptq(w, h, "fixed", bits=3, group=32)
    q_r = rtn_fixed(w, 3, 32)
    assert _err(x, w, q_g) < _err(x, w, q_r)


def test_gptq_fixed_levels():
    w, x, h = _data()
    q, _ = gptq(w, h, "fixed", bits=2, group=64)
    assert all(len(torch.unique(q[r])) <= 4 for r in range(q.shape[0]))


def test_uniform_symbols_reconstruct():
    w, x, h = _data()
    st = watersic_steps(h, 0.1)
    q, sym = gptq(w, h, "uniform", steps=st)
    assert torch.allclose(q, sym.double() * st[None], atol=1e-12)


def test_rans_roundtrip_near_entropy():
    s = np.random.default_rng(0).integers(-5, 6, size=(50, 400))
    blob, meta = encode(s)
    assert (decode(blob, meta).reshape(s.shape) == s).all()
    assert (len(blob) - meta["header"]) * 8 / s.size < np.log2(11) + 0.01
