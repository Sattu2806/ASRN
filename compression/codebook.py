"""Learned codebooks: weighted k-means scalar and vector quantization of weight matrices.

A matrix is stored as
  * one fp16 scale per row (rows are normalised to unit RMS first),
  * a codebook of `2**bits` entries, each `dim` values long (fp16), possibly shared by several matrices,
  * one `bits`-bit index per block of `dim` consecutive values in a row.
Effective bits per weight ≈ bits / dim, plus the scale and codebook overheads.
K-means is weighted by each element's importance (per-column input energy, from activations),
so the codebook spends its entries where the layer's output is most sensitive.
"""
from __future__ import annotations
import torch


def _blocks(m: torch.Tensor, colw: torch.Tensor, dim: int):
    rows, cols = m.shape
    assert cols % dim == 0
    scale = m.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-12)
    v = (m / scale).reshape(-1, dim)
    w = (colw.expand(rows, cols) * scale.pow(2)).reshape(-1, dim)
    return v, w, scale


def kmeans(v: torch.Tensor, w: torch.Tensor, k: int, iters: int = 25, seed: int = 0,
           chunk: int = 1 << 16) -> tuple[torch.Tensor, torch.Tensor]:
    """Weighted k-means: minimise sum_n sum_e w[n,e] (v[n,e] - c[a_n, e])^2. Returns (codebook, assignments)."""
    g = torch.Generator().manual_seed(seed)
    v, w = v.double(), w.double()
    n, d = v.shape
    k = min(k, n)
    if d == 1:  # quantile init is far better than random for scalars
        c = torch.quantile(v[torch.randperm(n, generator=g)[:200_000], 0],
                           torch.linspace(0, 1, k + 2, dtype=torch.float64)[1:-1]).unsqueeze(1)
    else:
        c = v[torch.randperm(n, generator=g)[:k]].clone()
    for _ in range(iters):
        a = assign(v, w, c, chunk)
        num = torch.zeros_like(c).index_add_(0, a, v * w)
        den = torch.zeros_like(c).index_add_(0, a, w)
        empty = den.sum(1) == 0
        c = torch.where(den > 0, num / den.clamp_min(1e-30), c)
        if empty.any():  # re-seed dead centroids on random points
            c[empty] = v[torch.randint(0, n, (int(empty.sum()),), generator=g)]
    return c, assign(v, w, c, chunk)


def assign(v, w, c, chunk=1 << 16):
    out = torch.empty(len(v), dtype=torch.long)
    for i in range(0, len(v), chunk):
        vi, wi = v[i:i + chunk], w[i:i + chunk]
        # sum_e w (v - c)^2 = sum w v^2 - 2 (w v) c^T + w (c^2)^T ; first term is constant per row
        dist = -2 * (vi * wi) @ c.T + wi @ (c * c).T
        out[i:i + chunk] = dist.argmin(1)
    return out


def quantize_group(mats: list[torch.Tensor], colws: list[torch.Tensor], bits: int, dim: int = 1,
                   shared: bool = True, iters: int = 25) -> tuple[list[torch.Tensor], int]:
    """Codebook-quantize several matrices. shared=True learns one codebook for all of them.

    colws[i] is a (cols,) importance weight per input column of mats[i] (use ones for plain MSE).
    Returns (dequantized matrices, total storage bits).
    """
    k = 2 ** bits
    parts = [_blocks(m.double(), cw.double().unsqueeze(0), dim) for m, cw in zip(mats, colws)]
    groups = [parts] if shared else [[p] for p in parts]
    out, total = [None] * len(mats), 0
    idx = 0
    for grp in groups:
        v = torch.cat([p[0] for p in grp]); w = torch.cat([p[1] for p in grp])
        c, a = kmeans(v, w, k, iters)
        total += c.numel() * 16 + len(a) * bits
        off = 0
        for vi, _, scale in grp:
            m_hat = c[a[off:off + len(vi)]].reshape(scale.shape[0], -1) * scale
            out[idx] = m_hat.float(); idx += 1
            total += scale.numel() * 16
            off += len(vi)
    return out, total
