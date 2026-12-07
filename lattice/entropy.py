"""Honest storage estimates for integer symbols with static (two-pass) entropy coding.

bits = N * H(empirical distribution) + table cost (one 16-bit count per used symbol per context).
An arithmetic coder with a transmitted frequency table achieves this within a few bytes.
Contexts let us test "neighbour-aware" coding: a symbol is coded conditioned on a neighbour.
"""
from __future__ import annotations
import torch


def static_bits(sym: torch.Tensor, ctx: torch.Tensor | None = None, table_bits: int = 16) -> float:
    sym = sym.reshape(-1)
    if ctx is None:
        ctx = torch.zeros_like(sym)
    ctx = ctx.reshape(-1)
    key = torch.stack([ctx, sym], 1)
    uniq, counts = torch.unique(key, dim=0, return_counts=True)
    ctx_tot = torch.zeros(int(ctx.max()) - int(ctx.min()) + 1, dtype=torch.float64)
    cidx = uniq[:, 0] - ctx.min()
    ctx_tot.index_add_(0, cidx, counts.double())
    p = counts.double() / ctx_tot[cidx]
    return float(-(counts.double() * p.log2()).sum()) + len(uniq) * table_bits


def clip_ctx(x: torch.Tensor, r: int = 3) -> torch.Tensor:
    return x.clamp(-r, r) + r


def coding_costs(coords: torch.Tensor, d: int) -> dict[str, float]:
    """Bits to store integer coordinates (rows x cols) with three models:
      order0      each coordinate coded independently
      left_ctx    conditioned on the same coordinate of the previous block in the row (neighbour)
      up_ctx      conditioned on the coordinate directly above (previous row)
    """
    left = torch.zeros_like(coords)
    left[:, d:] = coords[:, :-d]
    up = torch.zeros_like(coords)
    up[1:] = coords[:-1]
    return {"order0": static_bits(coords),
            "left_ctx": static_bits(coords, clip_ctx(left)),
            "up_ctx": static_bits(coords, clip_ctx(up))}
