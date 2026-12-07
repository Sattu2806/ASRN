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


def lattice_symbols(coords: torch.Tensor, lattice: str, d: int):
    """Re-express lattice coordinates so that structurally known bits are not coded.

    z1 : coordinates as is.
    d4 : the parity of the last coordinate in each block is fixed by the others (even sum),
         so code floor(c_last / 2) instead of c_last.
    e8 : coordinates (stored x2) are all even or all odd. Code one coset bit per block, then
         y = (c - coset) / 2 (integers); sum(c) = 0 mod 4 fixes the parity of sum(y), so the last
         y is coded as floor(y_last / 2).
    Returns (main symbol matrix rows x cols, extra per-block symbols or None).
    """
    if lattice == "z1":
        return coords, None
    rows, cols = coords.shape
    blk = coords.reshape(rows, cols // d, d).clone()
    extra = None
    if lattice == "e8":
        extra = blk[..., 0] % 2  # coset bit
        blk = (blk - extra[..., None]) // 2
    blk[..., -1] = torch.div(blk[..., -1], 2, rounding_mode="floor")
    return blk.reshape(rows, cols), extra


def coding_costs(coords: torch.Tensor, d: int, lattice: str = "z1") -> dict[str, float]:
    """Bits to store integer coordinates (rows x cols) with three models:
      order0      each coordinate coded independently
      left_ctx    conditioned on the same coordinate of the previous block in the row (neighbour)
      up_ctx      conditioned on the coordinate directly above (previous row)
    """
    coords, extra = lattice_symbols(coords, lattice, d)
    extra_bits = static_bits(extra) if extra is not None else 0.0
    left = torch.zeros_like(coords)
    left[:, d:] = coords[:, :-d]
    up = torch.zeros_like(coords)
    up[1:] = coords[:-1]
    return {"order0": static_bits(coords) + extra_bits,
            "left_ctx": static_bits(coords, clip_ctx(left)) + extra_bits,
            "up_ctx": static_bits(coords, clip_ctx(up)) + extra_bits}
