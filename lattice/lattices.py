"""Nearest-point quantizers for classic lattices (Conway & Sloane, "Fast quantizing and decoding
algorithms for lattice quantizers and codes", 1982).

Each function maps a batch of d-dimensional points x (n x d) to the nearest lattice point.
  Z^d : integer grid (uniform scalar quantization, the baseline)
  D_d : integer points with an even coordinate sum (D4: densest packing in 4-D)
  E8  : D8 ∪ (D8 + ½), the densest packing in 8-D
Lattices beat the integer grid only through better cell shape ("granular gain": at most
1.53 dB / 0.25 bit per dimension in the limit; D4 ≈ 0.37 dB, E8 ≈ 0.65 dB).
"""
from __future__ import annotations
import torch


def nearest_z(x: torch.Tensor) -> torch.Tensor:
    return x.round()


def nearest_d(x: torch.Tensor) -> torch.Tensor:
    f = x.round()
    odd = (f.sum(1) % 2) != 0
    if odd.any():
        err = x - f
        idx = err.abs().argmax(1)  # coordinate with the worst rounding: round it the other way
        rows = torch.nonzero(odd).squeeze(1)
        e = err[rows, idx[rows]]
        f[rows, idx[rows]] += torch.where(e >= 0, 1.0, -1.0).to(f.dtype)
    return f


def nearest_e8(x: torch.Tensor) -> torch.Tensor:
    assert x.shape[1] == 8
    a = nearest_d(x)
    b = nearest_d(x - 0.5) + 0.5
    da = (x - a).pow(2).sum(1, keepdim=True)
    db = (x - b).pow(2).sum(1, keepdim=True)
    return torch.where(da <= db, a, b)


LATTICES = {"z1": (1, nearest_z), "d4": (4, nearest_d), "e8": (8, nearest_e8)}


def quantize(m: torch.Tensor, lattice: str, step: float, group: int = 64,
             colw: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Lattice-quantize matrix m (rows x cols) in blocks of d consecutive values along each row.

    Each group of `group` values gets an fp16 scale s = step * rms(group); blocks are quantized as
    s * nearest(x / s). With colw (per-column importance, e.g. diag of the input Gram), columns are
    pre-scaled by sqrt(colw) so that error is minimised in the activation-weighted metric.
    Returns (dequantized matrix, integer lattice coordinates (2x for E8 so they are integers),
    number of fp16 scales).
    """
    d, near = LATTICES[lattice]
    rows, cols = m.shape
    assert cols % group == 0 and group % d == 0
    cw = colw.clamp_min(1e-12).sqrt() if colw is not None else torch.ones(cols, dtype=m.dtype)
    x = (m * cw).reshape(rows, cols // group, group)
    s = (step * x.pow(2).mean(-1, keepdim=True).sqrt()).clamp_min(1e-12)
    s = s.half().to(m.dtype)  # scales are stored at fp16
    pts = near((x / s).reshape(-1, d)).reshape(x.shape)
    deq = (pts * s).reshape(rows, cols) / cw
    coords = (pts * (2 if lattice == "e8" else 1)).round().long().reshape(rows, cols)
    return deq, coords, s.numel()
