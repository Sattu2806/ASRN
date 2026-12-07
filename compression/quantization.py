"""Baseline: uniform round-to-nearest (RTN) integer quantization with per-group fp16 scales."""
from __future__ import annotations
import torch


def rtn(m: torch.Tensor, bits: int, group: int = 64) -> tuple[torch.Tensor, int]:
    """Symmetric b-bit RTN along rows in groups of `group` values. Returns (dequantized, storage bits)."""
    rows, cols = m.shape
    g = min(group, cols)
    assert cols % g == 0, "row length must be divisible by group size"
    x = m.reshape(rows, cols // g, g)
    qmax = 2 ** (bits - 1) - 1
    scale = (x.abs().amax(-1, keepdim=True) / qmax).clamp_min(1e-12)
    q = (x / scale).round().clamp(-qmax - 1, qmax)
    return (q * scale).reshape(rows, cols), m.numel() * bits + scale.numel() * 16
