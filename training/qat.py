"""Quantization-aware modules for retraining compressed models.

Weights are kept as trainable floats and passed through fake quantization in the forward pass;
gradients use the straight-through estimator. Scales are recomputed from the weights (absmax per
group), so storage accounting matches compression.quantization.rtn exactly.
  QuantLinear      W -> fq_b(W)                               (int-b baseline)
  ASRNGroup        shared input basis B for a group of layers, per-layer coefficients C_i
  ASRNLinear       W_i = fq_bc(C_i) @ fq_bb(B)                 (ASRN + quantization)
"""
from __future__ import annotations
import math
import torch
from torch import nn
import torch.nn.functional as F


def _group(cols: int, max_group: int = 64) -> int:
    """Largest divisor of cols that is <= max_group (quantization group size along rows)."""
    return max(g for g in range(1, min(cols, max_group) + 1) if cols % g == 0)


def fake_quant(w: torch.Tensor, bits: int, max_group: int = 64) -> torch.Tensor:
    if bits >= 16:
        return w
    rows, cols = w.shape
    g = _group(cols, max_group)
    x = w.reshape(rows, cols // g, g)
    qmax = 2 ** (bits - 1) - 1
    scale = (x.detach().abs().amax(-1, keepdim=True) / qmax).clamp_min(1e-12)
    q = (x / scale).round().clamp(-qmax - 1, qmax) * scale
    return (x + (q - x).detach()).reshape(rows, cols)  # straight-through estimator


def quant_bits(shape, bits: int, max_group: int = 64) -> int:
    """Exact storage of a fake-quantized matrix: b-bit codes + one fp16 scale per group."""
    rows, cols = shape
    if bits >= 16:
        return rows * cols * 16
    return rows * cols * bits + rows * (cols // _group(cols, max_group)) * 16


class QuantLinear(nn.Module):
    def __init__(self, lin: nn.Linear, bits: int):
        super().__init__()
        self.weight = nn.Parameter(lin.weight.detach().clone())
        self.bias = nn.Parameter(lin.bias.detach().clone()) if lin.bias is not None else None
        self.bits = bits

    def forward(self, x):
        return F.linear(x, fake_quant(self.weight, self.bits), self.bias)

    def storage_bits(self):
        return quant_bits(self.weight.shape, self.bits)


class ASRNGroup(nn.Module):
    """One shared input-side basis B (k x in) and coefficients C_i (out x k) for each member layer."""

    def __init__(self, basis: torch.Tensor, coeffs: list[torch.Tensor], basis_bits: int, coeff_bits: int):
        super().__init__()
        self.basis = nn.Parameter(basis.float().clone())
        self.coeffs = nn.ParameterList([nn.Parameter(c.float().clone()) for c in coeffs])
        self.basis_bits, self.coeff_bits = basis_bits, coeff_bits

    def weight(self, i: int) -> torch.Tensor:
        return fake_quant(self.coeffs[i], self.coeff_bits) @ fake_quant(self.basis, self.basis_bits)

    def storage_bits(self):
        return quant_bits(self.basis.shape, self.basis_bits) + sum(
            quant_bits(c.shape, self.coeff_bits) for c in self.coeffs)


class ASRNLinear(nn.Module):
    def __init__(self, group: ASRNGroup, index: int, bias: torch.Tensor | None):
        super().__init__()
        self.group = [group]  # list: keep the shared group out of this module's own parameters
        self.index = index
        self.bias = nn.Parameter(bias.detach().clone()) if bias is not None else None

    def forward(self, x):
        g = self.group[0]
        h = F.linear(x, fake_quant(g.basis, g.basis_bits))            # x B^T   (k features)
        return F.linear(h, fake_quant(g.coeffs[self.index], g.coeff_bits), self.bias)  # (x B^T) C_i^T


def set_module(model: nn.Module, name: str, new: nn.Module):
    parent, _, child = name.rpartition(".")
    setattr(model.get_submodule(parent) if parent else model, child, new)
