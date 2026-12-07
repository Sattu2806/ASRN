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


class VQGroup(nn.Module):
    """Vector-codebook representation of several matrices, trainable for recovery fine-tuning.

    Each matrix row is split into blocks of `dim` values; every block stores a fixed index into a
    shared codebook (K x dim). The codebook entries and the per-row fp16 scales are trainable;
    the discrete assignments stay fixed (codebook-only recovery). Built from compression.codebook.
    """

    def __init__(self, mats: list[torch.Tensor], colws: list[torch.Tensor], bits: int, dim: int, iters: int = 25):
        super().__init__()
        from compression.codebook import _blocks, kmeans
        parts = [_blocks(m.detach().double(), cw.double().unsqueeze(0), dim) for m, cw in zip(mats, colws)]
        v = torch.cat([p[0] for p in parts]); w = torch.cat([p[1] for p in parts])
        c, a = kmeans(v, w, 2 ** bits, iters)
        self.codebook = nn.Parameter(c.float())
        self.scales = nn.ParameterList([nn.Parameter(p[2].float().clone()) for p in parts])
        self.shapes = [tuple(m.shape) for m in mats]
        off = 0
        for i, p in enumerate(parts):
            self.register_buffer(f"assign{i}", a[off:off + len(p[0])].clone()); off += len(p[0])
        self.bits, self.dim = bits, dim

    def weight(self, i: int) -> torch.Tensor:
        rows, cols = self.shapes[i]
        return self.codebook[getattr(self, f"assign{i}")].reshape(rows, cols) * self.scales[i]

    def storage_bits(self):
        return (self.codebook.numel() * 16 + sum(r * c // self.dim for r, c in self.shapes) * self.bits
                + sum(s.numel() for s in self.scales) * 16)


class GroupLinear(nn.Module):
    """Linear layer whose weight comes from a shared group module (VQGroup or ASRNVQGroup)."""

    def __init__(self, group: nn.Module, index: int, bias: torch.Tensor | None):
        super().__init__()
        self.group = [group]
        self.index = index
        self.bias = nn.Parameter(bias.detach().clone()) if bias is not None else None

    def forward(self, x):
        g = self.group[0]
        if isinstance(g, ASRNVQGroup):  # factored: x B^T C_i^T, never materialise W_i
            return F.linear(F.linear(x, fake_quant(g.basis, g.basis_bits)), g.coeffs.weight(self.index), self.bias)
        return F.linear(x, g.weight(self.index), self.bias)


class ASRNVQGroup(nn.Module):
    """ASRN with vector-coded coefficients: W_i = VQ(C_i) @ fq_b(B), basis and codebook trained jointly."""

    def __init__(self, basis, coeffs, coeff_colws, basis_bits: int, vq_bits: int, vq_dim: int):
        super().__init__()
        self.basis = nn.Parameter(basis.float().clone())
        self.basis_bits = basis_bits
        self.coeffs = VQGroup(coeffs, coeff_colws, vq_bits, vq_dim)

    def storage_bits(self):
        return quant_bits(self.basis.shape, self.basis_bits) + self.coeffs.storage_bits()
