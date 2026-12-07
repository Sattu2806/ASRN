"""Shared-basis representation: W_i ≈ B @ C_i for a group of same-shaped matrices."""
from __future__ import annotations
import torch
from torch import nn


class SharedBasis(nn.Module):
    """One basis B (out x k) shared by L layers, each with its own coefficients C_i (k x in)."""

    def __init__(self, basis: torch.Tensor, coeffs: list[torch.Tensor]):
        super().__init__()
        self.basis = nn.Parameter(basis)
        self.coeffs = nn.ParameterList([nn.Parameter(c) for c in coeffs])

    @property
    def rank(self) -> int:
        return self.basis.shape[1]

    def weight(self, i: int) -> torch.Tensor:
        return self.basis @ self.coeffs[i]

    def num_params(self) -> int:
        return self.basis.numel() + sum(c.numel() for c in self.coeffs)


class SharedBasisLinear(nn.Module):
    """nn.Linear replacement whose weight is reconstructed from a SharedBasis group."""

    def __init__(self, group: SharedBasis, index: int, bias: torch.Tensor | None = None):
        super().__init__()
        self.group = group
        self.index = index
        self.bias = nn.Parameter(bias.clone()) if bias is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute x @ C_i^T @ B^T without materialising W_i.
        y = (x @ self.group.coeffs[self.index].T) @ self.group.basis.T
        return y + self.bias if self.bias is not None else y
