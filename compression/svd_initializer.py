"""SVD-based initialisers for independent low-rank and cross-layer shared-basis factorisations."""
from __future__ import annotations
import torch
from models.shared_basis import SharedBasis


def low_rank(w: torch.Tensor, r: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Best rank-r approximation W ≈ A @ D (Eckart–Young). A: out x r, D: r x in."""
    u, s, vh = torch.linalg.svd(w, full_matrices=False)
    return u[:, :r] * s[:r], vh[:r]


def low_rank_aw(w: torch.Tensor, r: int, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Activation-aware rank-r approximation: truncate SVD of W S, then undo S (S from input_whitener)."""
    a, d = low_rank(w @ s, r)
    return a, torch.linalg.solve_triangular(s, d, upper=False, left=False)


def shared_basis(ws: list[torch.Tensor], k: int, whiten: list[torch.Tensor] | None = None) -> SharedBasis:
    """Shared column basis for a group of matrices.

    B = top-k left singular vectors of [W_1 | ... | W_L]; C_i = B^T W_i. This minimises
    sum_i ||W_i - B C_i||_F^2 over orthonormal B. If `whiten` gives per-layer input
    factors S_i (S_i S_i^T ≈ X_i^T X_i), the basis is fitted to W_i S_i so that the
    error is measured on layer outputs instead of raw weights.
    """
    mats = ws if whiten is None else [w @ s for w, s in zip(ws, whiten)]
    u, _, _ = torch.linalg.svd(torch.cat(mats, dim=1), full_matrices=False)
    b = u[:, :k].contiguous()
    return SharedBasis(b, [b.T @ w for w in ws])


def input_whitener(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Cholesky factor S with S S^T = X^T X / n (+ eps I), for activation-aware fitting."""
    g = x.T @ x / x.shape[0]
    g = g + eps * g.diagonal().mean() * torch.eye(g.shape[0], dtype=g.dtype)
    return torch.linalg.cholesky(g)
