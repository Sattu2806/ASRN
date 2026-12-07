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
    return gram_whitener(x.T @ x / x.shape[0], eps)


def gram_whitener(g: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Cholesky factor of a (damped) input Gram matrix G = X^T X / n."""
    g = g + eps * g.diagonal().mean() * torch.eye(g.shape[0], dtype=g.dtype)
    return torch.linalg.cholesky(g)


def shared_input_basis(ws: list[torch.Tensor], k: int, grams: list[torch.Tensor] | None = None,
                       eps: float = 1e-6) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Shared row-space basis: W_i ≈ C_i B with B (k x in) common to the group.

    Without grams: B = top-k right singular vectors of [W_1; ...; W_L], C_i = W_i B^T.
    With grams G_i (activation-aware): B is fitted in the metric of the group-mean Gram,
    then each C_i is the exact least-squares solution in its own layer's metric,
    C_i = W_i G_i B^T (B G_i B^T)^-1, i.e. it minimises ||X_i (W_i - C_i B)^T||_F.
    Returns (B, [C_i]).
    """
    if grams is None:
        _, _, vh = torch.linalg.svd(torch.cat(ws, dim=0), full_matrices=False)
        b = vh[:k].contiguous()
        return b, [w @ b.T for w in ws]
    s = gram_whitener(torch.stack(grams).mean(0), eps)
    _, _, vh = torch.linalg.svd(torch.cat([w @ s for w in ws], dim=0), full_matrices=False)
    b = torch.linalg.solve_triangular(s, vh[:k], upper=False, left=False)  # B = V_k S^-1
    cs = []
    for w, g in zip(ws, grams):
        gd = g + eps * g.diagonal().mean() * torch.eye(g.shape[0], dtype=g.dtype)
        cs.append(torch.linalg.solve(b @ gd @ b.T, b @ gd @ w.T).T)
    return b, cs
