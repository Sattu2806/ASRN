"""Synthetic weight groups with controllable cross-layer redundancy."""
import torch


def weight_group(layers: int, out_f: int, in_f: int, shared_dim: int, shared_frac: float,
                 seed: int = 0) -> list[torch.Tensor]:
    """W_i = sqrt(f)·U M_i + sqrt(1-f)·R_i, where U (out x shared_dim) is common to all layers.

    shared_frac=0 gives fully independent Gaussian matrices (no sharing possible);
    shared_frac=1 gives matrices whose columns all live in one shared subspace.
    Unique parts R_i get a decaying spectrum so independent low-rank also has something to exploit.
    """
    g = torch.Generator().manual_seed(seed)
    u = torch.linalg.qr(torch.randn(out_f, shared_dim, generator=g))[0]
    decay = torch.arange(1, min(out_f, in_f) + 1, dtype=torch.float32) ** -0.5
    ws = []
    for _ in range(layers):
        shared = u @ torch.randn(shared_dim, in_f, generator=g) / shared_dim ** 0.5
        p = torch.linalg.qr(torch.randn(out_f, len(decay), generator=g))[0]
        q = torch.linalg.qr(torch.randn(in_f, len(decay), generator=g))[0]
        unique = (p * decay) @ q.T
        shared, unique = shared / shared.norm(), unique / unique.norm()
        ws.append(shared_frac ** 0.5 * shared + (1 - shared_frac) ** 0.5 * unique)
    return ws


def activations(n: int, in_f: int, seed: int = 1) -> torch.Tensor:
    """Anisotropic inputs (power-law covariance), like real hidden states."""
    g = torch.Generator().manual_seed(seed)
    q = torch.linalg.qr(torch.randn(in_f, in_f, generator=g))[0]
    scale = torch.arange(1, in_f + 1, dtype=torch.float32) ** -0.75
    return torch.randn(n, in_f, generator=g) @ (q * scale).T
