"""Step 3 (revised plan): output-optimised shared bases, per-layer residuals and basis groups.

All functions take a role group of same-shaped weights W_i (out x in) with input Grams G_i,
and return reconstructed weights plus the exact number of stored parameters.
Objective throughout:  sum_i ||X_i (W_i - Ŵ_i)^T||_F^2 / ||X_i W_i^T||_F^2
(each layer's term normalised so that large layers do not dominate).
"""
from __future__ import annotations
import torch
from compression.svd_initializer import gram_whitener, low_rank_aw, shared_input_basis


def _damp(g, eps=1e-6):
    return g + eps * g.diagonal().mean() * torch.eye(g.shape[0], dtype=g.dtype)


def ls_coeffs(w, b, g):
    """Optimal C for fixed B in layer metric G: C = W G B^T (B G B^T)^-1."""
    g = _damp(g)
    return torch.linalg.solve(b @ g @ b.T, b @ g @ w.T).T


def rel_out_err(w, w_hat, g):
    e = w - w_hat
    return torch.trace(e @ g @ e.T) / torch.trace(w @ g @ w.T)


def optimise_input_basis(ws, grams, k, steps=300, lr=1e-2):
    """min_B sum_i rel_err(W_i, C_i(B) B) with C_i(B) the exact least-squares coefficients
    (variable projection: B is optimised by Adam, C_i are re-solved in closed form each step).
    Initialised from the mean-Gram SVD solution. Returns (B, [C_i])."""
    b0, _ = shared_input_basis(ws, k, grams)
    b = torch.nn.Parameter(b0.clone())
    opt = torch.optim.Adam([b], lr=lr * b0.abs().mean().item())
    best, best_b = float("inf"), b0.clone()
    with torch.enable_grad():
        for _ in range(steps):
            loss = sum(rel_out_err(w, ls_coeffs(w, b, g) @ b, g) for w, g in zip(ws, grams))
            if loss.item() < best:
                best, best_b = loss.item(), b.detach().clone()
            opt.zero_grad(); loss.backward(); opt.step()
    return best_b, [ls_coeffs(w, best_b, g) for w, g in zip(ws, grams)]


def shared_in_params(out_f, in_f, layers, k):
    return k * in_f + layers * out_f * k


def fit_shared(ws, grams, budget, optimise=True, residual_frac=0.0):
    """One input-side shared basis for all ws, plus optional per-layer low-rank residuals
    (activation-aware), with `residual_frac` of the budget spent on residuals.
    Returns (weights, exact params)."""
    layers, (out_f, in_f) = len(ws), ws[0].shape
    res_budget = int(residual_frac * budget)
    r = res_budget // (layers * (out_f + in_f))
    k = max(1, min((budget - r * layers * (out_f + in_f)) // (in_f + layers * out_f), in_f))
    if optimise:
        b, cs = optimise_input_basis(ws, grams, k)
    else:
        b, cs = shared_input_basis(ws, k, grams)
    w_hat = [c @ b for c in cs]
    params = shared_in_params(out_f, in_f, layers, k)
    if r > 0:
        out = []
        for w, wh, g in zip(ws, w_hat, grams):
            a, d = low_rank_aw(w - wh, r, gram_whitener(g))
            out.append(wh + a @ d)
        w_hat, params = out, params + r * layers * (out_f + in_f)
    return w_hat, params


def layer_affinity(ws, grams, r=32):
    """Overlap of layers' activation-weighted row spaces: ||V_i^T V_j||_F^2 / r, in [0, 1]."""
    vs = []
    for w, g in zip(ws, grams):
        s = gram_whitener(g)
        _, _, vh = torch.linalg.svd(w @ s, full_matrices=False)
        vs.append(torch.linalg.solve_triangular(s, vh[:r], upper=False, left=False))  # back to input space
    vs = [torch.linalg.qr(v.T)[0] for v in vs]  # orthonormal (in x r)
    n = len(vs)
    a = torch.zeros(n, n, dtype=ws[0].dtype)
    for i in range(n):
        for j in range(n):
            a[i, j] = (vs[i].T @ vs[j]).pow(2).sum() / r
    return a


def cluster_layers(n, m, affinity=None):
    """Partition n layers into m groups: contiguous blocks, or average-linkage clustering on affinity."""
    if affinity is None:
        bounds = torch.linspace(0, n, m + 1).round().long().tolist()
        return [list(range(bounds[i], bounds[i + 1])) for i in range(m)]
    groups = [[i] for i in range(n)]
    while len(groups) > m:
        best, pair = -1.0, None
        for x in range(len(groups)):
            for y in range(x + 1, len(groups)):
                s = affinity[groups[x]][:, groups[y]].mean().item()
                if s > best:
                    best, pair = s, (x, y)
        x, y = pair
        groups[x] += groups.pop(y)
    return [sorted(g) for g in groups]


def fit_grouped(ws, grams, budget, m, similarity=True, optimise=True):
    """m separate shared bases; layers assigned to groups by clustering. Budget split by group size."""
    n = len(ws)
    aff = layer_affinity(ws, grams) if similarity else None
    groups = cluster_layers(n, m, aff)
    w_hat, params = [None] * n, 0
    for grp in groups:
        sub_budget = budget * len(grp) // n
        wh, p = fit_shared([ws[i] for i in grp], [grams[i] for i in grp], sub_budget, optimise)
        params += p
        for i, h in zip(grp, wh):
            w_hat[i] = h
    return w_hat, params, groups
