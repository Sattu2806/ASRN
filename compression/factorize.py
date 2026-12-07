"""Fit one weight group (same-shaped matrices) with a named method at a parameter budget."""
from __future__ import annotations
import torch
from compression import budget as bd
from compression.svd_initializer import gram_whitener, low_rank, low_rank_aw, shared_basis, shared_input_basis

METHODS = ("independent", "independent-aw", "shared-out", "shared-out-aw", "shared-in", "shared-in-aw")


def shared_in_params(out_f: int, in_f: int, layers: int, k: int) -> int:
    return k * in_f + layers * out_f * k


def fit_group(method: str, ws: list[torch.Tensor], frac: float,
              grams: list[torch.Tensor] | None = None) -> tuple[list[torch.Tensor], int, int]:
    """Returns (reconstructed weights, stored params, rank). Budget = frac * dense params."""
    layers, (out_f, in_f) = len(ws), ws[0].shape
    budget = int(frac * bd.dense_params(out_f, in_f, layers))
    ws = [w.double() for w in ws]
    grams = [g.double() for g in grams] if grams is not None else None
    if method.startswith("independent"):
        r = min(bd.rank_for_budget(out_f, in_f, layers, budget), min(out_f, in_f))
        if method == "independent":
            fac = [low_rank(w, r) for w in ws]
        else:
            fac = [low_rank_aw(w, r, gram_whitener(g)) for w, g in zip(ws, grams)]
        return [(a @ d).float() for a, d in fac], bd.independent_params(out_f, in_f, layers, r), r
    if method.startswith("shared-out"):
        k = min(bd.shared_rank_for_budget(out_f, in_f, layers, budget), out_f, layers * in_f)
        wh = [gram_whitener(g) for g in grams] if method.endswith("-aw") else None
        sb = shared_basis(ws, k, whiten=wh)
        return [sb.weight(i).detach().float() for i in range(layers)], bd.shared_params(out_f, in_f, layers, k), k
    if method.startswith("shared-in"):
        k = max(1, min(budget // (in_f + layers * out_f), in_f, layers * out_f))
        b, cs = shared_input_basis(ws, k, grams if method.endswith("-aw") else None)
        return [(c @ b).float() for c in cs], shared_in_params(out_f, in_f, layers, k), k
    raise ValueError(method)
