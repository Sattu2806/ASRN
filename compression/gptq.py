"""GPTQ (Frantar et al., ICLR 2023) with pluggable per-column quantizers, plus WaterSIC-style steps.

GPTQ quantizes a weight matrix column by column and feeds each column's (Hessian-scaled) rounding
error forward into the not-yet-quantized columns, minimising ||X (W - Q)^T||_F^2 with H = X^T X.

Quantizers:
  fixed(bits, group)   standard fixed-rate grid: 2^bits levels, an fp16 scale per `group` columns of
                       each row, scale chosen by MSE clip search (the strong fixed-rate baseline)
  uniform(steps)       unbounded uniform grid with one step per column (entropy-coded afterwards):
                       constant steps = EC-GPTQ; steps ∝ U_jj = WaterSIC-style allocation
Why ∝ U_jj: with error feedback, column j's rounding error e_j reaches the output with weight
1/U_jj^2 (U = upper Cholesky factor of H^-1). Equal output distortion per column ("water-filling"
at high rate) therefore needs step_j ∝ U_jj. Columns whose step exceeds their range get all-zero
symbols, which cost ≈0 bits after entropy coding (reverse water-filling for free).
"""
from __future__ import annotations
import torch


def hessian_factor(h: torch.Tensor, damp: float = 0.01):
    """Upper Cholesky factor of the damped inverse Hessian (GPTQ's U)."""
    h = h.double().clone()
    dead = h.diagonal() == 0
    h[dead, dead] = 1
    h += damp * h.diagonal().mean() * torch.eye(len(h), dtype=h.dtype)
    hinv = torch.cholesky_inverse(torch.linalg.cholesky(h))
    return torch.linalg.cholesky(hinv, upper=True)


def mse_scale(w: torch.Tensor, bits: int, grid=torch.linspace(0.5, 1.0, 11)) -> torch.Tensor:
    """Per-row symmetric scale minimising rounding MSE over a grid of clip ratios. w: (rows, g)."""
    lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    amax = w.abs().amax(1, keepdim=True).clamp_min(1e-12)
    best, best_s = None, None
    for r in grid:
        s = (amax * r / (hi + 0.5)).half().double()  # fp16-stored scale; levels lo..hi all usable
        err = ((w / s).round().clamp(lo, hi) * s - w).pow(2).sum(1, keepdim=True)
        if best is None:
            best, best_s = err, s
        else:
            m = err < best
            best, best_s = torch.where(m, err, best), torch.where(m, s, best_s)
    return best_s


def rtn_fixed(w: torch.Tensor, bits: int, group: int = 64) -> torch.Tensor:
    """Round-to-nearest with MSE-searched group scales (no error feedback)."""
    w = w.double()
    out = torch.empty_like(w)
    lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    for g0 in range(0, w.shape[1], group):
        blk = w[:, g0:g0 + group]
        s = mse_scale(blk, bits)
        out[:, g0:g0 + group] = (blk / s).round().clamp(lo, hi) * s
    return out


def gptq(w: torch.Tensor, h: torch.Tensor, mode: str, bits: int = 3, group: int = 64,
         steps: torch.Tensor | None = None, block: int = 128):
    """Returns (dequantized W, integer symbols or None). mode: 'fixed' | 'uniform'."""
    w = w.double().clone()
    rows, cols = w.shape
    u = hessian_factor(h)
    q_all = torch.zeros_like(w)
    sym = torch.zeros(rows, cols, dtype=torch.long) if mode == "uniform" else None
    lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    scale = None
    for i1 in range(0, cols, block):
        i2 = min(i1 + block, cols)
        w1, err1, u1 = w[:, i1:i2].clone(), torch.zeros(rows, i2 - i1, dtype=w.dtype), u[i1:i2, i1:i2]
        for i in range(i2 - i1):
            c = i1 + i
            col = w1[:, i]
            if mode == "fixed":
                if c % group == 0:  # scales from the *current* (error-updated) weights of this group
                    g_end = min(c + group, cols)
                    cur = torch.cat([w1[:, i:], w[:, i2:g_end]], 1)[:, :g_end - c] if g_end > i2 else w1[:, i:i + (g_end - c)]
                    scale = mse_scale(cur, bits).squeeze(1)
                q = (col / scale).round().clamp(lo, hi) * scale
            else:
                k = (col / steps[c]).round()
                sym[:, c] = k.long()
                q = k * steps[c]
            q_all[:, c] = q
            e = (col - q) / u1[i, i]
            w1[:, i:] -= e[:, None] * u1[i, i:][None]
            err1[:, i] = e
        w[:, i2:] -= err1 @ u[i1:i2, i2:]
    return q_all, sym


def watersic_steps(h: torch.Tensor, c: float) -> torch.Tensor:
    """Per-column steps ∝ U_jj (see module docstring), scaled by c."""
    d = hessian_factor(h).diagonal()
    return (c * d / d.log().mean().exp()).half().double()  # stored at fp16


def rtn_col_steps(h: torch.Tensor, c: float) -> torch.Tensor:
    """Water-filling WITHOUT error feedback: step_j ∝ 1/sqrt(H_jj)."""
    d = h.double().diagonal().clamp_min(1e-12).rsqrt()
    return (c * d / d.log().mean().exp()).half().double()
