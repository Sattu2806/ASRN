import torch


def rel_weight_error(w: torch.Tensor, w_hat: torch.Tensor) -> float:
    return ((w - w_hat).norm() / w.norm()).item()


def rel_output_error(x: torch.Tensor, w: torch.Tensor, w_hat: torch.Tensor) -> float:
    """||X (W - Ŵ)^T||_F / ||X W^T||_F — the layer-output error from the roadmap."""
    return ((x @ (w - w_hat).T).norm() / (x @ w.T).norm()).item()
