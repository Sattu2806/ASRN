import torch
from experiments.flow_predictor import dpcm, open_loop_gain, shift


def test_shift():
    u = torch.tensor([[1., 2., 3.]])
    assert shift(u, 1).tolist() == [[1., 1., 2.]] and shift(u, -1).tolist() == [[2., 3., 3.]]


def test_pde_predicts_advected_field():
    # rows are a pattern moving one column per step: a stencil should predict it well
    x = torch.linspace(0, 6.28, 64, dtype=torch.float64)
    w = torch.stack([torch.sin(x - 0.1 * i) for i in range(50)])
    assert open_loop_gain(w, "pde") > 20
    assert abs(open_loop_gain(torch.randn(50, 64, dtype=torch.float64), "stencil3")) < 0.5


def test_dpcm_reconstruction_error_bounded():
    w = torch.randn(20, 32, dtype=torch.float64)
    rec, codes = dpcm(w, "stencil3", 0.1)
    assert (rec - w).abs().max() <= 0.05 + 1e-9
