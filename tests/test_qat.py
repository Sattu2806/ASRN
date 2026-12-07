import torch
from torch import nn
from compression.quantization import rtn
from training.qat import ASRNGroup, ASRNLinear, QuantLinear, fake_quant, quant_bits


def test_fake_quant_matches_rtn_and_bits():
    w = torch.randn(16, 128)
    q, bits = rtn(w, 4)
    assert torch.allclose(fake_quant(w, 4), q, atol=1e-6)
    assert quant_bits(w.shape, 4) == bits


def test_straight_through_gradient():
    w = torch.randn(4, 64, requires_grad=True)
    fake_quant(w, 3).sum().backward()
    assert torch.allclose(w.grad, torch.ones_like(w))


def test_asrn_linear_equals_explicit_weight():
    b, cs = torch.randn(8, 12), [torch.randn(5, 8), torch.randn(5, 8)]
    g = ASRNGroup(b, cs, basis_bits=8, coeff_bits=4)
    lin = ASRNLinear(g, 1, torch.zeros(5))
    x = torch.randn(3, 12)
    assert torch.allclose(lin(x), x @ g.weight(1).T, atol=1e-5)
    assert sum(1 for _ in lin.parameters()) == 1  # only its bias; shared params live in the group


def test_quant_linear_storage():
    q = QuantLinear(nn.Linear(64, 32), 4)
    assert q.storage_bits() == 32 * 64 * 4 + 32 * 1 * 16
