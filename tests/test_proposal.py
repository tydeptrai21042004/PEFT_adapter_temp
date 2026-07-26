from __future__ import annotations
import torch

from dt1d_unified.proposal.dt1d import DT1DAdapter, HCCAdapter, HCCTokenAdapter
from dt1d_unified.models.cnn.hcc_adapter import DT1DAdapter as CNNAdapter
from dt1d_unified.models.vit.vit_adapter.hcc_adapter import DT1DAdapter as ViTSpatialAdapter


def test_all_family_imports_resolve_to_one_canonical_class():
    assert CNNAdapter is DT1DAdapter
    assert ViTSpatialAdapter is DT1DAdapter
    assert HCCAdapter is DT1DAdapter


def test_weighted_hcc_kernel_support_and_normalization():
    model = DT1DAdapter(C=16, M=2, dilations="1,2,4", scale_adaptive=True, axis="hw", alpha_group=8)
    kernel = model._build_weighted_hcc_kernel_1d(0, 0, torch.device("cpu"), torch.float32)
    assert kernel.shape == (16, 1, 2 * model.M + 3)
    assert torch.all(kernel.squeeze(1).abs().sum(dim=1) <= 1.00001)


def test_spatial_identity_at_zero_gate():
    torch.manual_seed(1)
    model = DT1DAdapter(C=8, M=1, axis="hw", no_pw=True, gate_init=0.0)
    x = torch.randn(2, 8, 9, 9)
    y = model(x)
    assert y.shape == x.shape
    assert torch.equal(y, x)


def test_spatial_forward_backward_multiscale():
    torch.manual_seed(2)
    model = DT1DAdapter(C=8, M=1, axis="hw", no_pw=False, gate_init=0.01, dilations="1,2,4", scale_adaptive=True)
    x = torch.randn(2, 8, 12, 12, requires_grad=True)
    loss = model(x).square().mean()
    loss.backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_token_adapter_preserves_cls_token_and_backpropagates():
    torch.manual_seed(3)
    model = HCCTokenAdapter(embed_dim=8, grid_size=(4, 4), M=1, no_pw=True, gate_init=0.01, dilations="1,2")
    x = torch.randn(2, 17, 8, requires_grad=True)
    y = model(x)
    assert y.shape == x.shape
    assert torch.equal(y[:, 0], x[:, 0])
    y.mean().backward()
    assert x.grad is not None
