from __future__ import annotations
import torch
import torch.nn as nn

from dt1d_unified.models.cnn.tuning_modules.bam_adapter import BAMAdapter
from dt1d_unified.models.cnn.tuning_modules.lora_conv import LoRAConv2d, apply_lora_conv2d
from dt1d_unified.models.cnn.tuning_modules.prompter import PadPrompter
from dt1d_unified.models.cnn.tuning_modules.residual_adapter import ParallelResidualAdapter, SeriesResidualAdapter
from dt1d_unified.models.cnn.tuning_modules.side_tuning import SideTuningClassifier
from dt1d_unified.models.cnn.tuning_modules.ssf import SSF


def test_bam_forward_backward():
    model = BAMAdapter(channels=16, reduction=4, dilation=2, gate_init=0.01, use_bn=True).eval()
    x = torch.randn(2, 16, 8, 8, requires_grad=True)
    y = model(x)
    assert y.shape == x.shape
    y.mean().backward()
    assert x.grad is not None


def test_ssf_identity_and_gradient():
    model = SSF(10, init_scale=1.0, init_shift=0.0)
    x = torch.randn(2, 10, 4, 4, requires_grad=True)
    y = model(x)
    assert torch.allclose(y, x)
    y.mean().backward()
    assert model.scale.grad is not None


def test_lora_wraps_each_original_conv_once_and_preserves_initial_output():
    base = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1, bias=False), nn.ReLU(), nn.Conv2d(8, 8, 1, bias=False))
    x = torch.randn(2, 3, 8, 8)
    before = base(x).detach()
    apply_lora_conv2d(base, r=2, alpha=4.0, target="all")
    wrappers = [m for m in base.modules() if isinstance(m, LoRAConv2d)]
    assert len(wrappers) == 2
    assert not any(isinstance(m.base, LoRAConv2d) for m in wrappers)
    assert torch.allclose(before, base(x), atol=1e-6)


def test_residual_adapter_variants_run():
    for cls in (ParallelResidualAdapter, SeriesResidualAdapter):
        block = nn.Sequential(nn.Conv2d(8, 16, 1, stride=2, bias=False), nn.BatchNorm2d(16), nn.ReLU())
        model = cls(block, channels=16, reduction=4, gate_init=0.0).eval()
        assert model(torch.randn(2, 8, 16, 16)).shape == (2, 16, 8, 8)


def test_prompt_shape():
    model = PadPrompter(prompt_size=2, image_size=16)
    x = torch.zeros(3, 3, 16, 16)
    assert model(x).shape == x.shape


def test_side_tuning_tiny_backbone_without_download():
    class TinyBase(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 8, 3, padding=1)
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.num_features = 8
        def forward(self, x):
            x = self.avgpool(torch.relu(self.conv(x))).flatten(1)
            return x
    model = SideTuningClassifier(base_model=TinyBase(), num_classes=5, side_width=8, side_depth=2, use_checkpoint=False)
    y = model(torch.randn(2, 3, 32, 32))
    assert y.shape == (2, 5)
    assert all(not p.requires_grad for p in model.base.parameters())
