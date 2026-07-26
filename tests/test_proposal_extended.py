from __future__ import annotations

import io

import pytest
import torch

from dt1d_unified.proposal.dt1d import (
    DT1DAdapter,
    DT1DTokenAdapter,
    H1D_DT_Adapter,
    HCCAdapter,
    HCCTokenAdapter,
    OneDDTAdapter,
)


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        (None, (2,)),
        (3, (3,)),
        ("1,2,4", (1, 2, 4)),
        ("1;2;4", (1, 2, 4)),
        ("1 2 2 4", (1, 2, 4)),
        ([4, 2, 4, 1], (4, 2, 1)),
    ],
)
def test_dilation_parser_through_constructor(spec, expected):
    model = DT1DAdapter(C=4, h=2, dilations=spec, no_pw=True)
    assert model.dilations == expected


@pytest.mark.parametrize("spec", [0, -1, "1,0", "-2", [1, -3]])
def test_invalid_dilations_are_rejected(spec):
    with pytest.raises(ValueError, match="dilations must be positive"):
        DT1DAdapter(C=4, dilations=spec, no_pw=True)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"C": 0},
        {"C": -2},
        {"C": 4, "M": -1},
        {"C": 4, "h": 0},
        {"C": 4, "axis": "x"},
        {"C": 4, "padding_mode": "circular"},
        {"C": 4, "gate_temperature": 0.0},
    ],
)
def test_invalid_spatial_constructor_arguments(kwargs):
    with pytest.raises(ValueError):
        DT1DAdapter(**kwargs)


@pytest.mark.parametrize("axis", ["h", "w", "hw"])
@pytest.mark.parametrize("padding", ["reflect", "replicate", "zeros", "constant"])
def test_axis_and_padding_modes_keep_shape(axis, padding):
    model = DT1DAdapter(
        C=5,
        M=1,
        axis=axis,
        padding_mode=padding,
        no_pw=True,
        gate_init=0.02,
    )
    x = torch.randn(2, 5, 5, 7)
    y = model(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


@pytest.mark.parametrize("m", [0, 1, 2, 3])
def test_effective_kernel_support_is_two_m_plus_three(m):
    model = DT1DAdapter(C=3, M=m, no_pw=True)
    kernel = model._build_weighted_hcc_kernel_1d(0, 0, torch.device("cpu"), torch.float32)
    assert kernel.shape == (3, 1, 2 * m + 3)
    assert torch.allclose(kernel.abs().sum(dim=-1), torch.ones(3, 1), atol=1e-6)


@pytest.mark.parametrize(("channels", "group"), [(1, 16), (7, 3), (17, 8)])
def test_group_expansion_handles_remainder_channels(channels, group):
    model = DT1DAdapter(C=channels, M=1, alpha_group=group, no_pw=True)
    with torch.no_grad():
        for g in range(model.num_alpha_groups):
            model.alpha[0, 0, g, 0] = 1.0
            model.alpha[0, 0, g, 1] = float(g + 1)
    kernel = model._build_weighted_hcc_kernel_1d(0, 0, torch.device("cpu"), torch.float32)
    assert kernel.shape[0] == channels
    for start in range(0, channels, group):
        end = min(start + group, channels)
        for idx in range(start + 1, end):
            assert torch.allclose(kernel[start], kernel[idx])


@pytest.mark.parametrize("axis", ["h", "w", "hw"])
@pytest.mark.parametrize("dilations", ["1,2", "1,2,4"])
def test_axis_scale_weights_form_one_probability_distribution(axis, dilations):
    model = DT1DAdapter(
        C=8,
        axis=axis,
        dilations=dilations,
        scale_adaptive=True,
        no_pw=True,
    )
    weights = model.axis_scale_weights()
    assert weights is not None
    assert weights.shape == (model.num_axes, model.num_scales)
    assert not weights.requires_grad
    assert torch.all(weights >= 0)
    assert torch.allclose(weights.sum(), torch.tensor(1.0), atol=1e-7)


def test_nonadaptive_model_has_no_axis_scale_weights():
    model = DT1DAdapter(C=4, dilations="1", scale_adaptive=False, no_pw=True)
    assert model.axis_scale_logits is None
    assert model.axis_scale_weights() is None
    with pytest.raises(RuntimeError):
        model._compute_axis_scale_weights(torch.device("cpu"), torch.float32)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"C": 8, "M": 1, "axis": "hw", "dilations": "1", "no_pw": True},
        {"C": 8, "M": 2, "axis": "h", "dilations": "1,2", "no_pw": True},
        {"C": 16, "M": 1, "axis": "hw", "dilations": "1,2,4", "no_pw": False},
    ],
)
def test_parameter_breakdown_matches_actual_trainable_parameter_count(kwargs):
    model = DT1DAdapter(**kwargs)
    breakdown = model.parameter_count_breakdown()
    actual = sum(p.numel() for p in model.parameters())
    assert breakdown["total"] == actual
    assert breakdown["total"] == (
        breakdown["axial_alpha_and_gate"]
        + breakdown["axis_scale_logits"]
        + breakdown["pointwise"]
    )


def test_spatial_state_dict_round_trip_is_exact():
    torch.manual_seed(10)
    first = DT1DAdapter(C=6, M=2, dilations="1,2", no_pw=False, gate_init=0.03).eval()
    x = torch.randn(2, 6, 9, 7)
    expected = first(x).detach()
    buffer = io.BytesIO()
    torch.save(first.state_dict(), buffer)
    buffer.seek(0)
    second = DT1DAdapter(C=6, M=2, dilations="1,2", no_pw=False, gate_init=0.0).eval()
    second.load_state_dict(torch.load(buffer, weights_only=True))
    actual = second(x).detach()
    assert torch.equal(expected, actual)


def test_noncontiguous_spatial_input_is_supported():
    model = DT1DAdapter(C=6, M=1, dilations="1,2", no_pw=True, gate_init=0.01)
    x = torch.randn(2, 6, 7, 5).transpose(2, 3)
    assert not x.is_contiguous()
    y = model(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


@pytest.mark.parametrize("shape", [(2, 4, 1, 1), (1, 4, 1, 3), (1, 4, 2, 1)])
def test_reflect_padding_falls_back_safely_on_tiny_feature_maps(shape):
    model = DT1DAdapter(C=4, M=2, dilations="1,2", no_pw=True, gate_init=0.01)
    x = torch.randn(*shape)
    y = model(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def test_zero_gate_identity_has_expected_first_step_gradient_behavior():
    model = DT1DAdapter(C=4, M=1, no_pw=True, gate_init=0.0)
    x = torch.randn(2, 4, 6, 6, requires_grad=True)
    model(x).square().mean().backward()
    assert model.gate.grad is not None
    assert model.gate.grad.abs().item() > 0
    assert model.alpha.grad is not None
    assert torch.count_nonzero(model.alpha.grad) == 0


def test_nonzero_gate_allows_alpha_gradient():
    model = DT1DAdapter(C=4, M=1, dilations="1,2", no_pw=True, gate_init=0.02)
    x = torch.randn(2, 4, 6, 6)
    model(x).square().mean().backward()
    assert model.alpha.grad is not None
    assert torch.isfinite(model.alpha.grad).all()
    assert model.alpha.grad.abs().sum().item() > 0
    assert model.axis_scale_logits is not None
    assert model.axis_scale_logits.grad is not None


def test_single_optimizer_step_changes_proposal_output():
    torch.manual_seed(11)
    model = DT1DAdapter(C=4, M=1, dilations="1,2", no_pw=True, gate_init=0.02)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    x = torch.randn(2, 4, 6, 6)
    before = model(x).detach().clone()
    loss = model(x).square().mean()
    loss.backward()
    optimizer.step()
    after = model(x).detach()
    assert not torch.equal(before, after)
    assert torch.isfinite(after).all()


def test_double_precision_forward_is_finite_without_pointwise_layers():
    model = DT1DAdapter(C=3, M=1, no_pw=True, gate_init=0.02).double()
    x = torch.randn(2, 3, 5, 5, dtype=torch.float64)
    y = model(x)
    assert y.dtype == torch.float64
    assert torch.isfinite(y).all()


@pytest.mark.parametrize("value", [0.0, 1.0e4, -1.0e4])
def test_output_remains_finite_for_constant_inputs(value):
    model = DT1DAdapter(C=4, M=2, dilations="1,2,4", no_pw=True, gate_init=0.01)
    y = model(torch.full((1, 4, 5, 5), value))
    assert torch.isfinite(y).all()


@pytest.mark.parametrize(
    "x, message",
    [
        (torch.randn(2, 4, 5), "expects BCHW"),
        (torch.randn(2, 3, 5, 5), "Channel mismatch"),
    ],
)
def test_spatial_input_validation(x, message):
    model = DT1DAdapter(C=4)
    with pytest.raises(ValueError, match=message):
        model(x)


@pytest.mark.parametrize("grid", [(0, 4), (4, 0), (-1, 4)])
def test_invalid_token_grid_is_rejected(grid):
    with pytest.raises(ValueError, match="invalid grid_size"):
        HCCTokenAdapter(embed_dim=8, grid_size=grid)


@pytest.mark.parametrize(
    "x, message",
    [
        (torch.randn(2, 17, 8, 1), "expects BND"),
        (torch.randn(2, 17, 7), "embed_dim mismatch"),
        (torch.randn(2, 16, 8), "grid 4x4 implies 17"),
    ],
)
def test_token_input_validation(x, message):
    model = HCCTokenAdapter(embed_dim=8, grid_size=(4, 4))
    with pytest.raises(ValueError, match=message):
        model(x)


def test_token_class_token_is_bitwise_preserved_with_active_gate():
    model = HCCTokenAdapter(
        embed_dim=8,
        grid_size=(4, 4),
        M=2,
        dilations="1,2",
        no_pw=False,
        gate_init=0.05,
    )
    x = torch.randn(2, 17, 8)
    y = model(x)
    assert torch.equal(x[:, :1], y[:, :1])
    assert not torch.equal(x[:, 1:], y[:, 1:])


def test_token_state_dict_round_trip_is_exact():
    torch.manual_seed(12)
    first = HCCTokenAdapter(embed_dim=6, grid_size=(3, 2), dilations="1,2", gate_init=0.03).eval()
    x = torch.randn(2, 7, 6)
    expected = first(x).detach()
    second = HCCTokenAdapter(embed_dim=6, grid_size=(3, 2), dilations="1,2", gate_init=0.0).eval()
    second.load_state_dict(first.state_dict())
    assert torch.equal(expected, second(x).detach())


def test_legacy_per_channel_and_use_pw_arguments_are_translated():
    token = HCCTokenAdapter(
        embed_dim=8,
        grid_size=(2, 2),
        per_channel=True,
        use_pw=True,
        alpha_group=16,
        no_pw=True,
    )
    assert token.hcc.alpha_group == 1
    assert token.hcc.num_alpha_groups == 8
    assert token.hcc.no_pw is False


def test_all_public_proposal_aliases_resolve_to_canonical_classes():
    assert HCCAdapter is DT1DAdapter
    assert H1D_DT_Adapter is DT1DAdapter
    assert OneDDTAdapter is DT1DAdapter
    assert DT1DTokenAdapter is HCCTokenAdapter
