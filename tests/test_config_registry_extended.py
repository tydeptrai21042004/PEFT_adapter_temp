from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from conftest import install_minimal_fvcore_stub, install_minimal_timm_stub

from dt1d_unified.registry import load_registry, methods

ROOT = Path(__file__).resolve().parents[1]


def _all_yaml_files():
    return sorted((ROOT / "configs").rglob("*.yaml"))


@pytest.mark.parametrize("path", _all_yaml_files(), ids=lambda p: str(p.relative_to(ROOT)))
def test_every_yaml_configuration_parses(path):
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(content, dict)
    assert content


@pytest.mark.parametrize("path", _all_yaml_files(), ids=lambda p: str(p.relative_to(ROOT)))
def test_every_declared_base_configuration_exists(path):
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    base = content.get("_BASE_")
    if base:
        resolved = (path.parent / base).resolve()
        assert resolved.is_file(), f"{path}: missing base file {resolved}"


def test_hcc_example_configuration_exposes_all_runtime_knobs():
    path = ROOT / "configs" / "vit" / "finetune" / "flowers_hcc_adapter_hcc.yaml"
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    hcc = content["MODEL"]["ADAPTER"]["HCC"]
    required = {
        "M", "H", "AXIS", "DILATIONS", "SCALE_ADAPTIVE",
        "SEPARATE_AXIS_KERNELS", "GATE_TEMPERATURE", "ALPHA_GROUP",
        "TIE_SYM", "NO_PW", "PW_RATIO", "PW_GROUPS", "USE_BN",
        "RESIDUAL_SCALE", "GATE_INIT", "PADDING",
    }
    assert required <= set(hcc)
    assert content["MODEL"]["ADAPTER"]["NAME"] == "HCC"


def test_registry_has_no_duplicate_names_per_family():
    registry = load_registry()
    for family in ("cnn", "vit"):
        names = [item["name"] for item in registry[family]]
        assert len(names) == len(set(names))


def test_proposal_aliases_have_no_duplicates_and_are_available_to_both_families():
    registry = load_registry()
    aliases = registry["proposal"]["aliases"]
    assert len(aliases) == len(set(aliases))
    for family in ("cnn", "vit"):
        available = methods(family)
        assert set(aliases) <= set(available)


def test_unknown_registry_family_is_rejected():
    with pytest.raises(ValueError, match="Unknown family"):
        methods("rnn")


def test_default_vit_configuration_can_be_cloned_without_shared_mutation():
    install_minimal_fvcore_stub()
    from dt1d_unified.configs.vit.config import get_cfg

    first = get_cfg()
    second = get_cfg()
    first.MODEL.ADAPTER.HCC.M = 99
    assert second.MODEL.ADAPTER.HCC.M == 1
    assert first is not second


def test_default_vit_hcc_config_matches_static_gate_proposal():
    install_minimal_fvcore_stub()
    from dt1d_unified.configs.vit.config import get_cfg

    cfg = get_cfg()
    assert cfg.MODEL.ADAPTER.HCC.SCALE_ADAPTIVE is True
    assert cfg.MODEL.ADAPTER.HCC.INPUT_ADAPTIVE_GATE is False
    assert cfg.MODEL.ADAPTER.HCC.DILATIONS == "1,2,4"
    assert cfg.MODEL.ADAPTER.HCC.AXIS in {"h", "w", "hw"}


@pytest.mark.parametrize(
    ("alias", "canonical"),
    [
        ("dt", "hcc"),
        ("1d-dt", "hcc"),
        ("dt1d", "hcc"),
        ("hcc_adapter", "hcc"),
        ("bam_adapter", "bam"),
        ("lora", "lora_conv"),
        ("ra", "residual"),
        ("side-tuning", "sidetune"),
        ("full_finetune", "full"),
        ("linear_probe", "linear"),
    ],
)
def test_cnn_command_aliases_are_canonicalized(alias, canonical):
    install_minimal_timm_stub()
    from dt1d_unified.runners.cnn.train import canonicalize_args, get_args_parser

    args = get_args_parser().parse_args(["--tuning_method", alias])
    args = canonicalize_args(args)
    assert args.tuning_method == canonical


@pytest.mark.parametrize(
    ("method", "frozen"),
    [
        ("full", False),
        ("linear", True),
        ("hcc", True),
        ("bam", True),
        ("residual", True),
        ("ssf", True),
        ("lora_conv", True),
        ("bitfit", True),
        ("sidetune", True),
    ],
)
def test_cnn_freeze_policy_is_set_by_canonicalizer(method, frozen):
    install_minimal_timm_stub()
    from dt1d_unified.runners.cnn.train import canonicalize_args, get_args_parser

    args = get_args_parser().parse_args(["--tuning_method", method])
    args = canonicalize_args(args)
    assert args.freeze_backbone is frozen


def test_cnn_dt_flags_override_legacy_hcc_fields():
    install_minimal_timm_stub()
    from dt1d_unified.runners.cnn.train import canonicalize_args, get_args_parser

    args = get_args_parser().parse_args([
        "--tuning_method", "dt1d",
        "--dt_M", "3",
        "--dt_dilations", "1,3,5",
        "--dt_axis", "h",
        "--dt_gate_init", "0.02",
        "--dt_no_pw", "True",
    ])
    args = canonicalize_args(args)
    assert args.tuning_method == "hcc"
    assert args.hcc_M == 3
    assert args.hcc_dilations == "1,3,5"
    assert args.hcc_axis == "h"
    assert args.hcc_gate_init == pytest.approx(0.02)
    assert args.hcc_use_pw is False
