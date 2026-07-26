from __future__ import annotations

from argparse import Namespace

import pytest

from dt1d_unified import cli


def test_root_cli_verify_command_passes(capsys):
    assert cli.main(["verify"]) == 0
    output = capsys.readouterr().out
    assert "canonical proposal integrity" in output


def test_root_cli_list_has_every_family_heading(capsys):
    assert cli.main(["list"]) == 0
    output = capsys.readouterr().out
    assert "CNN baselines" in output
    assert "VIT baselines" in output
    assert "Proposal aliases" in output


def test_root_cli_rejects_unknown_command():
    with pytest.raises(SystemExit) as exc:
        cli.main(["unknown-command"])
    assert exc.value.code == 2


@pytest.mark.parametrize(("family", "dependency"), [("cnn", "timm"), ("vit", "fvcore")])
def test_train_command_gives_clear_dependency_remedy(monkeypatch, capsys, family, dependency):
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: None if name == dependency else object())
    result = cli.cmd_train(Namespace(family=family), ["--", "--help"])
    captured = capsys.readouterr()
    assert result == 2
    assert f"Missing {family.upper()} runtime dependencies" in captured.err
    assert dependency in captured.err
    assert "pip install" in captured.err
    assert "Traceback" not in captured.err


@pytest.mark.parametrize("family", ["cnn", "vit"])
def test_train_command_forwards_arguments_when_dependencies_exist(monkeypatch, family):
    calls = {}
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: object())

    def fake_forward(module, argv):
        calls["module"] = module
        calls["argv"] = argv
        return 7

    monkeypatch.setattr(cli, "_forward", fake_forward)
    result = cli.cmd_train(Namespace(family=family), ["--", "--help"])
    assert result == 7
    assert calls == {
        "module": f"dt1d_unified.runners.{family}.train",
        "argv": ["--help"],
    }
