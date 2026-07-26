from dt1d_unified.registry import load_registry, methods


def test_all_cnn_baselines_registered():
    expected = {"full", "linear", "prompt", "conv", "adapter", "bam", "residual", "ssf", "lora_conv", "bitfit", "sidetune"}
    got = {x["name"] for x in load_registry()["cnn"]}
    assert got == expected


def test_all_vit_baselines_registered():
    expected = {
        "finetune", "linear", "partial-1", "partial-2", "partial-4", "tinytl-bias",
        "prompt", "prompt+bias", "prompt-noupdate", "cls", "cls-reinit",
        "cls+prompt", "cls-reinit+prompt", "adapter-pfeiffer", "side",
    }
    got = {x["name"] for x in load_registry()["vit"]}
    assert got == expected


def test_proposal_available_for_both_families():
    for family in ("cnn", "vit"):
        available = set(methods(family))
        assert {"hcc", "dt", "dt1d", "whc_dt1d"} <= available
