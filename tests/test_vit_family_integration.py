from __future__ import annotations

import logging as pylogging
import sys
import types
from types import SimpleNamespace

import torch
import torch.nn as nn


class TinyEncoder(nn.Module):
    def __init__(self, feat_dim: int = 8):
        super().__init__()
        self.feat_dim = feat_dim
        self.input_proj = nn.Linear(3, feat_dim)

        self.transformer = nn.Module()
        self.transformer.embeddings = nn.Module()
        self.transformer.embeddings.cls_token = nn.Parameter(torch.zeros(1, 1, feat_dim))
        self.transformer.embeddings.prompt_embeddings = nn.Parameter(torch.zeros(1, 2, feat_dim))
        self.transformer.embeddings.patch_embeddings = nn.Linear(feat_dim, feat_dim)

        self.transformer.encoder = nn.Module()
        self.transformer.encoder.layer = nn.ModuleList([
            nn.Sequential(nn.Linear(feat_dim, feat_dim), nn.ReLU()) for _ in range(4)
        ])
        self.transformer.encoder.encoder_norm = nn.LayerNorm(feat_dim)
        self.adapter = nn.Linear(feat_dim, feat_dim)

    def forward(self, x):
        # Convert an image batch to a small feature vector without external weights.
        x = x.mean(dim=(-1, -2))
        x = self.input_proj(x)
        for block in self.transformer.encoder.layer:
            x = block(x)
        x = self.transformer.encoder.encoder_norm(x)
        return x + 0.0 * self.adapter(x)


def _install_vit_stubs(monkeypatch):
    build_name = "dt1d_unified.models.vit.build_vit_backbone"
    build_mod = types.ModuleType(build_name)

    def build(*args, **kwargs):
        return TinyEncoder(8), 8

    build_mod.build_vit_sup_models = build
    build_mod.build_swin_model = build
    build_mod.build_mocov3_model = build
    build_mod.build_mae_model = build
    monkeypatch.setitem(sys.modules, build_name, build_mod)

    log_name = "dt1d_unified.utils.vit.logging"
    log_mod = types.ModuleType(log_name)
    log_mod.get_logger = lambda name: pylogging.getLogger(name)
    monkeypatch.setitem(sys.modules, log_name, log_mod)

    import torchvision.models as tv_models

    class TinyAlexNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(nn.Conv2d(3, 256, 1), nn.ReLU())
            self.avgpool = nn.AdaptiveAvgPool2d((6, 6))

    monkeypatch.setattr(tv_models, "alexnet", lambda *args, **kwargs: TinyAlexNet())


def _cfg(transfer_type: str):
    return SimpleNamespace(
        MODEL=SimpleNamespace(
            TRANSFER_TYPE=transfer_type,
            PROMPT=SimpleNamespace(LOCATION="prepend"),
            ADAPTER=SimpleNamespace(NAME="Pfeiffer", STYLE="Pfeiffer"),
            MODEL_ROOT="",
            MLP_NUM=0,
        ),
        DATA=SimpleNamespace(
            FEATURE="sup_vitb16_imagenet21k",
            CROPSIZE=32,
            NUMBER_CLASSES=5,
        ),
    )


def test_all_vit_transfer_routes_build_forward_and_keep_original_trainability(monkeypatch):
    _install_vit_stubs(monkeypatch)
    # Import only after stubs are installed.
    sys.modules.pop("dt1d_unified.models.vit.vit_models", None)
    from dt1d_unified.models.vit.vit_models import ViT

    routes = [
        "end2end", "linear", "partial-1", "partial-2", "partial-4", "tinytl-bias",
        "prompt", "prompt+bias", "prompt-noupdate", "cls", "cls-reinit",
        "cls+prompt", "cls-reinit+prompt", "adapter", "side",
    ]

    for route in routes:
        model = ViT(_cfg(route), load_pretrain=False)
        model.eval()
        with torch.no_grad():
            output = model(torch.randn(2, 3, 32, 32))
        assert output.shape == (2, 5), route

        enc_trainable = [name for name, p in model.enc.named_parameters() if p.requires_grad]
        head_trainable = [name for name, p in model.head.named_parameters() if p.requires_grad]
        assert head_trainable, route

        if route == "linear" or route == "prompt-noupdate" or route == "side":
            assert not enc_trainable, (route, enc_trainable)
        elif route == "adapter":
            assert enc_trainable and all("adapter" in name for name in enc_trainable), enc_trainable
        elif route == "prompt":
            assert enc_trainable and all("prompt" in name for name in enc_trainable), enc_trainable
        elif route == "prompt+bias":
            assert enc_trainable and all("prompt" in name or "bias" in name for name in enc_trainable), enc_trainable
        elif route == "cls" or route == "cls-reinit":
            assert enc_trainable == ["transformer.embeddings.cls_token"], enc_trainable
        elif route in ("cls+prompt", "cls-reinit+prompt"):
            assert enc_trainable and all("cls_token" in name or "prompt" in name for name in enc_trainable), enc_trainable
        elif route == "tinytl-bias":
            assert enc_trainable and all("bias" in name for name in enc_trainable), enc_trainable
        elif route == "end2end":
            assert len(enc_trainable) == len(list(model.enc.named_parameters()))
        else:
            assert enc_trainable, route
