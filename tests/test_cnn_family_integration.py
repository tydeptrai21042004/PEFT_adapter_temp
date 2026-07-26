from __future__ import annotations

import sys
import types

import torch
import torch.nn as nn


def _install_minimal_timm_stub() -> None:
    if "timm" in sys.modules:
        return
    timm = types.ModuleType("timm")
    data = types.ModuleType("timm.data")
    mixup_mod = types.ModuleType("timm.data.mixup")
    loss = types.ModuleType("timm.loss")
    utils = types.ModuleType("timm.utils")

    class Mixup:
        def __init__(self, *args, **kwargs):
            pass
        def __call__(self, x, y):
            return x, y

    class ModelEma:
        def __init__(self, model, *args, **kwargs):
            self.ema = model
        def update(self, model):
            self.ema = model

    class LabelSmoothingCrossEntropy(nn.CrossEntropyLoss):
        pass

    class SoftTargetCrossEntropy(nn.Module):
        def forward(self, x, target):
            return torch.sum(-target * torch.log_softmax(x, dim=-1), dim=-1).mean()

    def accuracy(output, target, topk=(1,)):
        maxk = min(max(topk), output.shape[1])
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.reshape(1, -1).expand_as(pred))
        return [correct[: min(k, maxk)].reshape(-1).float().sum() * 100.0 / target.numel() for k in topk]

    def get_state_dict(model_ema):
        obj = getattr(model_ema, "ema", model_ema)
        return obj.state_dict()

    data.Mixup = Mixup
    mixup_mod.Mixup = Mixup
    utils.ModelEma = ModelEma
    utils.accuracy = accuracy
    utils.get_state_dict = get_state_dict
    loss.LabelSmoothingCrossEntropy = LabelSmoothingCrossEntropy
    loss.SoftTargetCrossEntropy = SoftTargetCrossEntropy
    timm.data = data
    timm.loss = loss
    timm.utils = utils

    sys.modules.update({
        "timm": timm,
        "timm.data": data,
        "timm.data.mixup": mixup_mod,
        "timm.loss": loss,
        "timm.utils": utils,
    })


def _runner():
    _install_minimal_timm_stub()
    from dt1d_unified.runners.cnn import train
    return train


def _args(method: str):
    train = _runner()
    parser = train.get_args_parser()
    args = parser.parse_args([
        "--backbone", "resnet18",
        "--weights", "none",
        "--pretrained", "False",
        "--tuning_method", method,
        "--nb_classes", "5",
        "--input_size", "32",
        "--device", "cpu",
        "--use_amp", "False",
        "--profile_efficiency", "False",
        "--save_ckpt", "False",
        "--final_test", "False",
        "--batch_size", "1",
        "--num_workers", "0",
        "--bam_insert", "stage",
        "--bam_stages", "1,2,3,4",
        "--dt_no_pw", "True",
    ])
    return train.canonicalize_args(args)


def test_all_cnn_training_routes_build_and_forward_without_download():
    train = _runner()
    methods = ["full", "linear", "bitfit", "conv", "adapter", "hcc", "bam", "residual", "ssf", "lora_conv", "sidetune"]
    for method in methods:
        args = _args(method)
        model, adapter_ids = train.build_model_for_experiment(args)
        model = train.set_trainability_policy(model, args, extra_adapter_param_ids=adapter_ids)
        model.eval()
        with torch.no_grad():
            output = model(torch.randn(1, 3, 32, 32))
        assert output.shape == (1, 5), method
        assert any(p.requires_grad for p in model.parameters()), method
