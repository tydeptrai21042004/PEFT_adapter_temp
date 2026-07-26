from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOTS = (
    ROOT / "source_roots/core/src",
    ROOT / "source_roots/data/src",
    ROOT / "source_roots/models/src",
    ROOT / "source_roots/runtime/src",
)
for source_root in reversed(SOURCE_ROOTS):
    value = str(source_root)
    if value not in sys.path:
        sys.path.insert(0, value)


def install_minimal_timm_stub() -> None:
    """Install only the timm symbols imported by the preserved CNN runner."""
    import sys
    import types
    import torch
    import torch.nn as nn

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
        return getattr(model_ema, "ema", model_ema).state_dict()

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


def install_minimal_fvcore_stub() -> None:
    """Install a small CfgNode compatible with configuration and scheduler imports."""
    import copy
    import sys
    import types

    if "fvcore.common.config" in sys.modules:
        return

    class CfgNode:
        def __init__(self, init_dict=None):
            if init_dict:
                for key, value in init_dict.items():
                    setattr(self, key, value)
        def clone(self):
            return copy.deepcopy(self)
        def dump(self, *args, **kwargs):
            return repr(self.__dict__)

    fvcore = types.ModuleType("fvcore")
    common = types.ModuleType("fvcore.common")
    config = types.ModuleType("fvcore.common.config")
    config.CfgNode = CfgNode
    common.config = config
    fvcore.common = common
    sys.modules.update({
        "fvcore": fvcore,
        "fvcore.common": common,
        "fvcore.common.config": config,
    })
