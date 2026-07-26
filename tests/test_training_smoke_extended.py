from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from dt1d_unified.proposal.dt1d import DT1DAdapter, HCCTokenAdapter
from conftest import install_minimal_fvcore_stub, install_minimal_timm_stub


class _TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 6, 3, padding=1)
        self.adapter = DT1DAdapter(C=6, M=1, dilations="1,2", no_pw=True, gate_init=0.02)
        self.head = nn.Linear(6, 4)

    def forward(self, x):
        x = torch.relu(self.stem(x))
        x = self.adapter(x).mean(dim=(-1, -2))
        return self.head(x)


class _TinyTokenClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(3, 8, kernel_size=4, stride=4)
        self.cls = nn.Parameter(torch.zeros(1, 1, 8))
        self.adapter = HCCTokenAdapter(
            embed_dim=8, grid_size=(4, 4), M=1, dilations="1,2", no_pw=True, gate_init=0.02
        )
        self.head = nn.Linear(8, 3)

    def forward(self, x):
        patches = self.patch(x).flatten(2).transpose(1, 2)
        cls = self.cls.expand(x.shape[0], -1, -1)
        tokens = self.adapter(torch.cat([cls, patches], dim=1))
        return self.head(tokens[:, 1:].mean(dim=1))


@pytest.mark.parametrize("model_cls, input_shape, classes", [(_TinyCNN, (4, 3, 12, 12), 4), (_TinyTokenClassifier, (4, 3, 16, 16), 3)])
def test_end_to_end_optimizer_step_on_synthetic_classification(model_cls, input_shape, classes):
    torch.manual_seed(21)
    model = model_cls()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    x = torch.randn(*input_shape)
    target = torch.arange(input_shape[0]) % classes
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    logits = model(x)
    loss = nn.CrossEntropyLoss()(logits, target)
    assert torch.isfinite(loss)
    loss.backward()
    optimizer.step()
    changed = [name for name, p in model.named_parameters() if not torch.equal(before[name], p.detach())]
    assert changed
    assert torch.isfinite(model(x)).all()


def test_checkpoint_restores_model_and_optimizer_state(tmp_path):
    torch.manual_seed(22)
    model = _TinyCNN()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    x = torch.randn(3, 3, 10, 10)
    target = torch.tensor([0, 1, 2])
    loss = nn.CrossEntropyLoss()(model(x), target)
    loss.backward()
    optimizer.step()

    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": 3}, checkpoint)

    restored = _TinyCNN()
    restored_optimizer = torch.optim.SGD(restored.parameters(), lr=0.05, momentum=0.9)
    payload = torch.load(checkpoint, weights_only=False)
    restored.load_state_dict(payload["model"])
    restored_optimizer.load_state_dict(payload["optimizer"])
    assert payload["epoch"] == 3
    assert torch.equal(model(x).detach(), restored(x).detach())
    assert restored_optimizer.state_dict()["state"]


def test_cnn_train_and_evaluate_loop_runs_on_cpu():
    install_minimal_timm_stub()
    from dt1d_unified.engine.cnn.trainer import evaluate, train_one_epoch

    torch.manual_seed(23)
    images = torch.randn(8, 3, 12, 12)
    targets = torch.arange(8) % 4
    loader = DataLoader(TensorDataset(images, targets), batch_size=4, shuffle=False)
    model = _TinyCNN()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    stats = train_one_epoch(
        model=model,
        criterion=nn.CrossEntropyLoss(),
        data_loader=loader,
        optimizer=optimizer,
        device=torch.device("cpu"),
        epoch=0,
        loss_scaler=None,
        use_amp=False,
    )
    assert "loss" in stats and torch.isfinite(torch.tensor(stats["loss"]))
    eval_stats = evaluate(loader, model, torch.device("cpu"), use_amp=False, measure_latency=True)
    assert {"loss", "acc1", "latency_ms_per_image", "fps"} <= set(eval_stats)
    assert all(torch.isfinite(torch.tensor(float(v))) for v in eval_stats.values())


def test_vit_softmax_loss_and_scheduler_run():
    install_minimal_fvcore_stub()
    from dt1d_unified.solver.vit.losses import build_loss
    from dt1d_unified.solver.vit.lr_scheduler import make_scheduler

    cfg = SimpleNamespace(SOLVER=SimpleNamespace(LOSS="softmax"))
    loss_fn = build_loss(cfg)
    logits = torch.tensor([[3.0, 1.0], [0.2, 1.8]], requires_grad=True)
    labels = torch.tensor([0, 1])
    loss = loss_fn(logits, labels, [1.0, 1.0])
    loss.backward()
    assert torch.isfinite(loss)
    assert logits.grad is not None

    parameter = nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    params = SimpleNamespace(SCHEDULER="cosine", WARMUP_EPOCH=2, TOTAL_EPOCH=6)
    scheduler = make_scheduler(optimizer, params)
    values = []
    for _ in range(6):
        optimizer.step()
        scheduler.step()
        values.append(optimizer.param_groups[0]["lr"])
    assert all(v >= 0 for v in values)
    assert values[-1] == pytest.approx(0.0)
