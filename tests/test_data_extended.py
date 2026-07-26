from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from torchvision import transforms as T

from dt1d_unified.data.cnn import build as cnn_data


class _DummyDataset(torch.utils.data.Dataset):
    def __init__(self, n: int):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        return index


def test_deterministic_train_validation_split_is_disjoint_and_complete():
    base = _DummyDataset(25)
    train_a = cnn_data._split_subset(base, "train", val_ratio=0.2, seed=17)
    val_a = cnn_data._split_subset(base, "val", val_ratio=0.2, seed=17)
    train_b = cnn_data._split_subset(base, "train", val_ratio=0.2, seed=17)
    assert train_a.indices == train_b.indices
    assert set(train_a.indices).isdisjoint(val_a.indices)
    assert set(train_a.indices) | set(val_a.indices) == set(range(25))
    assert len(val_a) == 5


def test_split_subset_rejects_test_split():
    with pytest.raises(ValueError, match="train/val"):
        cnn_data._split_subset(_DummyDataset(10), "test")


@pytest.mark.parametrize(
    ("alias", "expected_name"),
    [
        ("cifar-10", "_build_cifar10"),
        ("cifar_100", "_build_cifar100"),
        ("fashionmnist", "_build_fashion_mnist"),
        ("flowers102", "_build_flowers102"),
        ("oxford_pets", "_build_pets"),
        ("cars", "_build_cars"),
        ("traffic_signs", "_build_gtsrb"),
        ("mscoco2017", "_build_coco"),
    ],
)
def test_cnn_dataset_alias_resolution(alias, expected_name):
    assert cnn_data._resolve_builder(alias).__name__ == expected_name


def test_unknown_cnn_dataset_is_rejected():
    with pytest.raises(NotImplementedError, match="Unsupported dataset"):
        cnn_data._resolve_builder("not_a_dataset")


@pytest.mark.parametrize("split", ["TRAIN", "Val", "test"])
def test_build_dataset_split_normalizes_case_before_router(monkeypatch, split):
    marker = object()
    monkeypatch.setattr(cnn_data, "_resolve_builder", lambda name: lambda args, split: (marker, 3))
    dataset, classes = cnn_data.build_dataset_split(SimpleNamespace(dataset="x"), split)
    assert dataset is marker
    assert classes == 3


def test_build_dataset_split_rejects_invalid_split():
    with pytest.raises(ValueError, match="train/val/test"):
        cnn_data.build_dataset_split(SimpleNamespace(dataset="x"), "dev")


def test_grayscale_transform_expands_to_three_channels_and_requested_size():
    args = SimpleNamespace(input_size=18, train_aug="none", imagenet_norm=False)
    transform = cnn_data._img_transforms(args, is_train=False)
    image = Image.new("L", (9, 11), color=127)
    tensor = transform(image)
    assert tensor.shape == (3, 18, 18)
    assert torch.allclose(tensor[0], tensor[1])
    assert torch.allclose(tensor[1], tensor[2])


@pytest.mark.parametrize(
    "annotation",
    [
        {"a.png": 5, "b.png": 9},
        [{"im_path": "/arbitrary/a.png", "class": 5}, {"im_path": "b.png", "class": 9}],
        [["a.png", 5], ["b.png", 9]],
    ],
)
def test_vit_json_dataset_accepts_supported_annotation_formats(tmp_path, monkeypatch, annotation):
    from dt1d_unified.data.vit.datasets import json_dataset as json_ds

    for name in ("a.png", "b.png"):
        Image.new("RGB", (8, 8), color=(10, 20, 30)).save(tmp_path / name)
    (tmp_path / "train.json").write_text(json.dumps(annotation), encoding="utf-8")
    monkeypatch.setattr(json_ds, "get_transforms", lambda split, size: T.ToTensor())

    cfg = SimpleNamespace(DATA=SimpleNamespace(
        NAME="OxfordFlowers",
        DATAPATH=str(tmp_path),
        PERCENTAGE=1.0,
        CROPSIZE=8,
        NUMBER_CLASSES=2,
    ))
    dataset = json_ds.FlowersDataset(cfg, "train")
    assert len(dataset) == 2
    assert dataset.get_info() == (2, 2)
    sample = dataset[0]
    assert sample["image"].shape == (3, 8, 8)
    assert sample["label"] in {0, 1}
    assert dataset.get_class_weights("none") == [1.0, 1.0]


def test_vit_json_dataset_rejects_unsupported_annotation_entry(tmp_path, monkeypatch):
    from dt1d_unified.data.vit.datasets import json_dataset as json_ds

    Image.new("RGB", (8, 8)).save(tmp_path / "a.png")
    (tmp_path / "train.json").write_text(json.dumps([{"bad": "entry"}]), encoding="utf-8")
    monkeypatch.setattr(json_ds, "get_transforms", lambda split, size: T.ToTensor())
    cfg = SimpleNamespace(DATA=SimpleNamespace(
        NAME="OxfordFlowers", DATAPATH=str(tmp_path), PERCENTAGE=1.0,
        CROPSIZE=8, NUMBER_CLASSES=1,
    ))
    with pytest.raises(ValueError, match="Unsupported annotation entry"):
        json_ds.FlowersDataset(cfg, "train")


def test_vit_logging_and_local_path_manager_work_without_optional_extras(tmp_path, caplog):
    from dt1d_unified.utils.vit.file_io import PathManager
    from dt1d_unified.utils.vit import logging as vit_logging

    path = tmp_path / "nested" / "sample.txt"
    PathManager.mkdirs(str(path.parent))
    with PathManager.open(str(path), "w", encoding="utf-8") as handle:
        handle.write("ok")
    assert PathManager.exists(str(path))
    assert path.read_text(encoding="utf-8") == "ok"

    with caplog.at_level("INFO"):
        vit_logging.log_json_stats({"_type": "train_epoch", "loss": 0.25})
