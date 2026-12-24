"""Dataset shape, dtype, range and determinism tests."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from quantdistillvit.config import Config
from quantdistillvit.data import PetMultiTask, SyntheticRoadScene, get_dataloaders


def tiny_config(**overrides) -> Config:
    """Small synthetic configuration shared by fast unit tests."""
    cfg = Config(
        dim=48,
        depth=2,
        heads=3,
        batch_size=4,
        epochs=1,
        synthetic=True,
        max_train=8,
        max_val=4,
        max_test=4,
        seed=7,
    )
    return cfg.with_overrides(**overrides)


def test_batch_shapes_and_dtypes():
    cfg = tiny_config()
    loaders = get_dataloaders(cfg)
    batch = next(iter(loaders["train"]))
    assert batch["image"].shape == (4, 3, 64, 64)
    assert batch["image"].dtype == torch.float32
    assert batch["seg"].shape == (4, 64, 64)
    assert batch["seg"].dtype == torch.int64
    assert batch["cls"].shape == (4,)
    assert batch["binary"].shape == (4,)
    assert batch["image"].min() >= 0.0 and batch["image"].max() <= 1.0
    assert int(batch["seg"].min()) >= 0 and int(batch["seg"].max()) < cfg.seg_classes
    assert int(batch["cls"].min()) >= 0 and int(batch["cls"].max()) < cfg.num_classes
    assert set(batch["binary"].tolist()).issubset({0, 1})
    assert loaders["info"]["source"] == "synthetic-road-scene"


def test_determinism_under_fixed_seed():
    first = SyntheticRoadScene(2, 64, 123, "test")[0]
    second = SyntheticRoadScene(2, 64, 123, "test")[0]
    assert torch.equal(first["image"], second["image"])
    assert torch.equal(first["seg"], second["seg"])
    assert first["cls"].item() == second["cls"].item()
    assert first["binary"].item() == second["binary"].item()


def test_dataloader_order_is_reproducible():
    cfg = tiny_config()
    loader_a = get_dataloaders(cfg)["train"]
    loader_b = get_dataloaders(cfg)["train"]
    batch_a = next(iter(loader_a))
    batch_b = next(iter(loader_b))
    assert torch.equal(batch_a["image"], batch_b["image"])
    assert torch.equal(batch_a["seg"], batch_b["seg"])


class _FakePet:
    """Two samples in torchvision's format: breed 0 is a cat, breed 1 a dog."""

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs

    def __iter__(self):
        mask = Image.fromarray(np.array([[1, 2], [3, 2]], dtype=np.uint8))
        for breed, is_dog in ((0, 0), (1, 1)):
            yield Image.new("RGB", (2, 2), "white"), (breed, is_dog, mask)


def test_pet_labels_follow_torchvision(monkeypatch, tmp_path):
    monkeypatch.setattr("torchvision.datasets.OxfordIIITPet", _FakePet)
    data = PetMultiTask(str(tmp_path), "test", 2)
    assert [int(data[i]["cls"]) for i in range(2)] == [0, 1]
    assert [int(data[i]["binary"]) for i in range(2)] == [0, 1]
    assert data[0]["seg"].tolist() == [[1, 0], [2, 0]]


def test_missing_pet_data_does_not_fall_back_to_synthetic(monkeypatch, tmp_path):
    def unavailable(**kwargs):
        raise RuntimeError("no network")

    monkeypatch.delenv("QDV_SYNTHETIC", raising=False)
    monkeypatch.setattr("torchvision.datasets.OxfordIIITPet", unavailable)
    with pytest.raises(RuntimeError, match="no network"):
        get_dataloaders(tiny_config(synthetic=False, data_root=str(tmp_path)))
