"""Dataset shape, dtype, range and determinism tests."""

from __future__ import annotations

import torch

from quantdistillvit.config import Config
from quantdistillvit.data import SyntheticRoadScene, get_dataloaders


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
