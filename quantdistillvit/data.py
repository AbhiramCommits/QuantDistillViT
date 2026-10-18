"""Three-task perception data: Oxford-IIIT Pet with a deterministic synthetic fallback.

Both data paths return batches as dictionaries::

    {"image": float32 [B, 3, 64, 64],
     "seg":   int64   [B, 64, 64],   # 0 background, 1 pet/vehicle, 2 boundary/pedestrian
     "cls":   int64   [B],           # 37-way breed (Pet) or synthetic scene class
     "binary": int64  [B]}           # species (Pet) or object-present (synthetic)
"""

from __future__ import annotations

import logging
import os
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset, Subset, random_split

from .config import Config
from .utils import set_seed

LOGGER = logging.getLogger(__name__)

# Oxford-IIIT Pet has 12 cat breeds followed by 25 dog breeds in sorted order.
PET_NUM_CAT_BREEDS = 12


class PetMultiTask(Dataset):
    """Oxford-IIIT Pet resized to 64x64 with category, trimap and species labels."""

    def __init__(self, root: str, split: str, img_size: int, download: bool = True) -> None:
        from torchvision.datasets import OxfordIIITPet

        self.ds = OxfordIIITPet(
            root=root,
            split=split,
            target_types=("category", "segmentation"),
            download=download,
        )
        self.img_size = img_size

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        image, (category, mask) = self.ds[index]
        image = image.convert("RGB").resize((self.img_size, self.img_size), Image.BILINEAR)
        mask = mask.resize((self.img_size, self.img_size), Image.NEAREST)
        img = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
        seg = np.asarray(mask, dtype=np.int64)
        # torchvision trimap: 1=pet, 2=background, 3=boundary -> 0/1/2.
        seg = np.where(seg == 1, 1, np.where(seg == 2, 0, 2)).astype(np.int64)
        label = int(category) - 1
        binary = int(label >= PET_NUM_CAT_BREEDS)
        return {
            "image": torch.from_numpy(img),
            "seg": torch.from_numpy(seg),
            "cls": torch.tensor(label, dtype=torch.long),
            "binary": torch.tensor(binary, dtype=torch.long),
        }


class SyntheticRoadScene(Dataset):
    """Deterministic procedural road scenes (vehicles/pedestrians/background).

    Each index has its own ``numpy.random.RandomState(seed + index)`` stream, so
    the bytes are reproducible across processes and machines.  The 37-way
    "dominant object class" encodes shape, colour bucket and vertical position
    of the largest object (class 0 means an empty scene).
    """

    def __init__(self, n: int, img_size: int, seed: int, split: str = "train") -> None:
        self.n = n
        self.img_size = img_size
        self.seed = seed + {"train": 0, "val": 100_003, "test": 200_003}.get(split, 0)
        self.split = split
        self._cache: dict[int, dict[str, torch.Tensor]] = {}

    def __len__(self) -> int:
        return self.n

    def _make(self, index: int) -> dict[str, torch.Tensor]:
        rng = np.random.RandomState(self.seed + index)
        size = self.img_size
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)

        # Smooth random gradient background with mild noise.
        c0 = rng.randint(40, 200, size=3).astype(np.float32)
        c1 = rng.randint(40, 200, size=3).astype(np.float32)
        if rng.rand() < 0.5:
            alpha = (xx / (size - 1))[..., None]
        else:
            alpha = (yy / (size - 1))[..., None]
        image = c0[None, None, :] * (1.0 - alpha) + c1[None, None, :] * alpha
        image += rng.randn(size, size, 3).astype(np.float32) * 3.0
        image = np.clip(image, 0, 255).astype(np.uint8)

        pil = Image.fromarray(image, mode="RGB")
        draw = ImageDraw.Draw(pil)
        mask = np.zeros((size, size), dtype=np.uint8)

        objects: list[dict[str, Any]] = []
        n_obj = int(rng.choice([0, 1, 1, 2, 2, 3], p=[0.12, 0.28, 0.2, 0.2, 0.12, 0.08]))
        for _ in range(n_obj):
            is_vehicle = bool(rng.rand() < 0.58)
            w = int(rng.randint(size // 8, size // 2))
            h = int(rng.randint(size // 8, size // 2))
            if not is_vehicle:  # pedestrians are relatively tall
                w = max(4, int(w * 0.55))
                h = min(size - 2, int(h * 1.45))
            x0 = int(rng.randint(0, max(1, size - w)))
            y0 = int(rng.randint(0, max(1, size - h)))
            color = tuple(int(c) for c in rng.randint(20, 240, size=3))
            shape = "rect" if is_vehicle else "ellipse"
            draw.rectangle([x0, y0, x0 + w - 1, y0 + h - 1], fill=color) if is_vehicle else None
            if not is_vehicle:
                draw.ellipse([x0, y0, x0 + w - 1, y0 + h - 1], fill=color)
            objects.append(
                {
                    "vehicle": is_vehicle,
                    "box": (x0, y0, w, h),
                    "color": color,
                    "area": w * h,
                    "shape": shape,
                }
            )

        # Draw masks back-to-front so the largest object remains visible last.
        for obj in sorted(objects, key=lambda o: o["area"]):
            x0, y0, w, h = obj["box"]
            cls_id = 1 if obj["vehicle"] else 2
            mask[y0 : y0 + h, x0 : x0 + w] = cls_id

        img = np.asarray(pil, dtype=np.float32).transpose(2, 0, 1) / 255.0
        if objects:
            dominant = max(objects, key=lambda o: o["area"])
            color_bucket = min(5, dominant["color"][0] // 40)
            vpos = min(2, dominant["box"][1] * 3 // size)
            cls = 1 + (int(dominant["vehicle"]) * 18 + color_bucket * 3 + vpos) % 36
            binary = 1
        else:
            cls = 0
            binary = 0
        return {
            "image": torch.from_numpy(img.astype(np.float32)),
            "seg": torch.from_numpy(mask.astype(np.int64)),
            "cls": torch.tensor(cls, dtype=torch.long),
            "binary": torch.tensor(binary, dtype=torch.long),
        }

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        if index not in self._cache:
            self._cache[index] = self._make(index)
        return self._cache[index]


def _subset(ds: Dataset, limit: int | None, seed: int) -> Dataset:
    if limit is None or limit >= len(ds):
        return ds
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(ds), generator=generator)[:limit].tolist()
    return Subset(ds, indices)


def _class_balance(ds: Dataset, num_classes: int) -> list[int]:
    counts = [0] * num_classes
    for index in range(len(ds)):
        label = int(ds[index]["cls"])
        if 0 <= label < num_classes:
            counts[label] += 1
    return counts


def _loader(ds: Dataset, cfg: Config, shuffle: bool) -> DataLoader:
    generator = torch.Generator().manual_seed(cfg.seed)
    return DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        num_workers=cfg.num_workers,
        pin_memory=False,
        generator=generator,
        drop_last=False,
    )


def _build_synthetic(cfg: Config) -> tuple[dict[str, DataLoader], dict[str, Any]]:
    sizes = {
        "train": cfg.max_train or 2048,
        "val": cfg.max_val or 384,
        "test": cfg.max_test or 512,
    }
    datasets = {
        split: SyntheticRoadScene(sizes[split], cfg.img_size, cfg.seed, split)
        for split in ("train", "val", "test")
    }
    loaders = {
        "train": _loader(datasets["train"], cfg, shuffle=True),
        "val": _loader(datasets["val"], cfg, shuffle=False),
        "test": _loader(datasets["test"], cfg, shuffle=False),
    }
    info = {
        "source": "synthetic-road-scene",
        "reason": "QDV_SYNTHETIC=1 or Oxford-IIIT Pet unavailable",
        "splits": sizes,
        "num_classes": cfg.num_classes,
        "seg_classes": cfg.seg_classes,
        "class_balance_train": _class_balance(datasets["train"], cfg.num_classes),
        "seed": cfg.seed,
        "notes": (
            "Procedural gradient backgrounds with rectangles (vehicle, seg=1) and "
            "ellipses (pedestrian, seg=2). Class 0 = empty scene; classes 1..36 "
            "encode dominant-object shape/colour/vertical-position."
        ),
    }
    return loaders, info


def _build_pet(cfg: Config) -> tuple[dict[str, DataLoader], dict[str, Any]]:
    trainval = PetMultiTask(cfg.data_root, "trainval", cfg.img_size, download=True)
    test = PetMultiTask(cfg.data_root, "test", cfg.img_size, download=True)
    val_len = max(1, int(round(len(trainval) * (1.0 - cfg.train_frac))))
    train_len = len(trainval) - val_len
    generator = torch.Generator().manual_seed(cfg.seed)
    train_ds, val_ds = random_split(trainval, [train_len, val_len], generator=generator)
    train_ds = _subset(train_ds, cfg.max_train, cfg.seed)
    val_ds = _subset(val_ds, cfg.max_val, cfg.seed + 1)
    test_ds = _subset(test, cfg.max_test, cfg.seed + 2)
    loaders = {
        "train": _loader(train_ds, cfg, shuffle=True),
        "val": _loader(val_ds, cfg, shuffle=False),
        "test": _loader(test_ds, cfg, shuffle=False),
    }
    info = {
        "source": "oxford-iiit-pet",
        "reason": "primary dataset downloaded successfully",
        "splits": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        "num_classes": cfg.num_classes,
        "seg_classes": cfg.seg_classes,
        "class_balance_train": _class_balance(train_ds, cfg.num_classes),
        "seed": cfg.seed,
        "notes": "Trimap remapped to 0=background, 1=pet, 2=boundary; binary=dog species.",
    }
    return loaders, info


def get_dataloaders(cfg: Config) -> dict[str, Any]:
    """Build train/val/test loaders for the three tasks.

    The Oxford-IIIT Pet download is attempted unless ``QDV_SYNTHETIC=1`` or
    ``cfg.synthetic`` is set.  Any download/decoding error is logged and the
    deterministic synthetic road-scene dataset is used instead.  The returned
    dict contains ``train``, ``val``, ``test`` and an ``info`` entry describing
    the source actually used.
    """
    set_seed(cfg.seed)
    force_synthetic = os.environ.get("QDV_SYNTHETIC", "0") == "1" or cfg.synthetic
    if force_synthetic:
        LOGGER.info("Using synthetic road-scene dataset (forced)")
        loaders, info = _build_synthetic(cfg)
    else:
        try:
            LOGGER.info("Attempting Oxford-IIIT Pet download/load at %s", cfg.data_root)
            loaders, info = _build_pet(cfg)
            LOGGER.info("Using Oxford-IIIT Pet: %s", info["splits"])
        except Exception as exc:  # pragma: no cover - depends on network
            LOGGER.warning("Oxford-IIIT Pet unavailable (%s); falling back to synthetic", exc)
            loaders, info = _build_synthetic(cfg)
            info["download_error"] = f"{type(exc).__name__}: {exc}"
    loaders["info"] = info
    LOGGER.info("Dataset source=%s splits=%s", info["source"], info["splits"])
    return loaders
