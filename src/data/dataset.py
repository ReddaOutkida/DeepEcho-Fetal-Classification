"""PyTorch Dataset and deterministic transform pipeline for cached fetal ultrasound planes."""

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2

# Single source of truth for the 6-class label mapping across all scripts.
CLASSES = [
    "Fetal abdomen",
    "Fetal brain",
    "Fetal femur",
    "Fetal thorax",
    "Maternal cervix",
    "Other",
]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASSES)}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def seed_worker(worker_id: int) -> None:
    """Seed NumPy and Python RNGs per DataLoader worker from PyTorch's initial seed."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int = 42) -> torch.Generator:
    """Create a reproducible torch.Generator for DataLoader shuffling."""
    gen = torch.Generator()
    gen.manual_seed(seed)
    return gen


class FetalPlanesDataset(Dataset):
    """Dataset reading pre-resized uint8 grayscale images from a single .npy cache."""

    def __init__(
        self,
        split: str,
        split_csv: Path | str = Path("results/split/split.csv"),
        cache_path: Path | str = Path("data/processed/cache_240x336.npy"),
        train: bool = False,
        hflip: bool = False,
        crop_scale_min: float = 0.8,
        augment: bool = True,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Invalid split: {split}")
        split_df = pd.read_csv(split_csv)
        self.cache_path = Path(cache_path)
        # Read length only and drop memmap before DataLoader pickling (Windows spawn copies memmap bytes).
        cache_probe = np.load(self.cache_path, mmap_mode="r")
        cache_len = len(cache_probe)
        del cache_probe
        if cache_len != len(split_df):
            raise ValueError(f"Cache length {cache_len} != split CSV length {len(split_df)}")
        self._cache = None

        mask = (split_df["split"] == split).to_numpy()
        self.indices = np.flatnonzero(mask)
        self.labels = [CLASS_TO_IDX[p] for p in split_df.loc[mask, "Plane"]]

        if train and augment:
            ops = [
                v2.RandomResizedCrop(
                    size=(224, 320), scale=(crop_scale_min, 1.0), ratio=(1.3, 1.55), antialias=True
                ),
                v2.RandomAffine(degrees=10),
                v2.ColorJitter(brightness=0.2, contrast=0.2),
            ]
            if hflip:
                ops.append(v2.RandomHorizontalFlip(p=0.5))
            # Vertical flip is deliberately excluded because anatomical orientation is meaningful.
            self.spatial_aug = v2.Compose(ops)
        else:
            self.spatial_aug = v2.Resize(size=(224, 320), antialias=True)

        self.to_float = v2.ToDtype(torch.float32, scale=True)
        self.normalize = v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        if self._cache is None:
            self._cache = np.load(self.cache_path, mmap_mode="r")
        # Copy the memmapped slice so torch.from_numpy receives a writable array.
        img_u8 = np.array(self._cache[self.indices[idx]], copy=True)
        x = torch.from_numpy(img_u8).unsqueeze(0)  # uint8 [1, 240, 336]
        x = self.spatial_aug(x)
        x = self.to_float(x).repeat(3, 1, 1)  # float32 [3, 224, 320] in [0, 1]
        x = self.normalize(x)
        return x, self.labels[idx]
