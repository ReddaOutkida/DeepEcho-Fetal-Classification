"""Build a uint8 240x336 grayscale numpy cache from PNG images in split.csv order."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

CACHE_H, CACHE_W = 240, 336


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments with relative defaults."""
    p = argparse.ArgumentParser(description="Build 240x336 grayscale preprocessing cache.")
    p.add_argument("--split-csv", type=Path, default=Path("results/split/split.csv"))
    p.add_argument("--images-dir", type=Path, default=Path("data/raw/images"))
    p.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    return p.parse_args()


def resize_image_for_cache(path: Path) -> tuple[np.ndarray, int | None]:
    """Convert PNG to grayscale ('L') and resize directly to 240x336 with PIL BICUBIC."""
    with Image.open(path) as img:
        alpha_min = int(np.asarray(img)[..., 3].min()) if img.mode == "RGBA" else None
        # Direct resize without padding prevents encoding native machine resolution in borders.
        gray = img.convert("L").resize((CACHE_W, CACHE_H), resample=Image.Resampling.BICUBIC)
        arr = np.asarray(gray, dtype=np.uint8)
    return arr, alpha_min


def main() -> None:
    args = parse_args()
    split_df = pd.read_csv(args.split_csv)
    n = len(split_df)
    cache = np.empty((n, CACHE_H, CACHE_W), dtype=np.uint8)
    rgba_alpha_mins = []

    for i, img_name in enumerate(tqdm(split_df["Image_name"], desc="Building 240x336 cache")):
        arr, alpha_min = resize_image_for_cache(args.images_dir / f"{img_name}.png")
        cache[i] = arr
        if alpha_min is not None:
            rgba_alpha_mins.append(alpha_min)

    assert len(cache) == n, f"Cache count mismatch: {len(cache)} != {n}"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    npy_path = args.out_dir / "cache_240x336.npy"
    np.save(npy_path, cache)

    index_df = split_df[["Image_name", "Patient_num", "Plane", "split"]].copy()
    index_df.insert(0, "cache_idx", np.arange(n))
    index_df.to_csv(args.out_dir / "cache_index.csv", index=False, lineterminator="\n")

    size_mb = npy_path.stat().st_size / (1024.0 * 1024.0)
    sha256 = hashlib.sha256(npy_path.read_bytes()).hexdigest()
    print(f"RGBA images checked: {len(rgba_alpha_mins)}, global alpha min: {min(rgba_alpha_mins)}")
    print(f"Cache shape: {cache.shape}, dtype: {cache.dtype}, size: {size_mb:.2f} MB")
    print(f"Cache SHA-256: {sha256}")


if __name__ == "__main__":
    main()
