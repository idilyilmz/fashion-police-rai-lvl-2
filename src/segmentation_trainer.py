from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image


# =========================
# DATASET RESOLVE
# =========================

def find_png_dirs(raw_root: Path) -> tuple[Path, Path]:

    images_dir = raw_root / "png_images" / "IMAGES"
    masks_dir = raw_root / "png_masks" / "MASKS"

    if not images_dir.exists():
        raise FileNotFoundError(f"Images dir not found: {images_dir}")
    if not masks_dir.exists():
        raise FileNotFoundError(f"Masks dir not found: {masks_dir}")

    return images_dir, masks_dir


# =========================
# SPLIT LOGIC
# =========================

def generate_split(
    image_files: List[Path],
    seed: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> Tuple[List[str], List[str], List[str]]:

    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Ratios must sum to 1.0")

    random.seed(seed)

    filenames = [p.name for p in image_files]
    random.shuffle(filenames)

    total = len(filenames)

    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    train_files = filenames[:train_end]
    val_files = filenames[train_end:val_end]
    test_files = filenames[val_end:]

    return train_files, val_files, test_files


def save_split_files(
    raw_root: Path,
    train_files: List[str],
    val_files: List[str],
    test_files: List[str],
) -> None:

    splits_dir = raw_root / "splits"
    splits_dir.mkdir(exist_ok=True)

    (splits_dir / "train.txt").write_text("\n".join(train_files))
    (splits_dir / "val.txt").write_text("\n".join(val_files))
    (splits_dir / "test.txt").write_text("\n".join(test_files))


# =========================
# MAIN
# =========================

def main() -> None:

    parser = argparse.ArgumentParser(
        description="Generate reproducible train/val/test split for People Clothing Segmentation."
    )

    parser.add_argument(
        "--raw_root",
        type=str,
        default="dataset/segmentation",
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_ratio", type=float, default=0.7)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.15)

    args = parser.parse_args()

    raw_root = Path(args.raw_root).resolve()

    images_dir, masks_dir = find_png_dirs(raw_root)

    image_files = sorted(images_dir.glob("*.png"))
    mask_files = sorted(masks_dir.glob("*.png"))

    if len(image_files) != len(mask_files):
        raise RuntimeError("Image and mask count mismatch.")

    print(f"Total samples: {len(image_files)}")

    train_files, val_files, test_files = generate_split(
        image_files=image_files,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
    )

    print(f"Train: {len(train_files)}")
    print(f"Val:   {len(val_files)}")
    print(f"Test:  {len(test_files)}")

    save_split_files(raw_root, train_files, val_files, test_files)

    print("Split files saved to:", raw_root / "splits")


if __name__ == "__main__":
    main()