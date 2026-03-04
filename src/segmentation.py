from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image


def find_png_dirs(raw_root: Path) -> tuple[Path, Path]:
    """
    Resolve Kaggle People Clothing Segmentation PNG folders.
    Expected:
        png_images/IMAGES
        png_masks/MASKS
    """
    images_dir = raw_root / "png_images" / "IMAGES"
    masks_dir = raw_root / "png_masks" / "MASKS"

    if not images_dir.exists():
        raise FileNotFoundError(f"Images dir not found: {images_dir}")
    if not masks_dir.exists():
        raise FileNotFoundError(f"Masks dir not found: {masks_dir}")

    return images_dir, masks_dir


def read_class_names(raw_root: Path) -> Dict[int, str]:
    """
    Reads the CSV file that contains class names.
    The dataset usually contains a CSV with 59 classes.
    """
    csv_files = list(raw_root.glob("*.csv"))
    if not csv_files:
        print("No CSV file with class names found.")
        return {}

    class_map: Dict[int, str] = {}

    with open(csv_files[0], newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            try:
                idx = int(row[0])
                name = row[1]
                class_map[idx] = name
            except (ValueError, IndexError):
                continue

    return class_map


def inspect_masks(masks_dir: Path, max_samples: int = 50) -> Dict[int, int]:
    """
    Reads a subset of masks and counts pixel occurrences per class.
    """
    mask_files = sorted(masks_dir.glob("*.png"))[:max_samples]

    pixel_counts: Dict[int, int] = {}

    for mask_path in mask_files:
        mask = Image.open(mask_path)
        mask_np = np.array(mask, dtype=np.int64)

        unique, counts = np.unique(mask_np, return_counts=True)

        for u, c in zip(unique, counts):
            pixel_counts[int(u)] = pixel_counts.get(int(u), 0) + int(c)

    return dict(sorted(pixel_counts.items(), key=lambda x: x[0]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect People Clothing Segmentation dataset.")
    parser.add_argument(
        "--raw_root",
        type=str,
        default="dataset/segmentation",
        help="Path to extracted Kaggle dataset root.",
    )
    args = parser.parse_args()

    raw_root = Path(args.raw_root).resolve()

    images_dir, masks_dir = find_png_dirs(raw_root)

    image_files = list(images_dir.glob("*.png"))
    mask_files = list(masks_dir.glob("*.png"))

    print("Dataset paths:")
    print(f"  Images: {images_dir}")
    print(f"  Masks : {masks_dir}")
    print()
    print("Counts:")
    print(f"  Images: {len(image_files)}")
    print(f"  Masks : {len(mask_files)}")
    print()

    if len(image_files) != len(mask_files):
        print("WARNING: Number of images and masks does not match.")

    # Inspect class names
    class_map = read_class_names(raw_root)

    if class_map:
        print(f"Found {len(class_map)} classes in CSV.")
    else:
        print("No class mapping loaded from CSV.")
    print()

    # Inspect mask pixel distribution
    pixel_counts = inspect_masks(masks_dir)

    print("Unique class indices found in first 50 masks:")
    for cls_idx, count in pixel_counts.items():
        if class_map:
            name = class_map.get(cls_idx, "UNKNOWN")
            print(f"  {cls_idx:2d} ({name}): {count} pixels")
        else:
            print(f"  {cls_idx:2d}: {count} pixels")

    print("\nInspection complete.")


if __name__ == "__main__":
    main()