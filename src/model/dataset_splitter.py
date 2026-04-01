from __future__ import annotations

import argparse
import random
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

from dataset import remap_mask, NEW_CLASSES
from pix_plot_segmentation import plot_pixel_distribution

def find_png_dirs(raw_root: Path) -> tuple[Path, Path]:

    # Support both layouts:
    #  - raw_root/png_images/*.png
    #  - raw_root/png_images/IMAGES/*.png
    image_candidates = [
        raw_root / "png_images" / "IMAGES",
        raw_root / "png_images",
    ]
    mask_candidates = [
        raw_root / "png_masks" / "MASKS",
        raw_root / "png_masks",
    ]
    
    images_dir = next((p for p in image_candidates if p.exists()), None)
    masks_dir = next((p for p in mask_candidates if p.exists()), None)

    if images_dir is None:
        raise FileNotFoundError(f"Images dir not found under: {raw_root / 'png_images'}")
    if masks_dir is None:
        raise FileNotFoundError(f"Masks dir not found under: {raw_root / 'png_masks'}")

    return images_dir, masks_dir

def generate_split(
    image_files: List[Path],
    seed: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> Tuple[List[str], List[str], List[str]]:
    """
    Generate reproducible train/val/test split with fixed seed.

    Items are shuffled once with a fixed seed, then sliced by ratio.
    Any remainder from rounding goes to test, keeps train/val/counts predictable.

    Source leakage: Current dataset has 1000 independent photos with no repeated subjects, so random split is appropriate. 
    When self-collected data is introduced, switch to a group-based split using filenames like {person_id}_{shot}.png so all images of the same person stay in the same split.
    """

    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Ratios must sum to 1.0")

    # Guard: catch empty or missing dataset early
    if not image_files:
        raise ValueError("No image files provided for splitting.")

    random.seed(seed)  # Ensure reproducible shuffle across runs

    filenames = [p.name for p in image_files]
    random.shuffle(filenames)  # Randomize order before splitting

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
) -> Path:

    """
    Save split filenames to train/val/test .txt files.
    Returns the splits directory path so callers can use it (e.g. for plots).
    """

    splits_dir = raw_root / "splits"
    splits_dir.mkdir(exist_ok=True)

    # Trailing newline follows unix convention and avoids issues with
    # some dataset loaders that read line-by-line
    (splits_dir / "train.txt").write_text("\n".join(train_files) + "\n")
    (splits_dir / "val.txt").write_text("\n".join(val_files) + "\n")
    (splits_dir / "test.txt").write_text("\n".join(test_files) + "\n")

    return splits_dir


def load_split_entries(raw_root: Path, split_name: str) -> List[str]:
    """Load non-empty entries from a split file."""

    split_path = raw_root / "splits" / f"{split_name}.txt"

    if not split_path.exists():
        raise FileNotFoundError(f"Split file not found: {split_path}")

    return [line.strip() for line in split_path.read_text().splitlines() if line.strip()]


def calculate_split_distribution(
    train_files: List[str],
    val_files: List[str],
    test_files: List[str],
) -> Dict[str, float]:
    """Calculate current split distribution as ratios over total samples."""

    total = len(train_files) + len(val_files) + len(test_files)

    if total == 0:
        raise ValueError("Cannot calculate split distribution for an empty split")

    return {
        "train": len(train_files) / total,
        "val": len(val_files) / total,
        "test": len(test_files) / total,
    }


def calculate_current_split_distribution(raw_root: Path) -> Dict[str, float]:
    """Read split files from disk and return current train/val/test ratios."""

    train_files = load_split_entries(raw_root, "train")
    val_files = load_split_entries(raw_root, "val")
    test_files = load_split_entries(raw_root, "test")

    return calculate_split_distribution(train_files, val_files, test_files)

def mask_path_from_image(masks_dir: Path, image_filename: str) -> Path:
    """
    Convert image filename to corresponding mask filename.
    Extracts numeric ID and prefixes with 'seg_'.
    Example: img_0001.png -> seg_0001.png
    """

    numeric_id = Path(image_filename).stem.split("_")[-1]
    return masks_dir / f"seg_{numeric_id}.png"

def compute_pixel_distribution_9_classes(
    masks_dir: Path,
    split_files: List[str],
) -> Dict[int, int]:
    """Count pixels per class (after remapping to 9-class format) for a split."""

    pixel_counter: Dict[int, int] = {i: 0 for i in range(9)}

    for image_filename in split_files:

        mask_path = mask_path_from_image(masks_dir, image_filename)

        if not mask_path.exists():
            raise FileNotFoundError(f"Mask not found for {image_filename}")

        mask = np.array(Image.open(mask_path), dtype=np.int64)
        mask = remap_mask(mask)  # Convert from 59-class to 9-class format

        unique, counts = np.unique(mask, return_counts=True)

        for cls, count in zip(unique, counts):
            pixel_counter[int(cls)] += int(count)

    return pixel_counter


def print_pixel_distribution(
    pixel_counter: Dict[int, int],
    split_name: str,
) -> None:

    total_pixels = sum(pixel_counter.values())

    print(f"\nPixel distribution for {split_name}:")

    for cls in range(9):

        count = pixel_counter[cls]

        if total_pixels > 0:
            percentage = (count / total_pixels) * 100
        else:
            percentage = 0

        class_name = NEW_CLASSES.get(cls, "unknown")

        print(
            f"  Class {cls} ({class_name}): "
            f"{count} pixels ({percentage:.2f}%)"
        )

def check_split_ratio_deviation(
    current: Dict[str, float],
    expected: Dict[str, float],
    threshold: float = 0.05,
) -> None:
    """
    Check if current split ratios deviate from expected by more than threshold.
    Raises ValueError if any split deviates too much.
    """

    deviations = {
        split: abs(current[split] - expected[split])
        for split in ("train", "val", "test")
    }

    if any(dev > threshold for dev in deviations.values()):
        warnings.warn(
            f"\n[WAARSCHUWING] Split-verdeling wijkt meer dan {threshold:.0%} af!\n"
            f"  Gewenst:   train={expected['train']:.2%}  "
            f"val={expected['val']:.2%}  test={expected['test']:.2%}\n"
            f"  Werkelijk: train={current['train']:.2%}  "
            f"val={current['val']:.2%}  test={current['test']:.2%}\n"
            f"  Afwijking: train={deviations['train']:.2%}  "
            f"val={deviations['val']:.2%}  test={deviations['test']:.2%}",
            UserWarning,
            stacklevel=2,
        )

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

    splits_dir = save_split_files(raw_root, train_files, val_files, test_files)

    print("Split files saved to:", splits_dir)

    train_pixels = compute_pixel_distribution_9_classes(masks_dir, train_files)
    val_pixels = compute_pixel_distribution_9_classes(masks_dir, val_files)
    test_pixels = compute_pixel_distribution_9_classes(masks_dir, test_files)

    print_pixel_distribution(train_pixels, "Train")
    print_pixel_distribution(val_pixels, "Validation")
    print_pixel_distribution(test_pixels, "Test")

    # save plots alongside split files for consistency and easy access
    plot_pixel_distribution(
        train_pixels,
        "Train Pixel Distribution",
        str(splits_dir / "train_pixel_distribution.png"),
    )

    plot_pixel_distribution(
        val_pixels,
        "Validation Pixel Distribution",
        str(splits_dir / "val_pixel_distribution.png"),
    )

    plot_pixel_distribution(
        test_pixels,
        "Test Pixel Distribution",
        str(splits_dir / "test_pixel_distribution.png"),
    )


if __name__ == "__main__":
    main()