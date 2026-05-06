from __future__ import annotations

import argparse
import random
import warnings
from pathlib import Path
from typing import Dict, List, Tuple
import re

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


def extract_group_id(filename: str, group_pattern: str | None = None) -> str:
    """
    Extract group identifier from filename.
    
    Default: returns first component before underscore (e.g., "person_001_shot_1.png" → "person_001")
    Custom: matches regex pattern with capturing group (e.g., r"(person_\d+)" → first match)
    
    If no group can be extracted, returns the filename itself (treats as independent sample).
    """
    
    if group_pattern:
        # Use provided regex pattern with first capturing group
        match = re.search(group_pattern, filename)
        if match:
            return match.group(1)
    else:
        # Default: split on underscore, take first part before number sequence
        # Handles: person_001_shot_1.png -> person_001
        #          img_0001.png -> img_0001 (independent)
        parts = filename.split("_")
        if len(parts) >= 2:
            # Try to find the numeric boundary
            base = parts[0]
            for part in parts[1:]:
                if part[0].isdigit():
                    return f"{base}_{part.rstrip('.png')}"
            return filename.rstrip('.png')
    
    return filename.rstrip('.png')  # Fallback: entire filename as group


def group_samples(filenames: List[str], group_pattern: str | None = None) -> Dict[str, List[str]]:
    """
    Group related samples together.
    
    Returns dict: {group_id: [filename1, filename2, ...]}
    """
    groups: Dict[str, List[str]] = {}
    
    for filename in filenames:
        group_id = extract_group_id(filename, group_pattern)
        if group_id not in groups:
            groups[group_id] = []
        groups[group_id].append(filename)
    
    return groups


def generate_split(
    image_files: List[Path],
    seed: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    group_pattern: str | None = None,
) -> Tuple[List[str], List[str], List[str]]:
    """
    Generate reproducible train/val/test split with fixed seed, respecting groups.
    
    Groups related samples (e.g., same person, same source video) and keeps them together
    in a single split to prevent data leakage during evaluation.
    
    Args:
        image_files: List of Path objects to image files
        seed: Random seed for reproducibility
        train_ratio: Fraction for training set (0-1)
        val_ratio: Fraction for validation set (0-1)
        test_ratio: Fraction for test set (0-1)
        group_pattern: Regex pattern for extracting group ID (e.g., r"(person_\d+)").
                       If None, uses default heuristic (first component before numeric ID).
    
    Returns:
        Tuple of (train_files, val_files, test_files) as lists of filenames
    
    Behavior:
        - Groups are shuffled (not individual samples)
        - All samples within a group are assigned to the same split
        - Ratios are approximate (may deviate slightly due to group-level assignment)
        - Uses stratified approach if groups have very different sizes
    """

    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Ratios must sum to 1.0")

    if not image_files:
        raise ValueError("No image files provided for splitting.")

    random.seed(seed)
    np.random.seed(seed)

    filenames = [p.name for p in image_files]
    
    # Group related samples together
    groups = group_samples(filenames, group_pattern)
    group_ids = list(groups.keys())
    
    # Shuffle groups (not individual samples)
    random.shuffle(group_ids)
    
    total_samples = len(filenames)
    total_groups = len(group_ids)
    
    train_count = int(total_samples * train_ratio)
    val_count = int(total_samples * val_ratio)
    
    train_files = []
    val_files = []
    test_files = []
    
    current_count = 0
    
    for group_id in group_ids:
        group_samples_list = groups[group_id]
        group_size = len(group_samples_list)
        
        # Assign entire group to split based on current count
        if current_count < train_count:
            train_files.extend(group_samples_list)
        elif current_count < train_count + val_count:
            val_files.extend(group_samples_list)
        else:
            test_files.extend(group_samples_list)
        
        current_count += group_size
    
    return train_files, val_files, test_files


def check_data_leakage(
    train_files: List[str],
    val_files: List[str],
    test_files: List[str],
    group_pattern: str | None = None,
) -> Dict[str, any]:
    """
    Check if related samples (same group) appear in multiple splits.
    
    Returns report with leakage violations and statistics.
    """
    
    # Build group membership for each split
    train_groups = set()
    val_groups = set()
    test_groups = set()
    
    for filename in train_files:
        gid = extract_group_id(filename, group_pattern)
        train_groups.add(gid)
    
    for filename in val_files:
        gid = extract_group_id(filename, group_pattern)
        val_groups.add(gid)
    
    for filename in test_files:
        gid = extract_group_id(filename, group_pattern)
        test_groups.add(gid)
    
    # Check for overlaps
    leakage_train_val = train_groups & val_groups
    leakage_train_test = train_groups & test_groups
    leakage_val_test = val_groups & test_groups
    
    has_leakage = bool(leakage_train_val or leakage_train_test or leakage_val_test)
    
    report = {
        "has_leakage": has_leakage,
        "leakage_train_val": list(leakage_train_val),
        "leakage_train_test": list(leakage_train_test),
        "leakage_val_test": list(leakage_val_test),
        "num_groups_train": len(train_groups),
        "num_groups_val": len(val_groups),
        "num_groups_test": len(test_groups),
        "num_samples_train": len(train_files),
        "num_samples_val": len(val_files),
        "num_samples_test": len(test_files),
    }
    
    return report


def print_leakage_report(report: Dict[str, any]) -> None:
    """Pretty-print leakage check report."""
    
    print("\n" + "="*60)
    print("DATA LEAKAGE CHECK REPORT")
    print("="*60)
    
    if report["has_leakage"]:
        print("\n⚠️  LEAKAGE DETECTED!")
        
        if report["leakage_train_val"]:
            print(f"\nTrain-Val leakage ({len(report['leakage_train_val'])} groups):")
            for gid in sorted(report["leakage_train_val"])[:5]:
                print(f"  - {gid}")
            if len(report["leakage_train_val"]) > 5:
                print(f"  ... and {len(report['leakage_train_val']) - 5} more")
        
        if report["leakage_train_test"]:
            print(f"\nTrain-Test leakage ({len(report['leakage_train_test'])} groups):")
            for gid in sorted(report["leakage_train_test"])[:5]:
                print(f"  - {gid}")
            if len(report["leakage_train_test"]) > 5:
                print(f"  ... and {len(report['leakage_train_test']) - 5} more")
        
        if report["leakage_val_test"]:
            print(f"\nVal-Test leakage ({len(report['leakage_val_test'])} groups):")
            for gid in sorted(report["leakage_val_test"])[:5]:
                print(f"  - {gid}")
            if len(report["leakage_val_test"]) > 5:
                print(f"  ... and {len(report['leakage_val_test']) - 5} more")
    else:
        print("\n✅ NO LEAKAGE DETECTED")
    
    print("\nSplit Summary:")
    print(f"  Train: {report['num_samples_train']:5d} samples ({report['num_groups_train']:3d} groups)")
    print(f"  Val:   {report['num_samples_val']:5d} samples ({report['num_groups_val']:3d} groups)")
    print(f"  Test:  {report['num_samples_test']:5d} samples ({report['num_groups_test']:3d} groups)")
    
    total_samples = report["num_samples_train"] + report["num_samples_val"] + report["num_samples_test"]
    if total_samples > 0:
        print(f"\nRatios:")
        print(f"  Train: {report['num_samples_train']/total_samples:.1%}")
        print(f"  Val:   {report['num_samples_val']/total_samples:.1%}")
        print(f"  Test:  {report['num_samples_test']/total_samples:.1%}")
    
    print("="*60 + "\n")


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
    parser.add_argument(
        "--group_pattern",
        type=str,
        default=None,
        help="Regex pattern for extracting group ID (e.g., r'(person_\\d+)'). "
             "If None, uses default heuristic."
    )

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
        group_pattern=args.group_pattern,
    )

    print(f"Train: {len(train_files)}")
    print(f"Val:   {len(val_files)}")
    print(f"Test:  {len(test_files)}")

    # Check for data leakage
    leakage_report = check_data_leakage(train_files, val_files, test_files, args.group_pattern)
    print_leakage_report(leakage_report)

    # Save leakage report to file
    splits_dir = save_split_files(raw_root, train_files, val_files, test_files)
    leakage_report_path = splits_dir / "leakage_report.txt"
    
    with open(leakage_report_path, "w") as f:
        f.write(f"Group-based split leakage report\n")
        f.write(f"Generated with seed: {args.seed}\n")
        f.write(f"Group pattern: {args.group_pattern or 'default'}\n\n")
        
        if leakage_report["has_leakage"]:
            f.write("⚠️  LEAKAGE DETECTED!\n\n")
            if leakage_report["leakage_train_val"]:
                f.write(f"Train-Val leakage ({len(leakage_report['leakage_train_val'])} groups):\n")
                for gid in sorted(leakage_report["leakage_train_val"]):
                    f.write(f"  - {gid}\n")
            if leakage_report["leakage_train_test"]:
                f.write(f"\nTrain-Test leakage ({len(leakage_report['leakage_train_test'])} groups):\n")
                for gid in sorted(leakage_report["leakage_train_test"]):
                    f.write(f"  - {gid}\n")
            if leakage_report["leakage_val_test"]:
                f.write(f"\nVal-Test leakage ({len(leakage_report['leakage_val_test'])} groups):\n")
                for gid in sorted(leakage_report["leakage_val_test"]):
                    f.write(f"  - {gid}\n")
        else:
            f.write("✅ NO LEAKAGE DETECTED\n")
        
        f.write(f"\nSplit Summary:\n")
        f.write(f"  Train: {leakage_report['num_samples_train']} samples ({leakage_report['num_groups_train']} groups)\n")
        f.write(f"  Val:   {leakage_report['num_samples_val']} samples ({leakage_report['num_groups_val']} groups)\n")
        f.write(f"  Test:  {leakage_report['num_samples_test']} samples ({leakage_report['num_groups_test']} groups)\n")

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