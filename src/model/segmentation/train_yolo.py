"""
YOLO segmentation training entry point.

This script is based on the existing segmentation train flow, but trains
Ultralytics YOLO segmentation models (for example yolo11n-seg or yolo26n-seg).

Pipeline:
1. Load params from params_yolo.yaml
2. Ensure train/val/test split files exist
3. Convert PNG masks to YOLO segmentation labels
4. Build a YOLO dataset folder and dataset.yaml
5. Train with ultralytics.YOLO(...).train(...)
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
import re
import shutil
import sys

import cv2
import numpy as np
from PIL import Image
import yaml

CURRENT_DIR = Path(__file__).resolve().parent
SRC_DIR = CURRENT_DIR.parent
PROJECT_ROOT = SRC_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from training.config import get_split_ratios, load_config
from training.trainer import log
from dataset import NEW_CLASSES, remap_mask
from dataset_splitter import (
    calculate_current_split_distribution,
    calculate_split_distribution,
    check_split_ratio_deviation,
    find_png_dirs,
    generate_split,
    load_split_entries,
    mask_path_from_image,
    save_split_files,
)


EXPERIMENTS_DIR = PROJECT_ROOT / "experiments" / "yolo_segmentation"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints" / "segmentation_model"

DUTCH_MONTH_NAMES = {
    1: "januari",
    2: "februari",
    3: "maart",
    4: "april",
    5: "mei",
    6: "juni",
    7: "juli",
    8: "augustus",
    9: "september",
    10: "oktober",
    11: "november",
    12: "december",
}


def ensure_splits_exist(
    dataset_root: Path,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int = 42,
    force_regenerate: bool = False,
    split_deviation_threshold: float = 0.05,
) -> None:
    """Create split files when needed, same behavior as the current train flow."""

    splits_dir = dataset_root / "splits"
    train_file = splits_dir / "train.txt"
    val_file = splits_dir / "val.txt"
    test_file = splits_dir / "test.txt"

    if not force_regenerate and train_file.exists() and val_file.exists() and test_file.exists():
        log("Dataset splits already exist")

        current_ratios = calculate_current_split_distribution(dataset_root)
        train_entries = load_split_entries(dataset_root, "train")
        val_entries = load_split_entries(dataset_root, "val")
        test_entries = load_split_entries(dataset_root, "test")

        log(
            "Current split distribution: "
            f"train={len(train_entries)} ({current_ratios['train']:.2%}), "
            f"val={len(val_entries)} ({current_ratios['val']:.2%}), "
            f"test={len(test_entries)} ({current_ratios['test']:.2%})"
        )

        expected_ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
        check_split_ratio_deviation(current_ratios, expected_ratios, split_deviation_threshold)
        return

    log("Generating dataset splits")

    images_dir, masks_dir = find_png_dirs(dataset_root)
    image_files = sorted(images_dir.glob("*.png"))
    mask_files = sorted(masks_dir.glob("*.png"))

    if len(image_files) == 0:
        raise RuntimeError(f"No PNG images found in {images_dir}")

    if len(image_files) != len(mask_files):
        raise RuntimeError(
            f"Image/mask mismatch: {len(image_files)} images vs {len(mask_files)} masks"
        )

    train_files, val_files, test_files = generate_split(
        image_files=image_files,
        seed=seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )

    save_split_files(dataset_root, train_files, val_files, test_files)
    current_ratios = calculate_split_distribution(train_files, val_files, test_files)
    log(
        "Current split distribution: "
        f"train={len(train_files)} ({current_ratios['train']:.2%}), "
        f"val={len(val_files)} ({current_ratios['val']:.2%}), "
        f"test={len(test_files)} ({current_ratios['test']:.2%})"
    )
    log("Dataset splits generated")


def normalize_model_name(model_name: str) -> str:
    """Normalize user input to a valid Ultralytics segmentation checkpoint name."""

    normalized = model_name.strip()

    if normalized == "":
        return "yolo11n-seg.pt"

    lowered = normalized.lower()

    shorthand_map = {
        "yolo11n": "yolo11n-seg.pt",
        "yolo11s": "yolo11s-seg.pt",
        "yolo26n": "yolo26n-seg.pt",
        "yolo26s": "yolo26s-seg.pt",
    }
    if lowered in shorthand_map:
        return shorthand_map[lowered]

    if lowered.endswith("-seg"):
        return f"{lowered}.pt"

    if lowered.endswith("-seg.pt") or lowered.endswith("-seg.yaml"):
        return lowered

    # Convert non-seg family checkpoints like yolo11n.pt -> yolo11n-seg.pt.
    if re.fullmatch(r"yolo(11|26)[nslmx]\.pt", lowered):
        return lowered.replace(".pt", "-seg.pt")

    return normalized


def model_output_folder_name(model_name: str) -> str:
    """Return a stable folder name for model-specific checkpoint grouping."""

    return Path(model_name).stem


def format_dutch_date_label(day_value: date | None = None) -> str:
    """Format date label as '<day> <month>' (no time), for example '14 april'."""

    current_day = day_value or date.today()
    month_name = DUTCH_MONTH_NAMES[current_day.month]
    return f"{current_day.day} {month_name}"


def get_next_run_name(project_dir: Path, date_label: str) -> str:
    """Generate sequential run names like 'run 1 14 april' for the current date."""

    project_dir.mkdir(parents=True, exist_ok=True)
    pattern = re.compile(rf"^run (\d+) {re.escape(date_label)}$")
    max_run = 0

    for path in project_dir.iterdir():
        if not path.is_dir():
            continue
        match = pattern.match(path.name)
        if match:
            max_run = max(max_run, int(match.group(1)))

    return f"run {max_run + 1} {date_label}"


def class_to_yolo_class(mask_class: int) -> int | None:
    """Map 9-class semantic labels to YOLO classes (background omitted)."""

    if mask_class == 0:
        return None
    return mask_class - 1


def mask_to_segments(
    remapped_mask: np.ndarray,
    min_area_px: float,
    contour_epsilon_ratio: float,
) -> list[str]:
    """Convert semantic mask to YOLO segmentation lines."""

    height, width = remapped_mask.shape
    label_lines: list[str] = []

    for class_idx in range(1, 9):
        yolo_class = class_to_yolo_class(class_idx)
        if yolo_class is None:
            continue

        binary = (remapped_mask == class_idx).astype(np.uint8)
        if binary.max() == 0:
            continue

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < min_area_px:
                continue

            epsilon = contour_epsilon_ratio * cv2.arcLength(contour, closed=True)
            polygon = cv2.approxPolyDP(contour, epsilon, closed=True)
            points = polygon.reshape(-1, 2)

            if points.shape[0] < 3:
                continue

            parts = [str(yolo_class)]
            for x, y in points:
                x_norm = min(max(float(x) / float(width), 0.0), 1.0)
                y_norm = min(max(float(y) / float(height), 0.0), 1.0)
                parts.append(f"{x_norm:.6f}")
                parts.append(f"{y_norm:.6f}")

            label_lines.append(" ".join(parts))

    return label_lines


def prepare_yolo_dataset(
    dataset_root: Path,
    yolo_root: Path,
    regenerate_labels: bool,
    min_area_px: float,
    contour_epsilon_ratio: float,
) -> Path:
    """Build Ultralytics-compatible YOLO segmentation dataset from PNG masks."""

    images_dir, masks_dir = find_png_dirs(dataset_root)

    if regenerate_labels and yolo_root.exists():
        shutil.rmtree(yolo_root)

    for split in ("train", "val", "test"):
        (yolo_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (yolo_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    for split in ("train", "val", "test"):
        split_entries = load_split_entries(dataset_root, split)

        for image_name in split_entries:
            src_image = images_dir / image_name
            dst_image = yolo_root / "images" / split / image_name
            shutil.copy2(src_image, dst_image)

            src_mask = mask_path_from_image(masks_dir, image_name)
            mask = np.array(Image.open(src_mask), dtype=np.int64)
            remapped = remap_mask(mask)

            label_lines = mask_to_segments(
                remapped_mask=remapped,
                min_area_px=min_area_px,
                contour_epsilon_ratio=contour_epsilon_ratio,
            )

            label_path = yolo_root / "labels" / split / f"{Path(image_name).stem}.txt"
            if label_lines:
                label_path.write_text("\n".join(label_lines) + "\n", encoding="utf-8")
            else:
                label_path.write_text("", encoding="utf-8")

    class_names = [NEW_CLASSES[i] for i in range(1, 9)]
    data_yaml_path = yolo_root / "dataset.yaml"
    dataset_yaml = {
        "path": str(yolo_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {idx: name for idx, name in enumerate(class_names)},
    }

    with data_yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(dataset_yaml, f, sort_keys=False)

    return data_yaml_path


def train() -> None:
    """Train a YOLO segmentation model using converted dataset labels."""

    config_path = CURRENT_DIR / "params_yolo.yaml"
    config = load_config(config_path)

    dataset_root = Path(config.get("dataset_root", "dataset/segmentation"))
    split_ratios = get_split_ratios(config)

    ensure_splits_exist(
        dataset_root=dataset_root,
        train_ratio=split_ratios["train"],
        val_ratio=split_ratios["val"],
        test_ratio=split_ratios["test"],
        seed=int(config.get("seed", 42)),
        force_regenerate=bool(config.get("force_regenerate_splits", False)),
        split_deviation_threshold=float(config.get("split_deviation_threshold", 0.05)),
    )

    yolo_dataset_root = Path(config.get("yolo_dataset_root", str(dataset_root / "yolo")))

    data_yaml_path = prepare_yolo_dataset(
        dataset_root=dataset_root,
        yolo_root=yolo_dataset_root,
        regenerate_labels=bool(config.get("regenerate_yolo_dataset", False)),
        min_area_px=float(config.get("min_contour_area_px", 24.0)),
        contour_epsilon_ratio=float(config.get("contour_epsilon_ratio", 0.001)),
    )

    model_name = normalize_model_name(str(config.get("model_name", "yolo11n")))
    epochs = int(config.get("epochs", 50))
    batch = int(config.get("batch_size", 16))
    imgsz = int(config.get("image_size", 640))
    workers = int(config.get("num_workers", 4))
    amp = bool(config.get("amp", True))
    cache = bool(config.get("cache", False))
    mosaic = float(config.get("mosaic", 1.0))
    close_mosaic = int(config.get("close_mosaic", 10))
    low_memory_mode = bool(config.get("low_memory_mode", False))

    if low_memory_mode:
        # Guard rails for RAM-constrained systems and heavy models (for example yolo26x-seg).
        batch = min(batch, 8)
        workers = min(workers, 1)
        cache = False
        mosaic = 0.0
        close_mosaic = 0

    # Keep YOLO runs grouped by model name under checkpoints/segmentation_model.
    checkpoints_root = Path(config.get("checkpoints_root", str(CHECKPOINTS_DIR))).resolve()
    model_dir_name = model_output_folder_name(model_name)
    project_dir = (checkpoints_root / model_dir_name).resolve()

    auto_run_naming = bool(config.get("auto_run_naming", True))
    manual_run_name = str(config.get("run_name", "")).strip()

    if auto_run_naming or manual_run_name == "":
        run_name = get_next_run_name(project_dir, format_dutch_date_label())
    else:
        run_name = manual_run_name

    log(f"Starting YOLO segmentation training with model: {model_name}")
    log(f"Using dataset yaml: {data_yaml_path}")
    log(f"Saving run to: {project_dir / run_name}")
    if low_memory_mode:
        log("Low-memory mode enabled: reduced batch/workers and disabled mosaic")

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "YOLO training requires ultralytics. Install with: uv add ultralytics"
        ) from exc

    model = YOLO(model_name)

    train_kwargs = {
        "data": str(data_yaml_path),
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "workers": workers,
        "amp": amp,
        "cache": cache,
        "mosaic": mosaic,
        "close_mosaic": close_mosaic,
        "project": str(project_dir),
        "name": run_name,
        "verbose": True,
    }

    device = config.get("device")
    if device is not None and str(device).strip() != "":
        train_kwargs["device"] = str(device)

    if bool(config.get("resume", False)):
        train_kwargs["resume"] = True

    model.train(**train_kwargs)
    log("YOLO segmentation training finished")


if __name__ == "__main__":
    train()
