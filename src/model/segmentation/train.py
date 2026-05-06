"""
Segmentation model training entry point.

Model-specific responsibilities handled here:
  - Loading the segmentation dataset and splits
  - Defining prepare_batch (moves tensors to device + GPU resize)
  - Calling the shared train_loop from src/training/trainer.py

Everything else (run directories, checkpointing, metrics) is in trainer.py.
"""

from logging import config
from pathlib import Path
import sys
import faulthandler
import yaml
import numpy as np

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

CURRENT_DIR = Path(__file__).resolve().parent
SRC_DIR = CURRENT_DIR.parent
PROJECT_ROOT = SRC_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from training.config import get_split_ratios, load_config
from training.trainer import log, train_loop
from segmentation.model import get_model
from dataset import PeopleClothingDataset
from dataset_splitter import (
    calculate_current_split_distribution,
    calculate_split_distribution,
    check_data_leakage,
    check_split_ratio_deviation,
    compute_pixel_distribution_9_classes,
    find_png_dirs,
    generate_split,
    load_split_entries,
    print_leakage_report,
    save_split_files,
)
from augmentation.augmentations import get_train_transforms, get_val_transforms

faulthandler.enable()
torch.backends.cudnn.benchmark = True

EXPERIMENTS_DIR = CURRENT_DIR / "experiments"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints" / "segmentation_model"


def ensure_splits_exist(
    dataset_root: Path,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int = 42,
    force_regenerate: bool = False,
    split_deviation_threshold: float = 0.05,
    group_pattern: str | None = None,
) -> None:

    splits_dir = dataset_root / "splits"
    train_file = splits_dir / "train.txt"
    val_file   = splits_dir / "val.txt"
    test_file  = splits_dir / "test.txt"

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
    mask_files  = sorted(masks_dir.glob("*.png"))

    if len(image_files) == 0:
        raise RuntimeError(f"No PNG images found in {images_dir}")

    if len(image_files) != len(mask_files):
        raise RuntimeError(
            f"Image/mask mismatch: {len(image_files)} images vs {len(mask_files)} masks"
        )

    # Generate new splits and save to disk
    train_files, val_files, test_files = generate_split(
        image_files=image_files,
        seed=seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        group_pattern=group_pattern,
    )

    save_split_files(dataset_root, train_files, val_files, test_files)
    current_ratios = calculate_split_distribution(train_files, val_files, test_files)
    log(
        "Current split distribution: "
        f"train={len(train_files)} ({current_ratios['train']:.2%}), "
        f"val={len(val_files)} ({current_ratios['val']:.2%}), "
        f"test={len(test_files)} ({current_ratios['test']:.2%})"
    )

    leakage_report = check_data_leakage(train_files, val_files, test_files, group_pattern)
    print_leakage_report(leakage_report)
    if leakage_report["has_leakage"]:
        raise RuntimeError(
            "Data leakage detected: gerelateerde samples zijn verdeeld over meerdere splits. "
            "Zie het leakage rapport hierboven voor details."
        )

    log("Dataset splits generated")

def collate_batch(batch):
    """Convert dataset samples into batched torch tensors.
    Handles both numpy arrays (no transform) and tensors (with augmentations).
    """
    images, masks = zip(*batch)

    # handle both numpy arrays and tensors
    if isinstance(images[0], torch.Tensor):
        images_tensor = torch.stack(list(images)).float()
    else:
        images_tensor = torch.stack([
            torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
            for img in images
        ])

    if isinstance(masks[0], torch.Tensor):
        masks_tensor = torch.stack(list(masks)).long()
    else:
        masks_tensor = torch.stack([
            torch.from_numpy(mask).long()
            for mask in masks
        ])

    return images_tensor, masks_tensor

def gpu_resize(
    images: torch.Tensor,
    masks: torch.Tensor,
    image_size: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resize images and segmentation masks on-device if image_size is set."""

    if image_size is None:
        return images, masks

    target_size = (int(image_size), int(image_size))

    if images.shape[-2:] == target_size and masks.shape[-2:] == target_size:
        return images, masks

    images = F.interpolate(
        images,
        size=target_size,
        mode="bilinear",
        align_corners=False,
    )

    masks = F.interpolate(
        masks.unsqueeze(1).float(),
        size=target_size,
        mode="nearest",
    ).squeeze(1).long()

    return images, masks


def make_prepare_batch(image_size: int | None):
    """Return a prepare_batch_fn closure for the segmentation task."""

    def prepare_batch(batch, device):
        images, masks = batch
        images = images.to(device, non_blocking=True)
        masks  = masks.to(device, non_blocking=True)
        images, masks = gpu_resize(images, masks, image_size)
        return images, masks

    return prepare_batch


def build_class_weights(dataset_root: Path, num_classes: int) -> torch.Tensor:
    """Compute median-frequency class weights from the training split."""

    _, masks_dir = find_png_dirs(dataset_root)
    train_split = (dataset_root / "splits" / "train.txt").read_text().splitlines()
    pixel_counter = compute_pixel_distribution_9_classes(masks_dir, train_split)

    pixel_counts = np.array(
        [pixel_counter.get(class_idx, 0) for class_idx in range(num_classes)],
        dtype=np.float32,
    )

    if pixel_counts.sum() <= 0:
        raise RuntimeError("Unable to compute class weights from an empty training split")

    class_frequencies = pixel_counts / pixel_counts.sum()
    nonzero_mask = class_frequencies > 0

    if not np.any(nonzero_mask):
        raise RuntimeError("Unable to compute class weights because all class frequencies are zero")

    median_frequency = float(np.median(class_frequencies[nonzero_mask]))
    class_weights = np.ones(num_classes, dtype=np.float32)
    class_weights[nonzero_mask] = median_frequency / class_frequencies[nonzero_mask]

    return torch.tensor(class_weights, dtype=torch.float32)


def prepare_segmentation_logits(logits, targets: torch.Tensor) -> torch.Tensor:
    """Normalize segmentation model outputs to plain [N, C, H, W] logits."""

    if isinstance(logits, dict):
        logits = logits["out"]

    if logits.ndim >= 4 and logits.shape[-2:] != targets.shape[-2:]:
        logits = F.interpolate(
            logits,
            size=targets.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

    return logits


def train() -> None:

    log("Starting segmentation training")

    # Load config
    config_path = CURRENT_DIR / "params.yaml"
    config = load_config(config_path)

    # load augmentation config
    aug_config_path = SRC_DIR / "augmentation" / "config.yaml"

    with open(aug_config_path, "r") as f:
        aug_config = yaml.safe_load(f) # Load augmentation config from YAML file

    dataset_root = Path(config.get("dataset_root", "dataset/segmentation"))
    batch_size   = int(config.get("batch_size", 8))
    num_workers  = int(config.get("num_workers", 4))
    image_size   = config.get("image_size")
    split_ratios = get_split_ratios(config)

    ensure_splits_exist(
        dataset_root=dataset_root,
        train_ratio=split_ratios["train"],
        val_ratio=split_ratios["val"],
        test_ratio=split_ratios["test"],
        split_deviation_threshold=float(config.get("split_deviation_threshold", 0.05)),
        group_pattern=config.get("group_pattern", None),
    )

    train_dataset = PeopleClothingDataset(
        dataset_root, 
        split="train",
        transform=get_train_transforms(aug_config)
    )

    val_dataset = PeopleClothingDataset(
        dataset_root, 
        split="val",
        transform=get_val_transforms()
    )

    log(f"Train samples: {len(train_dataset)}")
    log(f"Val samples:   {len(val_dataset)}")

    # Memory-focused loader defaults for 16GB system RAM.
    use_pin_memory = bool(config.get("pin_memory", False)) and torch.cuda.is_available()
    use_persistent_workers = bool(config.get("persistent_workers", False)) and num_workers > 0
    prefetch_factor = int(config.get("prefetch_factor", 1)) if num_workers > 0 else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        persistent_workers=use_persistent_workers,
        prefetch_factor=prefetch_factor,
        collate_fn=collate_batch,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        persistent_workers=use_persistent_workers,
        prefetch_factor=prefetch_factor,
        collate_fn=collate_batch,
    )

    model = get_model(
        config["num_classes"],
        use_aux_classifier=bool(config.get("use_aux_classifier", False)),
    )

    loss_fn = nn.CrossEntropyLoss()

    # Optionally compute class weights to address class imbalance in the training data
    if bool(config.get("use_class_weights", False)):
        class_weights = build_class_weights(dataset_root, int(config["num_classes"]))
        loss_fn = nn.CrossEntropyLoss(weight=class_weights)
        log(f"Using class weights: {[round(float(weight), 4) for weight in class_weights]}")

    # Start the training loop (defined in src/training/trainer.py, shared across tasks)
    train_loop(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        config=config,
        checkpoints_dir=CHECKPOINTS_DIR,
        experiments_dir=EXPERIMENTS_DIR,
        prepare_batch_fn=make_prepare_batch(image_size),
        prepare_logits_fn=prepare_segmentation_logits,
    )


if __name__ == "__main__":
    train()
