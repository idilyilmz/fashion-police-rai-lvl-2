"""
Gender model training entry point.

Model-specific responsibilities handled here:
  - Validating the dataset
  - Building ImageFolder-based DataLoaders (one subfolder per class)
  - Calling the shared train_loop from src/training/trainer.py

Everything else (run directories, checkpointing, metrics) is in trainer.py.
Expected dataset layout:
  data/gender_dataset/
    male/    *.jpg / *.png
    female/  *.jpg / *.png
"""

from pathlib import Path
import sys

import torch
from torch import nn
from torch.utils.data import DataLoader
import torchvision.transforms.v2 as T
from torchvision.datasets import ImageFolder

CURRENT_DIR = Path(__file__).resolve().parent
SRC_DIR = CURRENT_DIR.parent
PROJECT_ROOT = SRC_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from training.config import load_config
from training.trainer import log, train_loop
from gender_model.model import get_model
from dataset_validator import validate_dataset
from dataset_splitter import generate_split, save_split_files


EXPERIMENTS_DIR = CURRENT_DIR / "experiments"

# ImageNet statistics used because we start from a pretrained ResNet-50.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


def build_transforms(image_size: int, augment: bool) -> T.Compose:
    if augment:
        return T.Compose([
            T.Resize((image_size, image_size)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(brightness=0.2, contrast=0.2),
            T.ToImage(),
            T.ToDtype(torch.float32, scale=True),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def ensure_splits_exist(dataset_root: Path, classes: list[str], seed: int = 42) -> None:
    """Generate stratified per-class train/val/test splits if not already present."""

    splits_dir = dataset_root / "splits"

    if (splits_dir / "train.txt").exists():
        log("Dataset splits already exist")
        return

    log("Generating dataset splits")

    train_files, val_files, test_files = [], [], []

    for class_name in classes:
        class_dir = dataset_root / class_name
        images = sorted(
            f"{class_name}/{p.name}" for p in class_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )

        t, v, te = generate_split(
            image_files=[Path(p) for p in images],
            seed=seed,
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
        )

        train_files.extend(t)
        val_files.extend(v)
        test_files.extend(te)

    save_split_files(dataset_root, train_files, val_files, test_files)
    log("Dataset splits generated")


def train() -> None:

    log("Starting gender model training")

    config_path = CURRENT_DIR / "params.yaml"
    config = load_config(config_path)

    classes      = ["male", "female"]
    dataset_root = Path(config.get("dataset_root", "dataset/gender_model"))
    image_size   = int(config.get("image_size", 224))
    batch_size   = int(config.get("batch_size", 32))
    num_workers  = int(config.get("num_workers", 4))

    validate_dataset(dataset_path=str(dataset_root), classes=classes)

    ensure_splits_exist(dataset_root, classes)

    train_dataset = ImageFolder(
        root=str(dataset_root),
        transform=build_transforms(image_size, augment=True),
    )

    val_dataset = ImageFolder(
        root=str(dataset_root),
        transform=build_transforms(image_size, augment=False),
    )

    log(f"Train samples: {len(train_dataset)}")
    log(f"Val samples:   {len(val_dataset)}")
    log(f"Classes: {train_dataset.classes}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )

    model   = get_model(config["num_classes"])
    loss_fn = nn.CrossEntropyLoss()

    # No prepare_batch_fn needed: ImageFolder batches are already (images, labels) tensors.
    train_loop(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        config=config,
        experiments_dir=EXPERIMENTS_DIR,
        prepare_batch_fn=None,
    )


if __name__ == "__main__":
    train()