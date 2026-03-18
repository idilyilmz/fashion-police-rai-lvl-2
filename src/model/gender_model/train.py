"""
Gender model training entry point.

Model-specific responsibilities handled here:
    - Validating the dataset and split files
    - Building split-based train/val datasets from class folders
  - Calling the shared train_loop from src/training/trainer.py

Everything else (run directories, checkpointing, metrics) is in trainer.py.
Expected dataset layout:
  data/gender_dataset/
    male/    *.jpg / *.png
    female/  *.jpg / *.png
"""

from pathlib import Path
import sys
import random

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.v2 as T
from PIL import Image

CURRENT_DIR = Path(__file__).resolve().parent
SRC_DIR = CURRENT_DIR.parent
PROJECT_ROOT = SRC_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from training.config import load_config
from training.trainer import log, train_loop
from gender_model.model import get_model
from dataset_validator import validate_dataset
from dataset_splitter import save_split_files


EXPERIMENTS_DIR = CURRENT_DIR / "experiments"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints" / "gender_model"

# ImageNet statistics used because we start from a pretrained ResNet-50.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


class SplitImageDataset(Dataset):
    """Dataset built from split txt files with class_name/filename entries."""

    def __init__(
        self,
        dataset_root: Path,
        split_files: list[str],
        class_to_idx: dict[str, int],
        transform,
    ) -> None:
        self.samples: list[tuple[Path, int]] = []
        self.transform = transform

        for rel in split_files:
            rel_path = Path(rel)
            if len(rel_path.parts) >= 2:
                class_name = rel_path.parts[0]
                if class_name not in class_to_idx:
                    raise ValueError(f"Unknown class '{class_name}' in split entry: {rel}")

                image_path = dataset_root / rel_path
                if not image_path.exists():
                    raise FileNotFoundError(f"Image from split not found: {image_path}")

                self.samples.append((image_path, class_to_idx[class_name]))
                continue

            # Backward compatibility: old split files may store only filenames.
            # Infer class by finding which class folder contains this file.
            filename = rel_path.name
            matches: list[tuple[Path, str]] = []
            for class_name in class_to_idx:
                candidate = dataset_root / class_name / filename
                if candidate.exists():
                    matches.append((candidate, class_name))

            if len(matches) == 0:
                raise FileNotFoundError(
                    f"Split filename '{filename}' not found in any class directory"
                )
            if len(matches) > 1:
                raise RuntimeError(
                    f"Ambiguous split filename '{filename}' exists in multiple classes"
                )

            image_path, class_name = matches[0]
            self.samples.append((image_path, class_to_idx[class_name]))

        if len(self.samples) == 0:
            raise RuntimeError("Split dataset is empty.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        image_path, label = self.samples[idx]
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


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


def ensure_splits_exist(
    dataset_root: Path,
    classes: list[str],
    seed: int = 42,
    force_regenerate: bool = False,
) -> None:
    """Generate stratified per-class train/val/test splits if not already present."""

    splits_dir = dataset_root / "splits"

    if not force_regenerate and (splits_dir / "train.txt").exists():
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

        rng = random.Random(seed)
        shuffled = list(images)
        rng.shuffle(shuffled)

        total = len(shuffled)
        train_end = int(total * 0.7)
        val_end = train_end + int(total * 0.15)

        t = shuffled[:train_end]
        v = shuffled[train_end:val_end]
        te = shuffled[val_end:]

        train_files.extend(t)
        val_files.extend(v)
        test_files.extend(te)

    save_split_files(dataset_root, train_files, val_files, test_files)
    log("Dataset splits generated")


def split_files_use_class_paths(entries: list[str]) -> bool:
    return all(len(Path(item).parts) >= 2 for item in entries)


def load_split_file(dataset_root: Path, split_name: str) -> list[str]:
    split_path = dataset_root / "splits" / f"{split_name}.txt"
    if not split_path.exists():
        raise FileNotFoundError(f"Split file not found: {split_path}")

    entries = [line.strip() for line in split_path.read_text().splitlines() if line.strip()]
    if len(entries) == 0:
        raise RuntimeError(f"Split file is empty: {split_path}")
    return entries


def train() -> None:

    log("Starting gender model training")

    config_path = CURRENT_DIR / "params.yaml"
    config = load_config(config_path)

    classes      = ["male", "female"]
    dataset_root = Path(config.get("dataset_root", "dataset/gender_model"))
    image_size   = int(config.get("image_size", 224))
    batch_size   = int(config.get("batch_size", 32))
    num_workers  = int(config.get("num_workers", 4))

    validate_dataset(dataset_path=str(dataset_root), classes=classes, check_corrupt=False)
    ensure_splits_exist(dataset_root, classes)

    # Upgrade legacy split files (filename-only) to class-relative paths.
    existing_train = load_split_file(dataset_root, "train")
    if not split_files_use_class_paths(existing_train):
        log("Legacy split format detected, regenerating split files")
        ensure_splits_exist(dataset_root, classes, seed=42, force_regenerate=True)
        existing_train = load_split_file(dataset_root, "train")

    class_to_idx = {name: idx for idx, name in enumerate(classes)}
    train_files = existing_train
    val_files = load_split_file(dataset_root, "val")

    train_dataset = SplitImageDataset(
        dataset_root=dataset_root,
        split_files=train_files,
        class_to_idx=class_to_idx,
        transform=build_transforms(image_size, augment=True),
    )

    val_dataset = SplitImageDataset(
        dataset_root=dataset_root,
        split_files=val_files,
        class_to_idx=class_to_idx,
        transform=build_transforms(image_size, augment=False),
    )

    log(f"Train samples: {len(train_dataset)}")
    log(f"Val samples:   {len(val_dataset)}")
    log(f"Classes: {classes}")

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
        checkpoints_dir=CHECKPOINTS_DIR,
        prepare_batch_fn=None,
    )


if __name__ == "__main__":
    train()