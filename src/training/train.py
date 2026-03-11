from pathlib import Path
import sys
import time
import faulthandler
import csv
import json

import yaml

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import Adam

from config import load_config
from model import get_model
from evaluation.metrics import mean_iou


CURRENT_DIR = Path(__file__).resolve().parent
SRC_DIR = CURRENT_DIR.parent
PROJECT_ROOT = SRC_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset import PeopleClothingDataset
from dataset_splitter import find_png_dirs, generate_split, save_split_files


faulthandler.enable()

torch.backends.cudnn.benchmark = True


def log(msg):
    now = time.strftime("%H:%M:%S")
    print(f"[{now}] {msg}", flush=True)


def create_run_directory(experiments_dir: Path) -> tuple[str, Path]:
    """Create the next sequential run directory (run_001, run_002, ...)."""

    experiments_dir.mkdir(parents=True, exist_ok=True)

    max_run_number = 0

    for path in experiments_dir.iterdir():
        if not path.is_dir():
            continue

        name = path.name
        if not name.startswith("run_"):
            continue

        run_number_text = name[4:]
        if not run_number_text.isdigit():
            continue

        max_run_number = max(max_run_number, int(run_number_text))

    next_run_number = max_run_number + 1
    run_id = f"run_{next_run_number:03d}"
    run_dir = experiments_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    return run_id, run_dir


def save_run_config(config: dict, config_path: Path) -> None:
    """Persist the exact config used for this run for reproducibility."""

    with config_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False)


def save_run_metrics(metrics: dict, metrics_path: Path) -> None:
    """Persist run metrics as JSON for easy per-run inspection."""

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)


def append_results_csv(results_csv_path: Path, metrics: dict) -> None:
    """Append this run to the global results table, creating headers once."""

    fieldnames = [
        "run_id",
        "learning_rate",
        "batch_size",
        "optimizer",
        "epochs",
        "image_size",
        "best_val_loss",
        "final_val_acc",
        "final_val_miou",
        "total_training_time",
    ]

    results_csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = results_csv_path.exists()

    with results_csv_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({key: metrics.get(key) for key in fieldnames})


def ensure_splits_exist(
    dataset_root,
    seed=42,
    train_ratio=0.7,
    val_ratio=0.15,
    test_ratio=0.15,
    force_regenerate=False,
):

    dataset_root = Path(dataset_root)

    # Split files are treated as cached artifacts for reproducible runs.
    splits_dir = dataset_root / "splits"
    train_file = splits_dir / "train.txt"
    val_file = splits_dir / "val.txt"
    test_file = splits_dir / "test.txt"

    if not force_regenerate and train_file.exists() and val_file.exists() and test_file.exists():
        log("Dataset splits already exist")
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

    # Deterministic split generation is controlled by the seed argument.
    train_files, val_files, test_files = generate_split(
        image_files=image_files,
        seed=seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )

    save_split_files(dataset_root, train_files, val_files, test_files)

    log("Dataset splits generated")


def collate_batch(batch):
    """Convert numpy dataset samples into batched torch tensors."""

    images, masks = zip(*batch)

    # Convert HWC uint8 images to normalized CHW float tensors.
    images_tensor = torch.stack([
        torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        for img in images
    ])

    # Masks remain integer class indices for CrossEntropyLoss.
    masks_tensor = torch.stack([
        torch.from_numpy(mask).long()
        for mask in masks
    ])

    return images_tensor, masks_tensor


def gpu_resize(images, masks, image_size):
    """Resize image/mask tensors on GPU to keep CPU workers lightweight."""

    if image_size is None:
        return images, masks

    # Bilinear for images, nearest for masks to preserve class IDs.
    images = F.interpolate(
        images,
        size=(image_size, image_size),
        mode="bilinear",
        align_corners=False,
    )

    masks = F.interpolate(
        masks.unsqueeze(1).float(),
        size=(image_size, image_size),
        mode="nearest",
    ).squeeze(1).long()

    return images, masks


def run_epoch(
    model,
    dataloader,
    device,
    loss_fn,
    scaler,
    image_size,
    num_classes,
    compute_miou,  # NEW: flag to enable/disable mIoU computation
    optimizer=None,
):

    # Reuse the same loop for train and validation; optimizer toggles mode.
    is_training = optimizer is not None

    if is_training:
        model.train()
    else:
        model.eval()

    # Aggregate weighted-by-batch metrics for epoch-level averages.
    running_loss = 0.0
    running_acc = 0.0

    # Only initialize mIoU accumulator if enabled
    if compute_miou:
        running_miou = 0.0

    samples = 0

    for batch_idx, (images, masks) in enumerate(dataloader):

        log(f"Batch {batch_idx} loaded")

        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        images, masks = gpu_resize(images, masks, image_size)

        images = images.to(memory_format=torch.channels_last)

        if is_training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):

            # Enable mixed precision only on CUDA for speed and memory savings.
            with torch.autocast("cuda", enabled=(device == "cuda")):

                logits = model(images)["out"]

                if logits.shape[-2:] != masks.shape[-2:]:

                    logits = F.interpolate(
                        logits,
                        size=masks.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )

                loss = loss_fn(logits, masks)

            if is_training:

                # GradScaler keeps FP16 training numerically stable.
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        batch_size = images.size(0)
        samples += batch_size

        running_loss += loss.item() * batch_size

        # Pixel accuracy over the full batch.
        preds = torch.argmax(logits, dim=1)

        acc = (preds == masks).float().mean().item()

        running_acc += acc * batch_size

        # Optional mIoU calculation
        if compute_miou:
            miou, _ = mean_iou(preds, masks, num_classes)
            running_miou += miou * batch_size

    # Return metrics depending on configuration
    if compute_miou:
        return running_loss / samples, running_acc / samples, running_miou / samples
    else:
        return running_loss / samples, running_acc / samples, None


def train():

    log("Starting training")

    config_path = CURRENT_DIR / "params.yaml"
    config = load_config(config_path)

    # NEW: optional mIoU calculation controlled via config
    compute_miou = config.get("compute_miou", True)

    # Each call to train() gets a new run directory for traceable experiments.
    experiments_dir = PROJECT_ROOT / "experiments"
    run_id, run_dir = create_run_directory(experiments_dir)
    log(f"Created experiment run: {run_id}")

    save_run_config(config, run_dir / "config.yaml")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    log(f"Using device: {device}")

    # Read commonly tuned hyperparameters once for consistent logging and outputs.
    dataset_root = config.get("dataset_root", "dataset/segmentation")
    image_size = config.get("image_size")
    batch_size = int(config.get("batch_size", 8))
    num_workers = int(config.get("num_workers", 4))

    ensure_splits_exist(dataset_root)

    train_dataset = PeopleClothingDataset(dataset_root, split="train")
    val_dataset = PeopleClothingDataset(dataset_root, split="val")

    log(f"Train samples: {len(train_dataset)}")
    log(f"Val samples: {len(val_dataset)}")

    collate_function = collate_batch

    # Keep train/val loader settings aligned except for shuffle.
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
        persistent_workers=(num_workers > 0),
        collate_fn=collate_function,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
        persistent_workers=(num_workers > 0),
        collate_fn=collate_function,
    )

    log("Building model")

    model = get_model(config["num_classes"])
    model = model.to(device)
    model = model.to(memory_format=torch.channels_last)

    # Optimizer remains configurable in metrics; current implementation uses Adam.
    optimizer = Adam(
        model.parameters(),
        lr=config["learning_rate"]
    )

    loss_fn = nn.CrossEntropyLoss()

    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))

    if device == "cuda":
        log(f"GPU: {torch.cuda.get_device_name(0)}")

    # Store checkpoints inside the run directory instead of a shared folder.
    best_checkpoint_path = run_dir / "best_model.pth"
    last_checkpoint_path = run_dir / "last_model.pth"

    best_val_loss = float("inf")
    final_val_acc = 0.0

    training_start = time.time()

    for epoch in range(config["epochs"]):

        log(f"Epoch {epoch+1}/{config['epochs']}")

        epoch_start = time.time()

        # One training pass followed by one validation pass per epoch.
        train_loss, train_acc, train_miou = run_epoch(
            model,
            train_loader,
            device,
            loss_fn,
            scaler,
            image_size,
            config["num_classes"],
            compute_miou,
            optimizer,
        )

        val_loss, val_acc, val_miou = run_epoch(
            model,
            val_loader,
            device,
            loss_fn,
            scaler,
            image_size,
            config["num_classes"],
            compute_miou,
            None,
        )

        epoch_time = time.time() - epoch_start
        final_val_acc = val_acc

        # Logging adapts automatically depending on whether mIoU is enabled
        if compute_miou:
            log(
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} train_miou={train_miou:.4f} "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_miou={val_miou:.4f}"
            )
        else:
            log(
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
            )

        log(f"Epoch time: {epoch_time:.2f}s")

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            # Save full training state for potential resume or analysis.
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": config,
                    "val_loss": val_loss,
                },
                best_checkpoint_path,
            )

            log("Saved new best model checkpoint")

    # Final checkpoint captures the terminal model state after all epochs.
    torch.save(
        {
            "epoch": config["epochs"],
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
        },
        last_checkpoint_path,
    )

    # Safety fallback: ensure best_model.pth always exists for downstream tooling.
    if not best_checkpoint_path.exists():
        torch.save(
            {
                "epoch": config["epochs"],
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": config,
                "val_loss": best_val_loss,
            },
            best_checkpoint_path,
        )

    total_time = time.time() - training_start

    # Compact run summary for quick experiment comparison.
    run_metrics = {
        "run_id": run_id,
        "learning_rate": config.get("learning_rate"),
        "batch_size": batch_size,
        "optimizer": config.get("optimizer", "adam"),
        "epochs": config.get("epochs"),
        "image_size": image_size,
        "best_val_loss": best_val_loss,
        "final_val_acc": final_val_acc,
        "final_val_miou": val_miou,
        "total_training_time": total_time,
    }

    save_run_metrics(run_metrics, run_dir / "metrics.json")
    append_results_csv(experiments_dir / "results.csv", run_metrics)

    log("Training complete")
    log(f"Total training time: {total_time:.2f}s")


if __name__ == "__main__":
    train()