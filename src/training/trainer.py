"""
Shared training engine.

All generic utilities live here. Each model's own train.py provides:
  - a model factory
  - train/val DataLoaders
  - a loss function
  - (optionally) a prepare_batch_fn to transform raw batches before the forward pass

Then it calls train_loop() and everything else is handled here.
"""

from pathlib import Path
import time
import csv
import json

import yaml

import torch
from torch import nn
import torch.nn.functional as F
from torch.optim import Adam


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def log(msg: str) -> None:
    now = time.strftime("%H:%M:%S")
    print(f"[{now}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Experiment bookkeeping
# ---------------------------------------------------------------------------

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
    with config_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)


def save_run_metrics(metrics: dict, metrics_path: Path) -> None:
    """Persist run metrics as JSON for easy per-run inspection."""
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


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
        "total_training_time",
    ]

    results_csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = results_csv_path.exists()

    with results_csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({key: metrics.get(key) for key in fieldnames})

# ---------------------------------------------------------------------------
# Epoch loop
# ---------------------------------------------------------------------------

def run_epoch(
    model: nn.Module,
    dataloader,
    device: str,
    loss_fn: nn.Module,
    scaler,
    optimizer=None,
    prepare_batch_fn=None,
):
    """
    Single train or validation pass.

    prepare_batch_fn(batch, device) -> (images, targets)
        Called after moving nothing — the function is responsible for moving
        tensors to device and any resizing. If None, the batch is expected to
        already be a (images, targets) tuple of tensors ready for the forward pass.

    optimizer=None  -> validation mode (no gradients, no weight updates)
    optimizer=...   -> training mode
    """

    is_training = optimizer is not None

    if is_training:
        model.train()
    else:
        model.eval()

    running_loss = 0.0
    running_acc = 0.0
    samples = 0

    for batch_idx, batch in enumerate(dataloader):

        log(f"Batch {batch_idx} loaded")

        if prepare_batch_fn is not None:
            images, targets = prepare_batch_fn(batch, device)
        else:
            images, targets = batch
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

        images = images.to(memory_format=torch.channels_last)

        if is_training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):
            with torch.autocast("cuda", enabled=(device == "cuda")):
                logits = model(images)
                loss = loss_fn(logits, targets)

            if is_training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        batch_size = images.size(0)
        samples += batch_size
        running_loss += loss.item() * batch_size

        preds = torch.argmax(logits, dim=1)
        acc = (preds == targets).float().mean().item()
        running_acc += acc * batch_size

    return running_loss / samples, running_acc / samples


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train_loop(
    model: nn.Module,
    train_loader,
    val_loader,
    loss_fn: nn.Module,
    config: dict,
    experiments_dir: Path,
    prepare_batch_fn=None,
) -> tuple[str, Path, dict]:
    """
    Full training loop: epochs, checkpointing, and metrics persistence.

    experiments_dir  controls where run_001/, run_002/, ... are saved.
                     Pass a model-specific path so each model keeps its own runs.

    prepare_batch_fn see run_epoch docstring.

    Returns (run_id, run_dir, run_metrics).
    """

    run_id, run_dir = create_run_directory(experiments_dir)
    log(f"Created experiment run: {run_id}")

    save_run_config(config, run_dir / "config.yaml")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"Using device: {device}")

    if device == "cuda":
        log(f"GPU: {torch.cuda.get_device_name(0)}")

    model = model.to(device)
    model = model.to(memory_format=torch.channels_last)

    optimizer = Adam(model.parameters(), lr=config["learning_rate"])
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))

    image_size = config.get("image_size")
    batch_size = int(config.get("batch_size", 8))

    best_checkpoint_path = run_dir / "best_model.pth"
    last_checkpoint_path = run_dir / "last_model.pth"

    best_val_loss = float("inf")
    final_val_acc = 0.0
    training_start = time.time()

    for epoch in range(config["epochs"]):

        log(f"Epoch {epoch + 1}/{config['epochs']}")
        epoch_start = time.time()

        train_loss, train_acc = run_epoch(
            model, train_loader, device, loss_fn, scaler,
            optimizer=optimizer, prepare_batch_fn=prepare_batch_fn,
        )

        val_loss, val_acc = run_epoch(
            model, val_loader, device, loss_fn, scaler,
            optimizer=None, prepare_batch_fn=prepare_batch_fn,
        )

        epoch_time = time.time() - epoch_start
        final_val_acc = val_acc

        log(
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
            f"time={epoch_time:.2f}s"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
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

    torch.save(
        {
            "epoch": config["epochs"],
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
        },
        last_checkpoint_path,
    )

    # Safety fallback: ensure best_model.pth always exists.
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

    run_metrics = {
        "run_id": run_id,
        "learning_rate": config.get("learning_rate"),
        "batch_size": batch_size,
        "optimizer": config.get("optimizer", "adam"),
        "epochs": config.get("epochs"),
        "image_size": image_size,
        "best_val_loss": best_val_loss,
        "final_val_acc": final_val_acc,
        "total_training_time": total_time,
    }

    save_run_metrics(run_metrics, run_dir / "metrics.json")
    append_results_csv(experiments_dir / "results.csv", run_metrics)

    log("Training complete")
    log(f"Total training time: {total_time:.2f}s")

    return run_id, run_dir, run_metrics
