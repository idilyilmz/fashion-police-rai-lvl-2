"""
Shared training engine.

All generic utilities live here. Each model's own train.py provides:
  - a model factory
  - train/val DataLoaders
  - a loss function
  - (optionally) a prepare_batch_fn to transform raw batches before the forward pass
    - (optionally) a prepare_logits_fn to adapt model outputs for task-specific losses

Then it calls train_loop() and everything else is handled here.
"""

from pathlib import Path
from datetime import datetime
import time
import csv
import json

import yaml

import torch
from torch import nn
from torch.optim import Adam

from evaluation.metrics import mean_iou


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
        "final_val_miou",
        "total_training_time",
    ]

    results_csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = results_csv_path.exists()

    with results_csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({key: metrics.get(key) for key in fieldnames})


def _resolve_resume_checkpoint(config: dict) -> Path | None:
    """Resolve optional checkpoint path used to continue training."""

    checkpoint_value = config.get("resume_from_checkpoint")
    if checkpoint_value is None:
        return None

    checkpoint_text = str(checkpoint_value).strip()
    if checkpoint_text == "":
        return None

    checkpoint_path = Path(checkpoint_text)
    if not checkpoint_path.is_absolute():
        checkpoint_path = Path.cwd() / checkpoint_path

    return checkpoint_path.resolve()

# ---------------------------------------------------------------------------
# Epoch loop
# ---------------------------------------------------------------------------

def run_epoch(
    model: nn.Module,
    dataloader,
    device: str,
    loss_fn: nn.Module,
    scaler,
    num_classes: int | None = None,
    compute_miou: bool = False,
    optimizer=None,
    prepare_batch_fn=None,
    prepare_logits_fn=None,
):
    """
    Single train or validation pass.

    prepare_batch_fn(batch, device) -> (images, targets)
        Called after moving nothing — the function is responsible for moving
        tensors to device and any resizing. If None, the batch is expected to
        already be a (images, targets) tuple of tensors ready for the forward pass.

    prepare_logits_fn(logits, targets) -> logits
        Optional task-specific hook to adapt model outputs before loss/metrics.
        Useful for segmentation models that return dict outputs or spatial logits
        that need resizing.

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
    running_miou = 0.0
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

        if is_training:
            with torch.autocast("cuda", enabled=(device == "cuda")):
                logits = model(images)

                if prepare_logits_fn is not None:
                    logits = prepare_logits_fn(logits, targets)

                loss = loss_fn(logits, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            with torch.inference_mode():
                with torch.autocast("cuda", enabled=(device == "cuda")):
                    logits = model(images)

                    if prepare_logits_fn is not None:
                        logits = prepare_logits_fn(logits, targets)

                    loss = loss_fn(logits, targets)

        batch_size = images.size(0)
        samples += batch_size
        running_loss += loss.item() * batch_size

        with torch.no_grad():
            preds = torch.argmax(logits, dim=1)
            acc = (preds == targets).float().mean().item()
            running_acc += acc * batch_size

            if compute_miou:
                if num_classes is None:
                    raise ValueError("compute_miou=True requires config['num_classes']")
                batch_miou, _ = mean_iou(preds, targets, num_classes)
                running_miou += batch_miou * batch_size

        del images, targets, logits, preds, loss

    epoch_miou = (running_miou / samples) if compute_miou else None
    return running_loss / samples, running_acc / samples, epoch_miou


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
    checkpoints_dir: Path,
    prepare_batch_fn=None,
    prepare_logits_fn=None,
) -> tuple[str, Path, dict]:
    """
    Full training loop: epochs, checkpointing, and metrics persistence.

    experiments_dir  controls where run_001/, run_002/, ... are saved.
                     Pass a model-specific path so each model keeps its own runs.

    checkpoints_dir  (optional) if provided, best_model.pth is saved here instead of experiments_dir.
                     If None, best model is saved in experiments_dir.

    prepare_batch_fn and prepare_logits_fn see run_epoch docstring.

    Returns (run_id, run_dir, run_metrics).
    """

    run_id, run_dir = create_run_directory(experiments_dir)
    log(f"Created experiment run: {run_id}")

    save_run_config(config, run_dir / "config.yaml")

    device = config.get("device", "cpu" if torch.cuda.is_available() else "cpu")

    log(f"Using device: {device}")

    if device == "cuda":
        log(f"GPU: {torch.cuda.get_device_name(0)}")

    model = model.to(device)
    model = model.to(memory_format=torch.channels_last)
    loss_fn = loss_fn.to(device) # Move loss function to device for potential class weights

    optimizer = Adam(model.parameters(), lr=config["learning_rate"])
    scaler = torch.amp.GradScaler(enabled=(device == "cuda"))

    start_epoch = 0
    resume_checkpoint_path = _resolve_resume_checkpoint(config)
    if resume_checkpoint_path is not None:
        if not resume_checkpoint_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_checkpoint_path}")

        log(f"Resuming from checkpoint: {resume_checkpoint_path}")
        checkpoint = torch.load(resume_checkpoint_path, map_location=device)

        model.load_state_dict(checkpoint["model_state_dict"])

        if bool(config.get("resume_optimizer_state", True)) and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            log("Restored optimizer state")

        if "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
            log("Restored GradScaler state")

        start_epoch = int(checkpoint.get("epoch", 0))
        log(f"Continuing from epoch {start_epoch}")

    image_size = config.get("image_size")
    batch_size = int(config.get("batch_size", 8))
    compute_miou = bool(config.get("compute_miou", False))
    num_classes = int(config["num_classes"]) if compute_miou else None
    best_model_metric = str(config.get("best_model_metric", "val_loss")).lower()

    if best_model_metric not in {"val_loss", "val_miou"}:
        raise ValueError("best_model_metric must be either 'val_loss' or 'val_miou'")

    if best_model_metric == "val_miou" and not compute_miou:
        log("best_model_metric=val_miou requires compute_miou=true; falling back to val_loss")
        best_model_metric = "val_loss"

    # Use separate checkpoints_dir for best model if provided
    best_model_dir = checkpoints_dir
    best_model_dir.mkdir(parents=True, exist_ok=True)
    
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    best_checkpoint_path = best_model_dir / f"best_model_{run_timestamp}.pth"
    last_checkpoint_path = run_dir / f"last_model_{run_timestamp}.pth"

    # Keep legacy filenames so existing inference configs remain valid.
    legacy_best_checkpoint_path = best_model_dir / "best_model.pth"
    legacy_last_checkpoint_path = run_dir / "last_model.pth"

    best_val_loss = float("inf")
    if resume_checkpoint_path is not None and bool(config.get("resume_best_val_loss", True)):
        resume_val_loss = checkpoint.get("val_loss")
        if resume_val_loss is not None:
            best_val_loss = float(resume_val_loss)
            log(f"Initialized best_val_loss from checkpoint: {best_val_loss:.4f}")

    best_val_miou = float("-inf")
    if resume_checkpoint_path is not None and bool(config.get("resume_best_val_miou", True)):
        resume_val_miou = checkpoint.get("val_miou")
        if resume_val_miou is not None:
            best_val_miou = float(resume_val_miou)
            log(f"Initialized best_val_miou from checkpoint: {best_val_miou:.4f}")

    final_val_acc = 0.0
    final_val_miou = None
    training_start = time.time()

    for local_epoch in range(config["epochs"]):

        epoch = start_epoch + local_epoch

        log(
            f"Epoch {epoch + 1} "
            f"(session {local_epoch + 1}/{config['epochs']})"
        )
        epoch_start = time.time()

        train_loss, train_acc, train_miou = run_epoch(
            model, train_loader, device, loss_fn, scaler,
            num_classes=num_classes, compute_miou=compute_miou,
            optimizer=optimizer,
            prepare_batch_fn=prepare_batch_fn,
            prepare_logits_fn=prepare_logits_fn,
        )

        val_loss, val_acc, val_miou = run_epoch(
            model, val_loader, device, loss_fn, scaler,
            num_classes=num_classes, compute_miou=compute_miou,
            optimizer=None,
            prepare_batch_fn=prepare_batch_fn,
            prepare_logits_fn=prepare_logits_fn,
        )

        epoch_time = time.time() - epoch_start
        final_val_acc = val_acc
        final_val_miou = val_miou

        if compute_miou:
            log(
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} train_miou={train_miou:.4f} "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_miou={val_miou:.4f} "
                f"time={epoch_time:.2f}s"
            )
        else:
            log(
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
                f"time={epoch_time:.2f}s"
            )

        is_new_best = False
        if best_model_metric == "val_miou":
            if val_miou is not None and val_miou > best_val_miou:
                best_val_miou = val_miou
                is_new_best = True
        elif val_loss < best_val_loss:
            best_val_loss = val_loss
            is_new_best = True

        if is_new_best:
            if val_loss < best_val_loss:
                best_val_loss = val_loss
            best_checkpoint_payload = {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "config": config,
                "val_loss": val_loss,
                "val_miou": val_miou,
            }
            torch.save(best_checkpoint_payload, best_checkpoint_path)
            torch.save(best_checkpoint_payload, legacy_best_checkpoint_path)
            log(f"Saved new best model checkpoint: {best_checkpoint_path.name}")

    last_checkpoint_payload = {
        "epoch": start_epoch + config["epochs"],
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "config": config,
        "val_loss": best_val_loss,
        "val_miou": final_val_miou,
    }
    torch.save(last_checkpoint_payload, last_checkpoint_path)
    torch.save(last_checkpoint_payload, legacy_last_checkpoint_path)

    # Safety fallback: ensure best model checkpoints always exist.
    if not best_checkpoint_path.exists():
        fallback_payload = {
            "epoch": start_epoch + config["epochs"],
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "config": config,
            "val_loss": best_val_loss,
            "val_miou": final_val_miou,
        }
        torch.save(fallback_payload, best_checkpoint_path)
        torch.save(fallback_payload, legacy_best_checkpoint_path)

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
        "final_val_miou": final_val_miou,
        "total_training_time": total_time,
    }

    save_run_metrics(run_metrics, run_dir / "metrics.json")
    append_results_csv(experiments_dir / "results.csv", run_metrics)

    log("Training complete")
    log(f"Total training time: {total_time:.2f}s")

    return run_id, run_dir, run_metrics
