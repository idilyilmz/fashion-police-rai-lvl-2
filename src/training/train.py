from pathlib import Path
import sys

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import Adam

from config import load_config
from model import get_model


CURRENT_DIR = Path(__file__).resolve().parent
SRC_DIR = CURRENT_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset import PeopleClothingDataset


def collate_fn(batch, image_size: int | None):

    images, masks = zip(*batch)

    images_tensor = torch.stack([
        torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        for image in images
    ])

    masks_tensor = torch.stack([
        torch.from_numpy(mask).long()
        for mask in masks
    ])

    if image_size is not None:
        images_tensor = F.interpolate(
            images_tensor,
            size=(image_size, image_size),
            mode="bilinear",
            align_corners=False,
        )

        masks_tensor = F.interpolate(
            masks_tensor.unsqueeze(1).float(),
            size=(image_size, image_size),
            mode="nearest",
        ).squeeze(1).long()

    return images_tensor, masks_tensor


def run_epoch(
    model,
    dataloader,
    device,
    loss_fn,
    optimizer=None,
):

    is_training = optimizer is not None

    if is_training:
        model.train()
    else:
        model.eval()

    running_loss = 0.0
    running_pixel_acc = 0.0
    sample_count = 0

    for images, masks in dataloader:

        images = images.to(device)
        masks = masks.to(device)

        if is_training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_training):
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
                loss.backward()
                optimizer.step()

        batch_size = images.size(0)
        sample_count += batch_size
        running_loss += loss.item() * batch_size

        preds = torch.argmax(logits, dim=1)
        pixel_acc = (preds == masks).float().mean().item()
        running_pixel_acc += pixel_acc * batch_size

    avg_loss = running_loss / sample_count
    avg_pixel_acc = running_pixel_acc / sample_count

    return avg_loss, avg_pixel_acc


def train():

    config_path = CURRENT_DIR / "params.yaml"
    config = load_config(config_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset_root = config.get("dataset_root", "dataset/segmentation")
    image_size = config.get("image_size")
    batch_size = config.get("batch_size", 8)
    num_workers = config.get("num_workers", 0)

    train_dataset = PeopleClothingDataset(dataset_root, split="train")
    val_dataset = PeopleClothingDataset(dataset_root, split="val")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
        collate_fn=lambda batch: collate_fn(batch, image_size),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
        collate_fn=lambda batch: collate_fn(batch, image_size),
    )

    model = get_model(config["num_classes"])
    model = model.to(device)

    optimizer = Adam(
        model.parameters(),
        lr=config["learning_rate"]
    )

    loss_fn = nn.CrossEntropyLoss()

    print("Training config:")
    print(config)
    print(f"Device: {device}")
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples:   {len(val_dataset)}")

    checkpoints_dir = Path("checkpoints")
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")

    for epoch in range(config["epochs"]):

        print(f"Epoch {epoch+1}/{config['epochs']}")

        train_loss, train_acc = run_epoch(
            model=model,
            dataloader=train_loader,
            device=device,
            loss_fn=loss_fn,
            optimizer=optimizer,
        )

        val_loss, val_acc = run_epoch(
            model=model,
            dataloader=val_loader,
            device=device,
            loss_fn=loss_fn,
            optimizer=None,
        )

        print(
            f"  train_loss={train_loss:.4f} train_pixel_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_pixel_acc={val_acc:.4f}"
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
                checkpoints_dir / "best_model.pth",
            )

            print("  Saved new best model checkpoint.")

    torch.save(
        {
            "epoch": config["epochs"],
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
        },
        checkpoints_dir / "last_model.pth",
    )

    print("Training complete.")

if __name__ == "__main__":
    train()