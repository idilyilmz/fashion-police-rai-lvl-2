import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from training.trainer import train_loop
from segmentation.model import get_model

NUM_CLASSES = 9
IMAGE_SIZE = 32


def _make_loader():
    images = torch.rand(4, 3, IMAGE_SIZE, IMAGE_SIZE)
    masks = torch.randint(0, NUM_CLASSES, (4, IMAGE_SIZE, IMAGE_SIZE))
    return DataLoader(TensorDataset(images, masks), batch_size=2)


def test_segmentation_training_creates_artifacts(tmp_path):
    loader = _make_loader()
    model = get_model(NUM_CLASSES)
    loss_fn = nn.CrossEntropyLoss()

    config = {
        "learning_rate": 0.001,
        "batch_size": 2,
        "num_workers": 0,
        "epochs": 1,
        "optimizer": "adam",
        "image_size": IMAGE_SIZE,
        "num_classes": NUM_CLASSES,
    }

    run_id, run_dir, metrics = train_loop(
        model=model,
        train_loader=loader,
        val_loader=loader,
        loss_fn=loss_fn,
        config=config,
        experiments_dir=tmp_path / "experiments",
    )

    assert run_dir.exists()
    assert (run_dir / "config.yaml").exists()
    assert (run_dir / "metrics.json").exists()
    assert (run_dir / "best_model.pth").exists()
    assert (run_dir / "last_model.pth").exists()
    assert metrics["best_val_loss"] < float("inf")
    assert run_id == "run_001"
