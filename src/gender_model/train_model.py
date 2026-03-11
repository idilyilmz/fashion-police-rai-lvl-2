from pathlib import Path
import sys
import csv

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

# so Python can find the src folder
sys.path.append(str(Path(__file__).resolve().parents[1]))

from dataset_validator import validate_dataset


# paths
DATASET_PATH = Path("data/gender_dataset")
MODELS_DIR = Path("models")
DEFAULT_MODEL_NAME = "gender_model.pth"
TRAINING_METRICS_PATH = Path("reports/training_metrics/training_metrics.csv")

# settings
IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 0.001
CLASS_NAMES = ["male", "female"]


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_transforms():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor()
    ])


def load_dataset():
    transform = get_transforms()

    dataset = datasets.ImageFolder(DATASET_PATH, transform=transform)

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    return dataset, dataloader


def create_model():
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, 2)

    return model


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    epoch_loss = running_loss / len(dataloader)
    epoch_accuracy = 100 * correct / total

    return epoch_loss, epoch_accuracy


def save_model(model, model_name=DEFAULT_MODEL_NAME):
    model_path = MODELS_DIR / model_name
    model_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), model_path)
    print(f"\nModel saved to: {model_path}")


def load_model(device=None, model_name=DEFAULT_MODEL_NAME):
    if device is None:
        device = get_device()

    model_path = MODELS_DIR / model_name
    model = create_model()

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    return model


def save_training_metrics(metrics):
    TRAINING_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(TRAINING_METRICS_PATH, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "loss", "accuracy"])

        for row in metrics:
            writer.writerow(row)

    print(f"Training metrics saved to: {TRAINING_METRICS_PATH}")


def main():
    print("\nStarting dataset validation...\n")

    validate_dataset(
        dataset_path=str(DATASET_PATH),
        classes=CLASS_NAMES
    )

    print("\nDataset validation completed")
    print("\nStarting training...\n")

    device = get_device()
    print(f"Device: {device}")

    dataset, dataloader = load_dataset()

    print(f"Number of images: {len(dataset)}")
    print(f"Classes found: {dataset.classes}")
    print(f"Class to index: {dataset.class_to_idx}")

    model = create_model().to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    training_metrics = []

    for epoch in range(EPOCHS):
        loss, accuracy = train_one_epoch(
            model,
            dataloader,
            criterion,
            optimizer,
            device
        )

        training_metrics.append([
            epoch + 1,
            round(loss, 4),
            round(accuracy, 2)
        ])

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] - "
            f"Loss: {loss:.4f} - Accuracy: {accuracy:.2f}%"
        )

    save_model(model)
    save_training_metrics(training_metrics)

    print("\nTraining completed")


if __name__ == "__main__":
    main()