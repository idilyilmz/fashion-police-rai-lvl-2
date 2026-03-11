from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

# zodat Python de src map kan vinden
sys.path.append(str(Path(__file__).resolve().parents[1]))

from dataset_validator import validate_dataset


# paden
DATASET_PATH = Path("data/gender_dataset")
MODEL_PATH = Path("models/gender_model.pth")

# instellingen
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


def save_model(model):
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"\nModel opgeslagen in: {MODEL_PATH}")


def load_model(device=None):
    if device is None:
        device = get_device()

    model = create_model()

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Modelbestand niet gevonden: {MODEL_PATH}")

    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()

    return model


def main():
    print("\nDataset validatie gestart...\n")

    validate_dataset(
        dataset_path=str(DATASET_PATH),
        classes=CLASS_NAMES
    )

    print("\nDataset validatie voltooid")
    print("\nTraining gestart...\n")

    device = get_device()
    print(f"Device: {device}")

    dataset, dataloader = load_dataset()

    print(f"Aantal afbeeldingen: {len(dataset)}")
    print(f"Classes gevonden: {dataset.classes}")
    print(f"Class to index: {dataset.class_to_idx}")

    model = create_model().to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(EPOCHS):
        loss, accuracy = train_one_epoch(
            model,
            dataloader,
            criterion,
            optimizer,
            device
        )

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] - "
            f"Loss: {loss:.4f} - Accuracy: {accuracy:.2f}%"
        )

    save_model(model)

    print("\nTraining voltooid")


if __name__ == "__main__":
    main()