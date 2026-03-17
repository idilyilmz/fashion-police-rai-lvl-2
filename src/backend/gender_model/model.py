import torch.nn as nn
import torchvision.models as models


def get_model(num_classes: int) -> nn.Module:
    """ResNet-50 classifier with a replaced head for num_classes outputs."""

    model = models.resnet50(weights="DEFAULT")
    # Replace the final fully-connected layer to match number of study/gender classes.
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
