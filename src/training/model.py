import torch
import torch.nn as nn
import torchvision.models as models


def get_model(num_classes):

    # Start from ImageNet-pretrained backbone for faster convergence.
    model = models.segmentation.deeplabv3_resnet50(
        weights="DEFAULT"
    )

    # Replace the segmentation head to match our dataset label space.
    model.classifier[4] = nn.Conv2d(
        256,
        num_classes,
        kernel_size=1
    )

    return model