import torch.nn as nn
import torchvision.models as models


class DeepLabV3(nn.Module):
    """
    DeepLabv3-ResNet50 wrapper that returns a plain tensor from forward()
    instead of the torchvision dict, so the shared run_epoch loop stays generic.
    """

    def __init__(self, num_classes: int, use_aux_classifier: bool = False) -> None:
        super().__init__()
        self._model = models.segmentation.deeplabv3_resnet50(weights=None, weights_backbone=None)
        # Replace the segmentation head to match our label space.
        self._model.classifier[4] = nn.Conv2d(256, num_classes, kernel_size=1)

        # Disable the auxiliary branch by default to lower VRAM usage.
        if not use_aux_classifier:
            self._model.aux_classifier = None

    def forward(self, x):
        return self._model(x)["out"]


def get_model(num_classes: int, use_aux_classifier: bool = False) -> DeepLabV3:
    return DeepLabV3(num_classes, use_aux_classifier=use_aux_classifier)
