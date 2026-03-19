import torch


def pixel_accuracy(preds: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Compute pixel accuracy for segmentation.

    preds: [B, H, W]
    targets: [B, H, W]
    """

    correct = (preds == targets).sum().item()
    total = targets.numel()

    return correct / total


def intersection_and_union(preds: torch.Tensor, targets: torch.Tensor, num_classes: int):
    """
    Compute intersection and union for each class.
    """

    intersection = torch.zeros(num_classes)
    union = torch.zeros(num_classes)

    for cls in range(num_classes):

        pred_cls = preds == cls
        target_cls = targets == cls

        inter = torch.logical_and(pred_cls, target_cls).sum().item()
        uni = torch.logical_or(pred_cls, target_cls).sum().item()

        intersection[cls] = inter
        union[cls] = uni

    return intersection, union


def mean_iou(preds: torch.Tensor, targets: torch.Tensor, num_classes: int):
    """
    Compute mean IoU for segmentation predictions.
    """

    intersection, union = intersection_and_union(preds, targets, num_classes)

    iou = intersection / (union + 1e-6)

    miou = torch.mean(iou).item()

    return miou, iou