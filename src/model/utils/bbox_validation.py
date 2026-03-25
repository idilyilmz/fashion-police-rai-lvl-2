from __future__ import annotations

from typing import Iterable, Sequence

BoundingBox = tuple[float, float, float, float]


def compute_iou(boxA: Sequence[float], boxB: Sequence[float]) -> float:
    """Compute Intersection over Union (IoU) for two bounding boxes.

    Boxes must be in ``(x1, y1, x2, y2)`` format.

    Returns:
        A value in ``[0.0, 1.0]``.
        ``0.0`` is returned for no overlap or invalid/zero-area boxes.
    """
    ax1, ay1, ax2, ay2 = boxA
    bx1, by1, bx2, by2 = boxB

    # Validate area; invalid or degenerate boxes are treated as non-overlapping.
    width_a = ax2 - ax1
    height_a = ay2 - ay1
    width_b = bx2 - bx1
    height_b = by2 - by1
    if width_a <= 0 or height_a <= 0 or width_b <= 0 or height_b <= 0:
        return 0.0

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    if inter_area <= 0:
        return 0.0

    area_a = width_a * height_a
    area_b = width_b * height_b
    union = area_a + area_b - inter_area

    if union <= 0:
        return 0.0

    iou = inter_area / union
    return max(0.0, min(1.0, iou))


def is_valid_single_person(
    bbox: Sequence[float],
    all_bboxes: Iterable[Sequence[float]],
    iou_threshold: float = 0.3,
) -> bool:
    """Validate that ``bbox`` is likely a single-person crop.

    The crop is considered invalid when IoU with any *other* bbox in the same
    frame is greater than ``iou_threshold``.

    Args:
        bbox: Candidate box in ``(x1, y1, x2, y2)`` format.
        all_bboxes: All detections in the frame, including ``bbox``.
        iou_threshold: Maximum allowed overlap with another detection.

    Returns:
        ``True`` when ``bbox`` is accepted as a single-person crop, otherwise
        ``False``.
    """
    for other_bbox in all_bboxes:
        if other_bbox is bbox:
            continue

        if compute_iou(bbox, other_bbox) > iou_threshold:
            return False

    return True
