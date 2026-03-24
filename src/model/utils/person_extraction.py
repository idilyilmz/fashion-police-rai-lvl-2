from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

BoundingBox = tuple[int, int, int, int]


@dataclass(slots=True)
class PersonSample:
    """Container for a single extracted person crop.

    Attributes:
        cropped_image: Cropped region from the input frame.
        bounding_box: Bounding box in (x1, y1, x2, y2) format.
        tracking_id: Optional tracking identifier for future multi-frame pipelines.
        metadata: Arbitrary metadata attached to this sample (for example timestamp/source).
    """

    cropped_image: np.ndarray
    bounding_box: BoundingBox
    tracking_id: int | None = None
    metadata: dict[str, Any] | None = None


def _parse_detection(detection: Any) -> tuple[BoundingBox, int | None]:
    """Parse a detection into a bounding box and optional tracking id.

    Supported detection formats:
    - Mapping with a "bbox" entry (and optional "tracking_id")
    - Direct bbox tuple/list in (x1, y1, x2, y2) format
    """

    if isinstance(detection, dict):
        bbox = detection.get("bbox")
        tracking_id = detection.get("tracking_id")
    else:
        bbox = detection
        tracking_id = None

    if bbox is None or len(bbox) != 4:
        raise ValueError("Each detection must provide a 4-value bounding box (x1, y1, x2, y2).")

    x1, y1, x2, y2 = (int(v) for v in bbox)
    return (x1, y1, x2, y2), tracking_id


def _clip_bbox_to_frame(bbox: BoundingBox, frame_shape: tuple[int, ...]) -> BoundingBox:
    """Clamp bbox coordinates so slicing stays inside the frame."""

    height, width = frame_shape[:2]
    x1, y1, x2, y2 = bbox

    x1 = max(0, min(x1, width))
    x2 = max(0, min(x2, width))
    y1 = max(0, min(y1, height))
    y2 = max(0, min(y2, height))

    return x1, y1, x2, y2


def extract_person_samples(
    frame: np.ndarray,
    detections: list[Any],
    metadata: dict[str, Any] | None = None,
) -> list[PersonSample]:
    """Extract person crops from a frame using detection bounding boxes.

    Args:
        frame: Input image/frame as a numpy array.
        detections: Detection objects containing at least a bbox in (x1, y1, x2, y2).
            A detection can be either:
            - A dict with key "bbox" and optional key "tracking_id"
            - A direct 4-value tuple/list bbox
        metadata: Optional metadata dictionary copied into each produced sample.

    Returns:
        A list of PersonSample objects, one for each input detection.
    """

    samples: list[PersonSample] = []
    base_metadata = dict(metadata or {})

    for detection in detections:
        bbox, tracking_id = _parse_detection(detection)
        x1, y1, x2, y2 = _clip_bbox_to_frame(bbox, frame.shape)
        cropped_image = frame[y1:y2, x1:x2]

        samples.append(
            PersonSample(
                cropped_image=cropped_image,
                bounding_box=(x1, y1, x2, y2),
                tracking_id=tracking_id,
                metadata=dict(base_metadata),
            )
        )

    return samples
