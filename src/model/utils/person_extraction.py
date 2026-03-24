from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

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


@lru_cache(maxsize=2)
def _get_yolo_model(model_name: str):
    """Load and cache a YOLO model by name/path."""

    try:
        from ultralytics import YOLO  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "YOLO integration requires ultralytics. Install it with: pip install ultralytics"
        ) from exc

    return YOLO(model_name)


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


def detect_people_with_yolo(
    frame: np.ndarray,
    model_name: str = "yolo11n.pt",
    confidence: float = 0.25,
    device: str | None = None,
) -> list[dict[str, Any]]:
    """Run YOLO person detection on a frame.

    Args:
        frame: Input frame as RGB numpy array.
        model_name: YOLO model name or path (for example "yolo11n.pt").
        confidence: Confidence threshold for detections.
        device: Optional device override (for example "cpu" or "cuda:0").

    Returns:
        A list of detection dictionaries with keys:
        - "bbox": (x1, y1, x2, y2)
        - "tracking_id": optional integer id (None when unavailable)
    """

    model = _get_yolo_model(model_name)
    predictions = model.predict(
        source=frame,
        conf=confidence,
        classes=[0],  # COCO class 0 = person
        device=device,
        verbose=False,
    )

    if not predictions:
        return []

    result = predictions[0]
    if result.boxes is None or result.boxes.xyxy is None:
        return []

    xyxy = result.boxes.xyxy.detach().cpu().numpy().astype(int)
    tracking_ids = None
    if getattr(result.boxes, "id", None) is not None:
        tracking_ids = result.boxes.id.detach().cpu().numpy().astype(int)

    detections: list[dict[str, Any]] = []
    for idx, (x1, y1, x2, y2) in enumerate(xyxy):
        tracking_id = int(tracking_ids[idx]) if tracking_ids is not None else None
        detections.append(
            {
                "bbox": (int(x1), int(y1), int(x2), int(y2)),
                "tracking_id": tracking_id,
            }
        )

    return detections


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


def extract_person_samples_with_yolo(
    frame: np.ndarray,
    metadata: dict[str, Any] | None = None,
    model_name: str = "yolo11n.pt",
    confidence: float = 0.25,
    device: str | None = None,
) -> list[PersonSample]:
    """Detect persons with YOLO and return person samples.

    Args:
        frame: Input image/frame as a numpy array.
        metadata: Optional metadata dictionary copied into each produced sample.
        model_name: YOLO model name or local checkpoint path.
        confidence: Confidence threshold for person detections.
        device: Optional device override (for example "cpu" or "cuda:0").

    Returns:
        A list of PersonSample objects for detected people.
    """

    detections = detect_people_with_yolo(
        frame=frame,
        model_name=model_name,
        confidence=confidence,
        device=device,
    )
    return extract_person_samples(frame=frame, detections=detections, metadata=metadata)


def extract_person_samples_from_image_path(
    image_path: str | Path,
    metadata: dict[str, Any] | None = None,
    model_name: str = "yolo11n.pt",
    confidence: float = 0.25,
    device: str | None = None,
) -> list[PersonSample]:
    """Load an image from disk and extract person samples with YOLO.

    Args:
        image_path: Path to the input image.
        metadata: Optional metadata dictionary copied into each produced sample.
        model_name: YOLO model name or local checkpoint path.
        confidence: Confidence threshold for person detections.
        device: Optional device override (for example "cpu" or "cuda:0").

    Returns:
        A list of PersonSample objects for detected people in the image.
    """

    image = Image.open(image_path).convert("RGB")
    frame = np.asarray(image)
    return extract_person_samples_with_yolo(
        frame=frame,
        metadata=metadata,
        model_name=model_name,
        confidence=confidence,
        device=device,
    )
