from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from typing import Any
from datetime import datetime, timezone

import numpy as np
from PIL import Image
from src.model.utils.bbox_validation import compute_iou, is_valid_single_person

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
    use_tracking: bool = True,
    tracker_config: str = "bytetrack.yaml",
) -> list[dict[str, Any]]:
    """Run YOLO person detection on a frame.

    Args:
        frame: Input frame as RGB numpy array.
        model_name: YOLO model name or path (for example "yolo11n.pt").
        confidence: Confidence threshold for detections.
        device: Optional device override (for example "cpu" or "cuda:0").
        use_tracking: When True, run YOLO in tracking mode to populate
            per-person tracking ids across frames.
        tracker_config: Tracker config name/path used by YOLO tracking.

    Returns:
        A list of detection dictionaries with keys:
        - "bbox": (x1, y1, x2, y2)
        - "tracking_id": optional integer id (None when unavailable)
    """

    model = _get_yolo_model(model_name)
    if use_tracking:
        predictions = model.track(
            source=frame,
            conf=confidence,
            classes=[0],  # COCO class 0 = person
            device=device,
            verbose=False,
            persist=True,
            tracker=tracker_config,
        )
    else:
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
    overlap_iou_threshold: float = 0.3,
    use_tracking: bool = True,
    tracker_config: str = "bytetrack.yaml",
) -> list[PersonSample]:
    """Detect persons with YOLO and return person samples.

    Args:
        frame: Input image/frame as a numpy array.
        metadata: Optional metadata dictionary copied into each produced sample.
        model_name: YOLO model name or local checkpoint path.
        confidence: Confidence threshold for person detections.
        device: Optional device override (for example "cpu" or "cuda:0").
        overlap_iou_threshold: Maximum allowed IoU overlap with another
            detection for a crop to be kept.
        use_tracking: When True, use YOLO tracking mode to request
            tracking ids for detections.
        tracker_config: Tracker config name/path used when tracking is enabled.

    Returns:
        A list of PersonSample objects for detected people.
    """

    detections = detect_people_with_yolo(
        frame=frame,
        model_name=model_name,
        confidence=confidence,
        device=device,
        use_tracking=use_tracking,
        tracker_config=tracker_config,
    )

    filtered_detections, _ = filter_detections_by_overlap(
        detections=detections,
        frame_shape=frame.shape,
        iou_threshold=overlap_iou_threshold,
    )

    return extract_person_samples(
        frame=frame,
        detections=filtered_detections,
        metadata=metadata,
    )


def filter_detections_by_overlap(
    detections: list[Any],
    frame_shape: tuple[int, ...],
    iou_threshold: float = 0.3,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Filter detections that overlap too much and report overlap diagnostics.

    Args:
        detections: Raw detections with bbox/tracking_id or direct bbox tuples.
        frame_shape: Frame shape used to clip boxes to valid image boundaries.
        iou_threshold: Maximum IoU before a detection is considered crossing.

    Returns:
        Tuple containing:
        - filtered detection dicts in {"bbox", "tracking_id"} format
        - overlap reports for each pair with IoU > 0 containing keys:
          "pair", "iou", and "crossing"
    """

    parsed_detections: list[tuple[BoundingBox, int | None]] = []
    for detection in detections:
        bbox, tracking_id = _parse_detection(detection)
        clipped_bbox = _clip_bbox_to_frame(bbox, frame_shape)
        parsed_detections.append((clipped_bbox, tracking_id))

    all_bboxes = [bbox for bbox, _ in parsed_detections]

    overlap_reports: list[dict[str, Any]] = []
    for i, bbox_a in enumerate(all_bboxes):
        for j in range(i + 1, len(all_bboxes)):
            bbox_b = all_bboxes[j]
            iou = compute_iou(bbox_a, bbox_b)
            if iou <= 0:
                continue
            overlap_reports.append(
                {
                    "pair": (i, j),
                    "iou": iou,
                    "crossing": iou > iou_threshold,
                }
            )

    filtered_detections: list[dict[str, Any]] = []
    for bbox, tracking_id in parsed_detections:
        if is_valid_single_person(
            bbox=bbox,
            all_bboxes=all_bboxes,
            iou_threshold=iou_threshold,
        ):
            filtered_detections.append({"bbox": bbox, "tracking_id": tracking_id})

    return filtered_detections, overlap_reports


def extract_person_samples_from_image_path(
    image_path: str | Path,
    metadata: dict[str, Any] | None = None,
    model_name: str = "yolo11n.pt",
    confidence: float = 0.25,
    device: str | None = None,
    overlap_iou_threshold: float = 0.3,
    use_tracking: bool = True,
    tracker_config: str = "bytetrack.yaml",
) -> list[PersonSample]:
    """Load an image from disk and extract person samples with YOLO.

    Args:
        image_path: Path to the input image.
        metadata: Optional metadata dictionary copied into each produced sample.
        model_name: YOLO model name or local checkpoint path.
        confidence: Confidence threshold for person detections.
        device: Optional device override (for example "cpu" or "cuda:0").
        overlap_iou_threshold: Maximum allowed IoU overlap with another
            detection for a crop to be kept.
        use_tracking: When True, use YOLO tracking mode to request
            tracking ids for detections.
        tracker_config: Tracker config name/path used when tracking is enabled.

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
        overlap_iou_threshold=overlap_iou_threshold,
        use_tracking=use_tracking,
        tracker_config=tracker_config,
    )


def _build_sample_id(
    image_stem: str,
    index: int,
    bounding_box: BoundingBox,
    tracking_id: int | None,
    source: str,
) -> str:
    """Build a deterministic sample id for reproducible dataset generation."""

    payload = f"{image_stem}|{index}|{bounding_box}|{tracking_id}|{source}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def _parse_iso8601_timestamp(value: str) -> datetime | None:
    """Parse an ISO-8601 timestamp value into an aware UTC datetime."""

    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)

    return parsed.astimezone(timezone.utc)


def _load_last_saved_timestamps(
    metadata_file: Path,
) -> dict[int, datetime]:
    """Load the latest saved timestamp per tracking id from metadata JSONL."""

    if not metadata_file.exists():
        return {}

    last_seen: dict[int, datetime] = {}
    with metadata_file.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue

            try:
                record = json.loads(raw)
            except json.JSONDecodeError:
                continue

            tracking_id_raw = record.get("tracking_id")
            timestamp_raw = record.get("timestamp")
            if tracking_id_raw is None or not isinstance(timestamp_raw, str):
                continue

            try:
                tracking_id = int(tracking_id_raw)
            except (TypeError, ValueError):
                continue

            parsed_timestamp = _parse_iso8601_timestamp(timestamp_raw)
            if parsed_timestamp is None:
                continue

            previous = last_seen.get(tracking_id)
            if previous is None or parsed_timestamp > previous:
                last_seen[tracking_id] = parsed_timestamp

    return last_seen


def persist_person_samples(
    samples: list[PersonSample],
    output_dir: str | Path,
    image_stem: str,
    default_source: str,
    metadata_path: str | Path | None = None,
    default_timestamp: str | None = None,
    sample_cooldown_seconds: float = 0.0,
) -> tuple[list[dict[str, Any]], Path]:
    """Save person crops and write metadata records to a JSONL file.

    Args:
        samples: Person samples that should be saved.
        output_dir: Directory where crop images are written.
        image_stem: Stem of the source image used in output naming.
        default_source: Fallback source value for metadata records.
        metadata_path: Optional custom JSONL metadata file path.
        default_timestamp: Optional fallback timestamp in ISO-8601 format.
        sample_cooldown_seconds: Minimum time between saved samples for the
            same tracking_id. Set to 0 to disable this limiter.

    Returns:
        A tuple with:
        - list of metadata records for saved crops
        - resolved metadata JSONL file path
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if metadata_path is None:
        metadata_file = output_dir / "metadata.jsonl"
    else:
        metadata_file = Path(metadata_path)
        metadata_file.parent.mkdir(parents=True, exist_ok=True)

    if default_timestamp is None:
        default_timestamp = datetime.now(timezone.utc).isoformat()

    records: list[dict[str, Any]] = []
    cooldown_seconds = max(0.0, float(sample_cooldown_seconds))
    last_saved_per_tracking_id = _load_last_saved_timestamps(metadata_file)

    for idx, sample in enumerate(samples, start=1):
        crop = sample.cropped_image
        if crop.size == 0:
            continue

        source = str((sample.metadata or {}).get("source", default_source))
        timestamp = str((sample.metadata or {}).get("timestamp", default_timestamp))
        parsed_timestamp = _parse_iso8601_timestamp(timestamp)

        if (
            cooldown_seconds > 0.0
            and sample.tracking_id is not None
            and parsed_timestamp is not None
        ):
            previous_timestamp = last_saved_per_tracking_id.get(sample.tracking_id)
            if previous_timestamp is not None:
                delta_seconds = (parsed_timestamp - previous_timestamp).total_seconds()
                if delta_seconds < cooldown_seconds:
                    continue

        sample_id = _build_sample_id(
            image_stem=image_stem,
            index=idx,
            bounding_box=sample.bounding_box,
            tracking_id=sample.tracking_id,
            source=source,
        )

        crop_filename = f"{image_stem}_person_{idx:03d}_{sample_id[:12]}.png"
        crop_path = output_dir / crop_filename
        Image.fromarray(crop).save(crop_path)

        record = {
            "sample_id": sample_id,
            "sample_path": str(crop_path.as_posix()),
            "timestamp": timestamp,
            "source": source,
            "tracking_id": sample.tracking_id,
            "bbox": list(sample.bounding_box),
        }
        records.append(record)

        if sample.tracking_id is not None and parsed_timestamp is not None:
            last_saved_per_tracking_id[sample.tracking_id] = parsed_timestamp

    if records:
        with metadata_file.open("a", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=True) + "\n")

    return records, metadata_file
