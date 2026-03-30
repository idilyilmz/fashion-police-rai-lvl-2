from __future__ import annotations

import argparse
from collections import Counter
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model.utils.person_extraction import (
    detect_people_with_yolo,
    extract_person_samples,
    filter_detections_by_overlap,
    persist_person_samples,
)

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "person_extraction.yaml"


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "y", "on"}:
            return True
        if normalized in {"false", "0", "no", "n", "off"}:
            return False
    return bool(value)


def _load_config(config_path: Path) -> dict[str, Any]:
    """Load extraction settings from a YAML file."""

    if not config_path.exists():
        raise FileNotFoundError(
            f"Config not found: {config_path}. Create it or pass --config <path>."
        )

    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError("Config file must contain a top-level mapping/dictionary.")

    return data


def _resolve_settings(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, Any]:
    """Resolve effective settings from defaults, config, and CLI overrides."""

    def pick(key: str, cli_value: Any, default: Any) -> Any:
        if cli_value is not None:
            return cli_value
        if key in config:
            return config[key]
        return default

    image_value = pick("image", args.image, None)
    if image_value is None:
        raise ValueError("Missing input image. Set 'image' in config or pass it via CLI.")

    image_path = Path(image_value)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    output_dir = Path(pick("output_dir", args.output_dir, "outputs/person_crops"))

    metadata_file_value = pick("metadata_file", args.metadata_file, None)
    metadata_file = Path(metadata_file_value) if metadata_file_value is not None else None

    debug_image_value = pick("debug_image_path", args.debug_image_path, None)
    debug_image_path = Path(debug_image_value) if debug_image_value is not None else None

    return {
        "image": image_path,
        "model": str(pick("model", args.model, "yolo11n.pt")),
        "conf": float(pick("conf", args.conf, 0.25)),
        "device": pick("device", args.device, None),
        "use_tracking": _as_bool(pick("use_tracking", args.use_tracking, True)),
        "tracker_config": str(pick("tracker_config", args.tracker_config, "bytetrack.yaml")),
        "output_dir": output_dir,
        "overlap_iou_threshold": float(
            pick("overlap_iou_threshold", args.overlap_iou_threshold, 0.3)
        ),
        "sample_cooldown_seconds": float(
            pick("sample_cooldown_seconds", args.sample_cooldown_seconds, 0.0)
        ),
        "metadata_file": metadata_file,
        "debug_image_path": debug_image_path,
        "source": str(pick("source", None, "config")),
    }


def _detection_key(detection: dict[str, object]) -> tuple[tuple[int, int, int, int], int | None]:
    bbox = tuple(int(v) for v in detection["bbox"])
    tracking_id = detection.get("tracking_id")
    return bbox, None if tracking_id is None else int(tracking_id)


def _save_debug_image(
    image: Image.Image,
    detections: list[dict[str, object]],
    filtered_detections: list[dict[str, object]],
    output_path: Path,
) -> None:
    """Save original image with bbox overlays for quick debugging.

    Green boxes are kept after overlap filtering, red boxes are rejected.
    """

    keep_counts = Counter(_detection_key(d) for d in filtered_detections)
    draw = ImageDraw.Draw(image)

    for idx, detection in enumerate(detections, start=1):
        bbox, tracking_id = _detection_key(detection)
        x1, y1, x2, y2 = bbox

        key = (bbox, tracking_id)
        is_kept = keep_counts[key] > 0
        if is_kept:
            keep_counts[key] -= 1

        color = "lime" if is_kept else "red"
        label = f"#{idx} {'KEEP' if is_kept else 'REJECT'}"

        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
        text_x = max(0, x1 + 2)
        text_y = max(0, y1 - 14)
        draw.text((text_x, text_y), label, fill=color)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run YOLO person extraction using config.yaml (and optional CLI overrides)."
    )
    parser.add_argument(
        "image",
        nargs="?",
        default=None,
        help="Optional image path override. If omitted, value is read from config.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=(
            "Path to YAML config file "
            f"(default: {DEFAULT_CONFIG_PATH.as_posix()})"
        ),
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional override for YOLO model name/path.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Optional override for detection confidence threshold.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional override for device, for example cpu or cuda:0.",
    )
    parser.add_argument(
        "--use-tracking",
        dest="use_tracking",
        action="store_true",
        default=None,
        help="Enable YOLO tracking mode to request tracking ids.",
    )
    parser.add_argument(
        "--no-use-tracking",
        dest="use_tracking",
        action="store_false",
        help="Disable YOLO tracking mode and use plain detection.",
    )
    parser.add_argument(
        "--tracker-config",
        default=None,
        help="Optional override for YOLO tracker config (for example bytetrack.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional override for output crop directory.",
    )
    parser.add_argument(
        "--overlap-iou-threshold",
        type=float,
        default=None,
        help="Optional override for max IoU overlap before crop rejection.",
    )
    parser.add_argument(
        "--metadata-file",
        type=Path,
        default=None,
        help="Optional override for metadata JSONL path.",
    )
    parser.add_argument(
        "--sample-cooldown-seconds",
        type=float,
        default=None,
        help="Optional override for per-tracking-id sample cooldown in seconds.",
    )
    parser.add_argument(
        "--debug-image-path",
        type=Path,
        default=None,
        help="Optional override for annotated debug image path.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        config = _load_config(args.config)
        settings = _resolve_settings(args, config)
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc))
        return 1

    timestamp = datetime.now(timezone.utc).isoformat()

    image_path: Path = settings["image"]
    model_name: str = settings["model"]
    confidence: float = settings["conf"]
    device: str | None = settings["device"]
    use_tracking: bool = settings["use_tracking"]
    tracker_config: str = settings["tracker_config"]
    output_dir: Path = settings["output_dir"]
    overlap_iou_threshold: float = settings["overlap_iou_threshold"]
    sample_cooldown_seconds: float = settings["sample_cooldown_seconds"]
    metadata_file: Path | None = settings["metadata_file"]
    debug_image_path: Path | None = settings["debug_image_path"]
    source: str = settings["source"]

    image = Image.open(image_path).convert("RGB")
    frame = np.asarray(image)

    detections = detect_people_with_yolo(
        frame=frame,
        model_name=model_name,
        confidence=confidence,
        device=device,
        use_tracking=use_tracking,
        tracker_config=tracker_config,
    )

    filtered_detections, overlap_reports = filter_detections_by_overlap(
        detections=detections,
        frame_shape=frame.shape,
        iou_threshold=overlap_iou_threshold,
    )

    if debug_image_path is None:
        debug_image_path = output_dir / f"{image_path.stem}_bboxes.png"

    _save_debug_image(
        image=image.copy(),
        detections=detections,
        filtered_detections=filtered_detections,
        output_path=debug_image_path,
    )

    samples = extract_person_samples(
        frame=frame,
        detections=filtered_detections,
        metadata={
            "source": source,
            "image_path": str(image_path),
            "timestamp": timestamp,
        },
    )

    rejected_count = len(detections) - len(filtered_detections)
    print(f"Raw detections: {len(detections)}")
    print(f"Config file: {args.config}")
    print(f"Input image: {image_path}")
    print(f"Use tracking: {use_tracking}")
    if use_tracking:
        print(f"Tracker config: {tracker_config}")
    print(f"Overlap IoU threshold: {overlap_iou_threshold:.2f}")
    print(f"Per-person cooldown (seconds): {sample_cooldown_seconds:.2f}")
    print(f"Rejected due to overlap/crossing: {rejected_count}")
    if overlap_reports:
        print("Overlaps found (pair -> IoU, crossing):")
        for report in overlap_reports:
            pair = report["pair"]
            iou = report["iou"]
            crossing = report["crossing"]
            print(f"- {pair[0]}-{pair[1]} -> {iou:.3f}, crossing={crossing}")
    else:
        print("Overlaps found: none")

    print(f"Detected persons after overlap filter: {len(samples)}")
    for idx, sample in enumerate(samples, start=1):
        h, w = sample.cropped_image.shape[:2]
        print(
            f"[{idx}] bbox={sample.bounding_box} tracking_id={sample.tracking_id} crop_shape=({h}, {w})"
        )

    records, metadata_file = persist_person_samples(
        samples=samples,
        output_dir=output_dir,
        image_stem=image_path.stem,
        default_source=source,
        metadata_path=metadata_file,
        default_timestamp=timestamp,
        sample_cooldown_seconds=sample_cooldown_seconds,
    )

    print(f"Saved crops: {len(records)} -> {output_dir}")
    print(f"Metadata file: {metadata_file}")
    print(f"Debug image: {debug_image_path}")
    for record in records:
        print(f"- {record['sample_id']} | {record['sample_path']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
