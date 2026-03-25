from __future__ import annotations

import argparse
from collections import Counter
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model.utils.person_extraction import (
    detect_people_with_yolo,
    extract_person_samples,
    filter_detections_by_overlap,
    persist_person_samples,
)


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
        description="Run YOLO person extraction on a single image."
    )
    parser.add_argument("image", type=Path, help="Path to input image")
    parser.add_argument(
        "--model",
        default="yolo11n.pt",
        help="YOLO model name or local checkpoint path (default: yolo11n.pt)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Detection confidence threshold (default: 0.25)",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional device, for example cpu or cuda:0",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/person_crops"),
        help="Directory where person crops are written (default: outputs/person_crops)",
    )
    parser.add_argument(
        "--overlap-iou-threshold",
        type=float,
        default=0.3,
        help=(
            "Maximum allowed IoU overlap with another person detection "
            "before rejecting a crop (default: 0.3)"
        ),
    )
    parser.add_argument(
        "--metadata-file",
        type=Path,
        default=None,
        help="Optional JSONL path for metadata records (default: <output-dir>/metadata.jsonl)",
    )
    parser.add_argument(
        "--debug-image-path",
        type=Path,
        default=None,
        help=(
            "Optional path for annotated debug image. "
            "Default: <output-dir>/<image-stem>_bboxes.png"
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not args.image.exists():
        print(f"Image not found: {args.image}")
        return 1

    timestamp = datetime.now(timezone.utc).isoformat()

    image = Image.open(args.image).convert("RGB")
    frame = np.asarray(image)

    detections = detect_people_with_yolo(
        frame=frame,
        model_name=args.model,
        confidence=args.conf,
        device=args.device,
    )

    filtered_detections, overlap_reports = filter_detections_by_overlap(
        detections=detections,
        frame_shape=frame.shape,
        iou_threshold=args.overlap_iou_threshold,
    )

    debug_image_path = args.debug_image_path
    if debug_image_path is None:
        debug_image_path = args.output_dir / f"{args.image.stem}_bboxes.png"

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
            "source": "cli",
            "image_path": str(args.image),
            "timestamp": timestamp,
        },
    )

    rejected_count = len(detections) - len(filtered_detections)
    print(f"Raw detections: {len(detections)}")
    print(f"Overlap IoU threshold: {args.overlap_iou_threshold:.2f}")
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
        output_dir=args.output_dir,
        image_stem=args.image.stem,
        default_source="cli",
        metadata_path=args.metadata_file,
        default_timestamp=timestamp,
    )

    print(f"Saved crops: {len(records)} -> {args.output_dir}")
    print(f"Metadata file: {metadata_file}")
    print(f"Debug image: {debug_image_path}")
    for record in records:
        print(f"- {record['sample_id']} | {record['sample_path']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
