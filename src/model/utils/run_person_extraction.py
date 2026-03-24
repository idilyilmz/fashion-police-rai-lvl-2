from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model.utils.person_extraction import (
    extract_person_samples_from_image_path,
    persist_person_samples,
)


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
        "--metadata-file",
        type=Path,
        default=None,
        help="Optional JSONL path for metadata records (default: <output-dir>/metadata.jsonl)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not args.image.exists():
        print(f"Image not found: {args.image}")
        return 1

    timestamp = datetime.now(timezone.utc).isoformat()

    samples = extract_person_samples_from_image_path(
        image_path=args.image,
        metadata={
            "source": "cli",
            "image_path": str(args.image),
            "timestamp": timestamp,
        },
        model_name=args.model,
        confidence=args.conf,
        device=args.device,
    )

    print(f"Detected persons: {len(samples)}")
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
    for record in records:
        print(f"- {record['sample_id']} | {record['sample_path']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
