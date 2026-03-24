from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model.utils.person_extraction import extract_person_samples_from_image_path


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
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not args.image.exists():
        print(f"Image not found: {args.image}")
        return 1

    samples = extract_person_samples_from_image_path(
        image_path=args.image,
        metadata={"source": "cli", "image_path": str(args.image)},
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

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
