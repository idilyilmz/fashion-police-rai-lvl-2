from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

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
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/person_crops"),
        help="Directory where person crops are written (default: outputs/person_crops)",
    )
    return parser.parse_args()


def save_person_crops(samples: list, image_path: Path, output_dir: Path) -> list[Path]:
    """Save each detected person crop as an individual image file."""

    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    for idx, sample in enumerate(samples, start=1):
        crop = sample.cropped_image
        if crop.size == 0:
            continue

        x1, y1, x2, y2 = sample.bounding_box
        output_path = output_dir / f"{image_path.stem}_person_{idx:03d}_{x1}_{y1}_{x2}_{y2}.png"
        Image.fromarray(crop).save(output_path)
        saved_paths.append(output_path)

    return saved_paths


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

    saved_paths = save_person_crops(samples, args.image, args.output_dir)
    print(f"Saved crops: {len(saved_paths)} -> {args.output_dir}")
    for saved_path in saved_paths:
        print(f"- {saved_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
