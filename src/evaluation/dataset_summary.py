from pathlib import Path
import json
import csv
import argparse
from datetime import datetime
from typing import List


def find_images(directory: str) -> List[Path]:
    """Get supported image files recursively from directory."""
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Input directory not found: {directory}")

    files = []
    for ext in exts:
        files.extend(root.rglob(f"*{ext}"))
        files.extend(root.rglob(f"*{ext.upper()}"))

    return sorted(set(files))


def _base_crop_name(crop_stem: str) -> str:
    """Infer original image stem from crop naming patterns."""
    # common pattern: <image_stem>_face_<n>
    if crop_stem.endswith("_face_0") or crop_stem.endswith("_face_1"):
        return crop_stem.rsplit("_face_", 1)[0]
    if "_face_" in crop_stem:
        return crop_stem.split("_face_", 1)[0]
    return crop_stem


def compute_summary(image_files: List[Path], crop_files: List[Path]) -> dict:
    """Compute dataset summary counts based on existing crops."""
    image_names = {img.stem for img in image_files}
    crop_stems = {crop.stem for crop in crop_files}

    # First try direct mapping by prefix matching (dataset pipeline naming style)
    matched_images = 0
    for image_name in image_names:
        if any(crop_stem.startswith(image_name) for crop_stem in crop_stems):
            matched_images += 1

    # If no direct matches, try normalized crop base name mapping
    if matched_images == 0 and crop_files:
        crop_bases = {_base_crop_name(crop_stem) for crop_stem in crop_stems}
        matched_images = sum(1 for image_name in image_names if image_name in crop_bases)

    failed_images = len(image_files) - matched_images

    # In case of 0 matches with a non-empty crop folder, we make errors advisory
    if matched_images == 0 and crop_files:
        errors = [
            f"No crop mapping for image (check naming): {img}"
            for img in image_files
        ]
    else:
        errors = [
            str(img)
            for img in image_files
            if not any(crop_stem.startswith(img.stem) for crop_stem in crop_stems)
        ]

    return {
        "total_images": len(image_files),
        "processed_images": matched_images,
        "failed_images": failed_images,
        "faces_detected": len(crop_files),
        "total_segments": len(crop_files),  # Assuming segments = crops
        "error_count": len(errors),
        "errors": errors,  # Keep for detailed output if needed
    }


OUTPUT_DIR = "reports/dataset_summary"


def export_dataset_summary(summary: dict, output_dir: str = OUTPUT_DIR) -> None:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"dataset_summary_{timestamp}.json"
    csv_path = out_dir / f"dataset_summary_{timestamp}.csv"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerow(["total_images", summary["total_images"]])
        writer.writerow(["processed_images", summary["processed_images"]])
        writer.writerow(["failed_images", summary["failed_images"]])
        writer.writerow(["faces_detected", summary["faces_detected"]])
        writer.writerow(["total_segments", summary["total_segments"]])
        writer.writerow(["error_count", summary["error_count"]])


def main() -> None:
    parser = argparse.ArgumentParser(description="Dataset summary from existing face crop outputs")
    parser.add_argument("--input-dir", type=str, default="test_images", help="Folder with original images")
    parser.add_argument("--crops-dir", type=str, default="reports/crops", help="Folder with face crop files")

    args = parser.parse_args()

    image_files = find_images(args.input_dir)
    crop_files = find_images(args.crops_dir)

    summary = compute_summary(image_files, crop_files)
    export_dataset_summary(summary)

    # Compact terminal output and no variable output path print
    print("Dataset summary generated in fixed folder: reports/dataset_summary")
    print(f"  total_images: {summary['total_images']}")
    print(f"  processed_images: {summary['processed_images']}")
    print(f"  failed_images: {summary['failed_images']}")
    print(f"  faces_detected: {summary['faces_detected']}")
    print(f"  total_segments: {summary['total_segments']}")
    print(f"  error_count: {summary['error_count']}")

    if summary['error_count'] > 0:
        print("Missing crops for images:")
        for item in summary['errors']:
            print(f" - {item}")


if __name__ == "__main__":
    main()


