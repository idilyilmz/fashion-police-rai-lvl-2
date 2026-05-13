from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import json
import csv
import argparse
from datetime import datetime, timezone
from typing import List


@dataclass
class PipelineRunReport:
    """Aggregated pipeline statistics for one dataset-creation run.

    Attributes:
        run_id:                    Identifier for this run (timestamp-based).
        run_dir:                   Output directory where crops are saved.
        started_at:                ISO-8601 UTC timestamp when the run started.
        total_generated:           Samples that were approved and saved.
        filtered_overlap:          Detections removed because of bounding-box overlap.
        filtered_small:            Detections removed because they were too small.
        filtered_no_id:            Detections removed because they had no tracking ID.
        filtered_waiting_stability: Detections removed while waiting for stable frames.
        filtered_seen:             Detections skipped as already-seen duplicates.
        filtered_not_standing:     Detections removed because the pose was not standing.
    """

    run_id: str
    run_dir: str
    started_at: str
    total_generated: int = field(default=0)
    filtered_overlap: int = field(default=0)
    filtered_small: int = field(default=0)
    filtered_no_id: int = field(default=0)
    filtered_waiting_stability: int = field(default=0)
    filtered_seen: int = field(default=0)
    filtered_not_standing: int = field(default=0)

    @property
    def total_filtered(self) -> int:
        return (
            self.filtered_overlap
            + self.filtered_small
            + self.filtered_no_id
            + self.filtered_waiting_stability
            + self.filtered_seen
            + self.filtered_not_standing
        )


def create_run_report(run_dir: str | Path, run_id: str | None = None) -> PipelineRunReport:
    """Create a new pipeline run report for the given output directory."""
    now = datetime.now(timezone.utc)
    rid = run_id or now.strftime("%Y%m%d_%H%M%S")
    return PipelineRunReport(
        run_id=rid,
        run_dir=str(run_dir),
        started_at=now.isoformat(),
    )


def accumulate_run_stats(
    report: PipelineRunReport,
    *,
    generated: int,
    filtered_overlap: int = 0,
    filtered_small: int = 0,
    filtered_no_id: int = 0,
    filtered_waiting_stability: int = 0,
    filtered_seen: int = 0,
    filtered_not_standing: int = 0,
) -> None:
    """Add one frame's pipeline statistics to the run report.

    Intended to be called once per frame with the counts from
    PersonDatasetSelectionResult:

        accumulate_run_stats(
            report,
            generated=len(saved_records),
            filtered_overlap=result.skipped_overlap_or_other,
            filtered_small=result.skipped_small,
            filtered_no_id=result.skipped_no_id,
            filtered_waiting_stability=result.skipped_wait,
            filtered_seen=result.skipped_seen,
            filtered_not_standing=result.skipped_not_standing,
        )
    """
    report.total_generated += generated
    report.filtered_overlap += filtered_overlap
    report.filtered_small += filtered_small
    report.filtered_no_id += filtered_no_id
    report.filtered_waiting_stability += filtered_waiting_stability
    report.filtered_seen += filtered_seen
    report.filtered_not_standing += filtered_not_standing


def export_pipeline_run_report(
    report: PipelineRunReport,
    output_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    """Save the pipeline run report as JSON and CSV alongside the dataset output.

    Args:
        report:     The run report to save.
        output_dir: Directory to write files into. Defaults to report.run_dir.

    Returns:
        Tuple of (json_path, csv_path).
    """
    save_dir = Path(output_dir) if output_dir is not None else Path(report.run_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    json_path = save_dir / "pipeline_run_report.json"
    csv_path = save_dir / "pipeline_run_report.csv"

    data = {
        "run_id": report.run_id,
        "run_dir": report.run_dir,
        "started_at": report.started_at,
        "total_generated": report.total_generated,
        "total_filtered": report.total_filtered,
        "filtered_breakdown": {
            "overlap": report.filtered_overlap,
            "small_detection": report.filtered_small,
            "no_tracking_id": report.filtered_no_id,
            "waiting_stability": report.filtered_waiting_stability,
            "duplicate_seen": report.filtered_seen,
            "not_standing": report.filtered_not_standing,
        },
    }

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerow(["run_id", report.run_id])
        writer.writerow(["run_dir", report.run_dir])
        writer.writerow(["started_at", report.started_at])
        writer.writerow(["total_generated", report.total_generated])
        writer.writerow(["total_filtered", report.total_filtered])
        writer.writerow(["filtered_overlap", report.filtered_overlap])
        writer.writerow(["filtered_small_detection", report.filtered_small])
        writer.writerow(["filtered_no_tracking_id", report.filtered_no_id])
        writer.writerow(["filtered_waiting_stability", report.filtered_waiting_stability])
        writer.writerow(["filtered_duplicate_seen", report.filtered_seen])
        writer.writerow(["filtered_not_standing", report.filtered_not_standing])

    return json_path, csv_path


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
    if crop_stem.endswith("_face_0") or crop_stem.endswith("_face_1"):
        return crop_stem.rsplit("_face_", 1)[0]
    if "_face_" in crop_stem:
        return crop_stem.split("_face_", 1)[0]
    return crop_stem


def compute_summary(image_files: List[Path], crop_files: List[Path]) -> dict:
    """Compute dataset summary counts based on existing crops."""
    image_names = {img.stem for img in image_files}
    crop_stems = {crop.stem for crop in crop_files}

    # First attempt direct mapping by prefix matching (common naming style)
    matched_images = 0
    for image_name in image_names:
        if any(crop_stem.startswith(image_name) for crop_stem in crop_stems):
            matched_images += 1

    # If no direct matches, attempt to match via normalized base crop name
    if matched_images == 0 and crop_files:
        crop_bases = {_base_crop_name(crop_stem) for crop_stem in crop_stems}
        matched_images = sum(1 for image_name in image_names if image_name in crop_bases)

    failed_images = len(image_files) - matched_images

    # If the crop folder is not empty but no mapping occurs, show helper messages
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

    # Return key metrics in the desired format
    return {
        "total_images": len(image_files),
        "processed_images": matched_images,
        "failed_images": failed_images,
        "faces_detected": len(crop_files),
        "total_segments": len(crop_files),  # Assuming segments = crops for now
        "error_count": len(errors),
        "errors": errors,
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


