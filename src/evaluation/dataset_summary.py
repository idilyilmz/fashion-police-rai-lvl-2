from pathlib import Path
import json
import csv


def export_dataset_summary(summary, json_path="reports/dataset_summary.json", csv_path="reports/dataset_summary.csv"):
    json_path = Path(json_path)
    csv_path = Path(csv_path)

    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    # Export JSON
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    # Export CSV
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerow(["total_images", summary["total_images"]])
        writer.writerow(["successful_images", summary["successful_images"]])
        writer.writerow(["failed_images", summary["failed_images"]])
        writer.writerow(["total_crops", summary["total_crops"]])
        writer.writerow(["error_count", len(summary["errors"])])


def process_dataset(image_files):
    summary = {
        "total_images": 0,
        "successful_images": 0,
        "failed_images": 0,
        "total_crops": 0,
        "errors": []
    }

    for image_file in image_files:
        summary["total_images"] += 1

        try:
            # voorbeeld van verwerking
            crops_created = process_single_image(image_file)

            summary["successful_images"] += 1
            summary["total_crops"] += crops_created

        except Exception as e:
            summary["failed_images"] += 1
            summary["errors"].append(f"{image_file}: {str(e)}")

    export_dataset_summary(summary)
    return summary

def process_single_image(image_file):
    # hier komt je eigen logica
    # return aantal gemaakte crops
    return 3