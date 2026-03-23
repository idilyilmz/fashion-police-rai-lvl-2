from pathlib import Path
import json
import csv
from PIL import Image
import numpy as np
import sys
import os
import argparse
from typing import List, Optional

# Add src to path to import face_blur modules
sys.path.append(str(Path(__file__).parent.parent))
from face_blur.face_recognizer import detect_face_area_and_landmarks


def export_dataset_summary(summary: dict, output_dir: str = "reports"):
    """
    Export dataset summary to JSON and CSV files.
    
    Args:
        summary: Dictionary with processing summary
        output_dir: Directory to save files (relative to project root)
    """
    json_path = Path(output_dir) / "dataset_summary.json"
    csv_path = Path(output_dir) / "dataset_summary.csv"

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


def process_dataset(image_files: List[Path], export_results: bool = True, output_dir: str = "reports"):
    """
    Process a dataset of images: detect faces and create crops.
    
    Args:
        image_files: List of image file paths to process
        export_results: Whether to export summary to JSON/CSV files
        output_dir: Directory to save results (relative to project root)
    
    Returns:
        Dictionary with processing summary
    """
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
            crops_created = process_single_image(image_file, output_dir)
            summary["successful_images"] += 1
            summary["total_crops"] += crops_created

        except Exception as e:
            summary["failed_images"] += 1
            summary["errors"].append(f"{image_file}: {str(e)}")

    if export_results:
        export_dataset_summary(summary, output_dir)
    
    return summary

def process_single_image(image_file: Path, output_dir: str = "reports"):
    """
    Process a single image: detect faces and create crops.
    Returns the number of face crops created.
    """
    try:
        # Load image
        image = Image.open(image_file).convert("RGB")
        image_np = np.array(image)
        
        # Detect faces
        _, face_areas, _ = detect_face_area_and_landmarks(image_np)
        
        crops_created = 0
        
        # Create crops folder if it doesn't exist
        crops_dir = Path(output_dir) / "crops"
        crops_dir.mkdir(parents=True, exist_ok=True)
        
        # Create crop for each detected face
        for i, (left, top, right, bottom) in enumerate(face_areas):
            # Ensure coordinates are within image bounds
            height, width = image_np.shape[:2]
            left = max(0, left)
            top = max(0, top)
            right = min(width, right)
            bottom = min(height, bottom)
            
            # Skip if crop is too small
            if right - left < 50 or bottom - top < 50:
                continue
                
            # Crop the face
            face_crop = image.crop((left, top, right, bottom))
            
            # Save crop
            crop_filename = f"{Path(image_file).stem}_face_{i}.png"
            crop_path = crops_dir / crop_filename
            face_crop.save(crop_path)
            
            crops_created += 1
            
        return crops_created
        
    except Exception as e:
        raise Exception(f"Failed to process {image_file}: {str(e)}")


    except Exception as e:
        raise Exception(f"Failed to process {image_file}: {str(e)}")


def get_image_files_from_directory(directory: str) -> List[Path]:
    """
    Get all image files from a directory recursively.
    
    Args:
        directory: Path to directory containing images
        
    Returns:
        List of image file paths
    """
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}
    directory_path = Path(directory)
    
    if not directory_path.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")
    
    image_files = []
    for ext in image_extensions:
        image_files.extend(directory_path.rglob(f"*{ext}"))
        image_files.extend(directory_path.rglob(f"*{ext.upper()}"))
    
    return sorted(image_files)


def main():
    """
    Command-line interface for dataset processing.
    """
    parser = argparse.ArgumentParser(description="Process image datasets for face detection and cropping")
    parser.add_argument(
        "--input-dir", 
        type=str, 
        default="test_images",
        help="Input directory containing images to process"
    )
    parser.add_argument(
        "--output-dir", 
        type=str, 
        default="reports",
        help="Output directory for results and crops"
    )
    parser.add_argument(
        "--dataset", 
        type=str, 
        choices=["test", "gender_model", "custom"],
        default="test",
        help="Predefined dataset to process"
    )
    parser.add_argument(
        "--no-export", 
        action="store_true",
        help="Don't export summary files"
    )
    parser.add_argument(
        "--verbose", 
        action="store_true",
        help="Print detailed progress information"
    )
    
    args = parser.parse_args()
    
    # Determine input directory based on dataset choice
    if args.dataset == "gender_model":
        # Process both Male and Female directories
        base_dir = Path("dataset/gender_model")
        male_images = get_image_files_from_directory(base_dir / "Male")
        female_images = get_image_files_from_directory(base_dir / "Female")
        image_files = male_images + female_images
        if args.verbose:
            print(f"Processing gender model dataset: {len(male_images)} male, {len(female_images)} female images")
    elif args.dataset == "test":
        image_files = get_image_files_from_directory(args.input_dir)
        if args.verbose:
            print(f"Processing test images from {args.input_dir}: {len(image_files)} images")
    else:
        image_files = get_image_files_from_directory(args.input_dir)
        if args.verbose:
            print(f"Processing custom dataset from {args.input_dir}: {len(image_files)} images")
    
    if not image_files:
        print(f"No image files found in {args.input_dir}")
        return
    
    # Process the dataset
    if args.verbose:
        print(f"Starting processing of {len(image_files)} images...")
    
    summary = process_dataset(
        image_files=image_files,
        export_results=not args.no_export,
        output_dir=args.output_dir
    )
    
    # Print results
    print("\nProcessing complete!")
    print(f"Total images: {summary['total_images']}")
    print(f"Successful: {summary['successful_images']}")
    print(f"Failed: {summary['failed_images']}")
    print(f"Total crops created: {summary['total_crops']}")
    
    if summary['errors']:
        print(f"\nErrors ({len(summary['errors'])}):")
        for error in summary['errors'][:5]:  # Show first 5 errors
            print(f"  - {error}")
        if len(summary['errors']) > 5:
            print(f"  ... and {len(summary['errors']) - 5} more errors")
    
    if not args.no_export:
        print(f"\nResults saved to {args.output_dir}/")


if __name__ == "__main__":
    main()