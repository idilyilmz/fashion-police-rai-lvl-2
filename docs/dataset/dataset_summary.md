# Dataset Summary Export

## Purpose
- Automatically generates a short summary of the dataset after processing
- Provides quick insight into the pipeline performance and output

## Functionality
- Counts the total number of input images
- Tracks how many images were successfully processed
- Registers how many images failed
- Counts the number of detected faces
- Counts the number of segmentation outputs (persons/clothing)
- Tracks the total number of errors

## Output
- Exports the summary to:
  - JSON (for readability and debugging)
  - CSV (for analysis or Excel)
- Stored in:
  - `reports/dataset_summary/`
- Filenames include a timestamp

## Key Metrics
- `total_images`
- `processed_images`
- `failed_images`
- `faces_detected`
- `total_segments`
- `error_count`

## Usage
- Automatically executed after dataset processing
- No manual input required
- Results are directly available in the reports folder

## Why this is important
- Provides quick insight into whether the pipeline is working correctly
- Helps identify issues in data or processing
- Supports evaluation and debugging of the model