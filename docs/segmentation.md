# Dataset Segmentation & Splitting

## Overview

The segmentation module handles the People Clothing Segmentation dataset, including dataset splitting for reproducible machine learning experiments and mask processing for semantic segmentation.

## Key Components

### 1. Dataset Splitting (`dataset_splitter.py`)

The dataset splitter generates reproducible train/validation/test splits to ensure fair model evaluation and consistent results across multiple runs.

**Features:**
- **Reproducible splits**: Uses fixed random seed (default: 42) to ensure identical splits on each run
- **Configurable ratios**: Default split is 70% train, 15% validation, 15% test
- **Class distribution analysis**: Computes pixel-level class distribution per split to detect imbalances
- **CLI interface**: Run from command line with custom parameters

**How it works:**
1. Reads all PNG images from the dataset
2. Shuffles filenames using a fixed seed
3. Splits into train/val/test based on ratios
4. Saves split filenames to `splits/train.txt`, `splits/val.txt`, `splits/test.txt`
5. Analyzes pixel distribution for each class (after remapping to 9-class format)

**Usage:**
```bash
python src/dataset_splitter.py --seed 42 --train_ratio 0.7 --val_ratio 0.15 --test_ratio 0.15
```

### 2. Dataset Loader (`dataset.py`)

The `PeopleClothingDataset` class loads images and masks from a given split, with automatic class remapping.

**Features:**
- **Split-aware loading**: Reads only images from the specified split file (train/val/test)
- **Class remapping**: Converts original 59-class masks to 9-class format (background, upper_body, lower_body, full_body, shoes, accessories, skin, hair, other)
- **Transform support**: Optional preprocessing pipeline for augmentation
- **Automatic alignment**: Maps image filenames to corresponding mask filenames

**Usage:**
```python
from dataset import PeopleClothingDataset

# Load training data
train_dataset = PeopleClothingDataset("dataset/segmentation", split="train")
image, mask = train_dataset[0]  # Returns (RGB image, remapped mask)

# Load validation/test data
val_dataset = PeopleClothingDataset("dataset/segmentation", split="val")
test_dataset = PeopleClothingDataset("dataset/segmentation", split="test")
```

## Class Remapping

The dataset uses a 9-class taxonomy (from original 59 classes):

| Class ID | Class Name | Description |
|----------|-----------|-------------|
| 0 | background | Non-clothing regions |
| 1 | upper_body | Shirts, tops, jackets etc. |
| 2 | lower_body | Pants, skirts, shorts etc. |
| 3 | full_body | Full-body clothing (dresses, jumpsuits) |
| 4 | shoes | Footwear |
| 5 | accessories | Bags, belts, etc. |
| 6 | skin | Exposed skin regions |
| 7 | hair | Hair regions |
| 8 | other | Unknown/unmapped classes |

## Directory Structure

```
dataset/segmentation/
├── png_images/IMAGES/      # Original RGB images
├── png_masks/MASKS/        # Original 59-class segmentation masks
└── splits/                 # Auto-generated split files
    ├── train.txt          # Training image filenames
    ├── val.txt            # Validation image filenames
    └── test.txt           # Test image filenames
```

## Reproducibility

To ensure reproducible experiments:
1. Always use the same `--seed` value when generating splits
2. Commit split files (`splits/*.txt`) to version control
3. Verify class distributions match between runs

Example output after split generation:
```
Total samples: 1000
Train: 700
Val:   150
Test:  150

Pixel distribution for Train:
  Class 0 (background): 45000000 pixels (55.12%)
  Class 1 (upper_body): 15000000 pixels (18.35%)
  ...
```

## Integration with Training Pipeline

When training, always specify the split:
```python
train_dataset = PeopleClothingDataset("dataset/segmentation", split="train")
val_dataset = PeopleClothingDataset("dataset/segmentation", split="val")

# In training loop
for image, mask in DataLoader(train_dataset):
    # train model
    pass
```
