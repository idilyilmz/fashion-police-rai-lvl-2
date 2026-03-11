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

## Pixel Distribution Analysis

To understand potential class imbalance in the dataset, the pixel distribution per class was analyzed after remapping the original 59 classes to the simplified 9-class taxonomy.

The analysis was performed separately for the train, validation and test splits. The resulting distributions are visualized below.

### Train Split

![Train Pixel Distribution](images/train_pixel_distribution.png)

### Validation Split

![Validation Pixel Distribution](images/val_pixel_distribution.png)

### Test Split

![Test Pixel Distribution](images/test_pixel_distribution.png)

### Observations

The three splits show nearly identical pixel distributions, indicating that the dataset splitting process preserves the overall class distribution and does not introduce distribution shift between training and evaluation data.

A strong pixel-level class imbalance is visible:

- The **background class dominates the dataset (~76–77% of all pixels)**.
- **Upper body clothing (~6–7%)** is the most common clothing category.
- **Lower body (~5%) and full body (~3–4%)** are moderately represented.
- **Shoes (~1%) and accessories (~2%) are strongly underrepresented**.
- **Skin (~3%) and hair (~1–2%)** appear regularly but still form a small portion of the total pixel count.
- The **other class contains almost no pixels**, indicating that most original classes are successfully mapped to the defined taxonomy.

### Implications for Training

The strong class imbalance may negatively affect segmentation performance:

- The model may learn to predict **background too frequently**, since it dominates the loss.
- Small or rare classes such as **shoes and accessories** may receive insufficient training signal.

Possible mitigation strategies include:

- class-weighted loss functions
- focal loss
- targeted data augmentation
- oversampling images containing rare classes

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

## Training Pipeline

### 1. Training Pipeline Overview

The training pipeline is implemented in `src/training/train.py` and orchestrates the full lifecycle of a segmentation experiment:

1. Load hyperparameters from `src/training/params.yaml`.
2. Ensure dataset split files exist (or generate them deterministically if missing).
3. Build train/validation datasets and PyTorch `DataLoader` instances.
4. Initialize the segmentation model, optimizer, loss, and AMP scaler.
5. Train for `epochs` iterations, validating after each epoch.
6. Save best and final checkpoints.
7. Persist run-level artifacts and append a global run summary for comparison.

This flow keeps model training, evaluation, and experiment bookkeeping in a single reproducible process.

### 2. Model Architecture (DeepLabV3 + ResNet50)

Model creation is defined in `src/training/model.py` using torchvision's DeepLabV3 with a ResNet50 backbone:

- Base model: `deeplabv3_resnet50(weights="DEFAULT")`
- Task head adaptation: the final classifier convolution is replaced to output `num_classes` channels
- Current label space: 9 semantic classes

This architecture combines a strong pretrained encoder with a segmentation decoder that is adapted to the project's class taxonomy.

### 3. Hyperparameter Configuration (`params.yaml`)

Hyperparameters are configured in `src/training/params.yaml` and loaded at runtime through `src/training/config.py`.

Typical fields include:

```yaml
learning_rate: 0.0001
batch_size: 16
num_workers: 4
epochs: 1
optimizer: adam
image_size: 256
num_classes: 9
```

Using a YAML config allows controlled experimentation without changing code.

### 4. GPU Optimizations (mixed precision, channels_last, GPU resizing)

The training script applies several GPU-focused optimizations:

- Mixed precision training with `torch.autocast("cuda", ...)`.
- Gradient scaling with `torch.cuda.amp.GradScaler` for numerical stability.
- `channels_last` memory format for model/input tensors to improve throughput on compatible GPUs.
- On-device resizing (`F.interpolate`) for images and masks:
  - bilinear interpolation for input images
  - nearest-neighbor interpolation for segmentation masks to preserve class IDs

These optimizations reduce memory usage and improve training speed while preserving segmentation label integrity.

### 5. Experiment Tracking System

Each training execution automatically creates a new run directory under `experiments/`:

```text
experiments/
  run_001/
  run_002/
  ...
```

Run IDs are assigned by scanning existing `run_XXX` directories and incrementing the highest index. For each run, the following artifacts are stored:

- `config.yaml`: exact hyperparameters used in that run
- `metrics.json`: summarized training results
- `best_model.pth`: checkpoint with the lowest validation loss
- `last_model.pth`: final checkpoint after the last epoch

This structure ensures every run is self-contained and auditable.

### 6. Metrics Logging and Run Comparison

At the end of training, the pipeline writes run-level metrics and appends the same summary to a global CSV:

- Per-run file: `experiments/run_XXX/metrics.json`
- Global table: `experiments/results.csv`

Tracked fields include:

- `run_id`
- `learning_rate`
- `batch_size`
- `optimizer`
- `epochs`
- `image_size`
- `best_val_loss`
- `final_val_acc`
- `total_training_time`

`results.csv` provides a compact experiment ledger that can be filtered/sorted for hyperparameter comparison.

### 7. Running the Training Script

Run training from the project root:

```bash
python src/training/train.py
```

Expected behavior:

1. Load `params.yaml`.
2. Prepare splits/dataloaders.
3. Train and validate.
4. Save checkpoints and experiment artifacts.
5. Append the run row to `experiments/results.csv`.

### 8. Reproducibility of Experiments

The project enforces reproducibility through configuration and artifact capture:

- Dataset split generation is deterministic when using the same seed.
- The exact runtime configuration is snapshotted as `config.yaml` in each run directory.
- Model checkpoints and scalar metrics are stored per run.
- A cumulative CSV history enables consistent cross-run analysis.

To reproduce a previous run, reuse the corresponding `experiments/run_XXX/config.yaml` values and execute the training script on the same dataset version.
