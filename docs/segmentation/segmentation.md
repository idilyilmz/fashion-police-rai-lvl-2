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

The training pipeline is implemented in `src/segmentation/train.py` and orchestrates the full lifecycle of a segmentation experiment:

1. Load hyperparameters from `src/segmentation/params.yaml`.
2. Ensure dataset split files exist (or generate them deterministically if missing).
3. Build train/validation datasets and PyTorch `DataLoader` instances.
4. Initialize the segmentation model, optimizer, loss, and AMP scaler.
5. Train for `epochs` iterations, validating after each epoch.
6. Save best and final checkpoints.
7. Persist run-level artifacts and append a global run summary for comparison.

This flow keeps model training, evaluation, and experiment bookkeeping in a single reproducible process.

### 2. Model Architecture (DeepLabV3 + ResNet50)

Model creation is defined in `src/segmentation/model.py` using torchvision's DeepLabV3 with a ResNet50 backbone:

- Base model: `deeplabv3_resnet50(weights="DEFAULT")`
- Task head adaptation: the final classifier convolution is replaced to output `num_classes` channels
- Current label space: 9 semantic classes

This architecture combines a strong pretrained encoder with a segmentation decoder that is adapted to the project's class taxonomy.

### 3. Hyperparameter Configuration (`params.yaml`)

Hyperparameters are configured in `src/segmentation/params.yaml` and loaded at runtime through `src/training/config.py`.

Typical fields include:

```yaml
learning_rate: 0.0001
batch_size: 16
num_workers: 6
epochs: 40
optimizer: adam
image_size: 512
num_classes: 9
compute_miou: true
use_class_weights: true
pin_memory: false
persistent_workers: false
prefetch_factor: 1
use_aux_classifier: false
resume_from_checkpoint: ""
resume_optimizer_state: true
resume_best_val_loss: true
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
python src/segmentation/train.py
```

Expected behavior:

1. Load `params.yaml`.
2. Prepare splits/dataloaders.
3. Train and validate.
4. Save checkpoints and experiment artifacts.
5. Append the run row to `experiments/results.csv`.

### 8. Continue Training from Existing Checkpoint

To continue training from a previously saved model, set these fields in `src/segmentation/params.yaml`:

```yaml
resume_from_checkpoint: "checkpoints/segmentation_model/best_model.pth"
resume_optimizer_state: true
resume_best_val_loss: true
epochs: 10
```

Behavior:

- `resume_from_checkpoint`: path to an existing `.pth` file.
- `resume_optimizer_state`: if `true`, restores optimizer state so training continues smoothly.
- `resume_best_val_loss`: if `true`, initializes best-loss tracking from the checkpoint.
- `epochs`: number of extra epochs to run in the new session.

### 9. Reproducibility of Experiments

The project enforces reproducibility through configuration and artifact capture:

- Dataset split generation is deterministic when using the same seed.
- The exact runtime configuration is snapshotted as `config.yaml` in each run directory.
- Model checkpoints and scalar metrics are stored per run.
- A cumulative CSV history enables consistent cross-run analysis.

To reproduce a previous run, reuse the corresponding `experiments/run_XXX/config.yaml` values and execute the training script on the same dataset version.

## Segmentation Evaluation Metrics

Model performance is evaluated using two complementary metrics: **pixel accuracy** and **mean Intersection over Union (mIoU)**. Both are computed during every training and validation epoch. The implementation lives in `src/evaluation/metrics.py`.

### Pixel Accuracy

Pixel accuracy measures the fraction of correctly classified pixels across the entire image:

$$\text{Pixel Accuracy} = \frac{\sum \text{correctly classified pixels}}{\text{total pixels}}$$

```python
def pixel_accuracy(preds: torch.Tensor, targets: torch.Tensor) -> float:
    correct = (preds == targets).sum().item()
    total = targets.numel()
    return correct / total
```

**Limitation in class-imbalanced datasets:** Because the background class accounts for roughly 76–77% of all pixels in this dataset, a model that predicts background for every pixel would achieve over 76% pixel accuracy while learning nothing useful about clothing categories. Pixel accuracy is therefore a poor standalone indicator of segmentation quality when class distributions are skewed.

### Mean Intersection over Union (mIoU)

IoU (also called the Jaccard index) measures the overlap between predicted and ground-truth regions for a single class:

$$\text{IoU}_c = \frac{|\text{Prediction}_c \cap \text{Ground Truth}_c|}{|\text{Prediction}_c \cup \text{Ground Truth}_c|}$$

mIoU averages this score across all classes, giving equal weight to each class regardless of how many pixels it occupies:

$$\text{mIoU} = \frac{1}{C} \sum_{c=0}^{C-1} \text{IoU}_c$$

```python
def intersection_and_union(preds, targets, num_classes):
    intersection = torch.zeros(num_classes)
    union = torch.zeros(num_classes)
    for cls in range(num_classes):
        pred_cls = preds == cls
        target_cls = targets == cls
        intersection[cls] = torch.logical_and(pred_cls, target_cls).sum().item()
        union[cls] = torch.logical_or(pred_cls, target_cls).sum().item()
    return intersection, union

def mean_iou(preds, targets, num_classes):
    intersection, union = intersection_and_union(preds, targets, num_classes)
    iou = intersection / (union + 1e-6)   # epsilon avoids division by zero
    return torch.mean(iou).item(), iou
```

Because mIoU treats every class equally, rare classes such as shoes and accessories contribute just as much to the final score as the dominant background class. This makes mIoU a far more informative metric for class-imbalanced segmentation tasks.

### Metrics During Training

Both metrics are computed in `run_epoch()` inside `src/training/train.py` at the end of each batch and aggregated across the epoch. mIoU computation can be toggled via the `compute_miou` flag in `params.yaml` to reduce overhead during exploratory runs.

```python
# Pixel accuracy (always computed)
preds = torch.argmax(logits, dim=1)
acc = (preds == masks).float().mean().item()

# mIoU (computed only when compute_miou=true)
if compute_miou:
    batch_miou, _ = mean_iou(preds, masks, num_classes)
```

### Example Training Log Output

A typical epoch log line looks like:

```
[12:03:45] Epoch 1/30 | train_loss=0.4821 train_acc=0.7912 train_miou=0.3104 | val_loss=0.5103 val_acc=0.7756 val_miou=0.2987
```

When `compute_miou` is disabled, the mIoU fields are omitted:

```
[12:03:45] Epoch 1/30 | train_loss=0.4821 train_acc=0.7912 | val_loss=0.5103 val_acc=0.7756
```

### Persisted Metrics

At the end of each run, the final metric values are written to two locations:

- **Per-run file** — `experiments/run_XXX/metrics.json`:

```json
{
  "run_id": "run_002",
  "learning_rate": 0.0001,
  "batch_size": 16,
  "optimizer": "adam",
  "epochs": 30,
  "image_size": 256,
  "best_val_loss": 0.4103,
  "final_val_acc": 0.8214,
  "final_val_miou": 0.3512,
  "total_training_time": 1823.4
}
```

- **Global run table** — `experiments/results.csv`: every run appends one row, enabling quick cross-run comparison by sorting on `best_val_loss` or `final_val_miou`.
