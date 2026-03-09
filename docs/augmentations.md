# Data Augmentation

## Overview

The augmentation module handles automatic transformation of training images and their corresponding segmentation masks. 

Augmentations are applied during training to improve model generalization and reduce overfitting.

## Key Components

### 1. Augmentation Pipeline (`augmentations.py`)

The augmentation pipeline applies random transformations to training images using the **Albumentations** library. Albumentations is used because it automatically applies identical spatial transformations to both the image and its segmentation mask.

#### Features

- **Synchronized transforms**: Every spatial transformation (flip, rotate, crop) is applied identically to both the image and its mask.
- **Config-driven**: All augmentations can be enabled, disabled, or turned via `config.yaml`.
- **Train/val split**: Augmentations are only applied during training, validation uses clean images for fair evaluation
- **Pixel-safe masks**: Only geometric transforms are applied to masks: color transforms (brightness, contrast) affect only the image

#### Supported augmentations

| Augmentation | Applied to mask? | Configurable? |
|-----|-----|-----|
| Horizontal flip | Yes | Yes (on/off) |
| Vertical flip | Yes | Yes (on/off) |
| Rotation | Yes | Yes (limit in degrees) |
| Scale / shift | Yes | Yes (scale limit) |
| Random crop | Yes | Yes (height/width) |
| Brightness & contrast | No | Yes (on/off) |

#### Usage: 

```
from src.segmentation.augmentations import get_train_transforms, get_val_transforms

train_transform = get_train_transforms(config)
val_transform = get_val_transforms()
```

### 2. Config (`config.yaml`)

```
augmentation:
  enabled: true
  horizontal_flip: true
  vertical_flip: false
  rotation_limit: 15
  scale_limit: 0.2
  brightness_contrast: true
  random_crop:
    enabled: true
    height: 512
    width: 512
```

So `enabled: false` to disable all augmentations at once.

### 3. Dataset Integration (`dataset.py`)

The `PeopleClothingDataset` class accepts an optional `transform` parameter. When provided, it is applied to both image and mask in `__getitem__`:

```
if self.transform:
    augmented = self.transform(image=image, mask=mask)
    image = augmented["image"]
    mask = augmented["mask"]
```

Augmentations are passed in when constructing the dataset:

```
train_dataset = PeopleClothingDataset(
    raw_root="dataset/segmentation",
    split="train",
    transform=get_train_transforms(config)
)

val_dataset = PeopleClothingDataset(
    raw_root="dataset/segmentation",
    split="val",
    transform=get_val_transforms()  # No augmentation on validation
)
```

## Directory Structure

```
studio-rai-group-project-HX1R/
├── config.yaml                          # Augmentation configuration
├── main.py                              # Wires datasets and dataloaders
├── requirements.txt                     # Includes albumentations>=1.3.0
└── src/
    ├── dataset.py                       # PeopleClothingDataset (transform hook)
    └── segmentation/
        └── augmentations.py             # get_train_transforms / get_val_transforms
```

## Testing

A visual sanity check script is available in the `tests/` folder:

```
pytest tests/test_augmentations.py
```

This generates `augmentation_check.png` showing 4 augmented versions of a sample image and its mask side by side. Verify that:

- The mask and image are transformed in sync.
- No artifacts appear in the mask (like, invalid class values from interpolation).

## Integration with Training Pipeline

When training, always pass the correct transform per split:

```
train_dataset = PeopleClothingDataset("dataset/segmentation", split="train",
                                       transform=get_train_transforms(config))
val_dataset   = PeopleClothingDataset("dataset/segmentation", split="val",
                                       transform=get_val_transforms())

train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
val_loader   = DataLoader(val_dataset,   batch_size=8, shuffle=False)
```

## Dependencies

- **albumentations** `>+1.3.0`: Augmentation library with native mask support.
- **PyYAML**: For loading `config.yaml`
- **torch**: `ToTensorV2` converts numpy arrays to PyTorch tensors as the final step