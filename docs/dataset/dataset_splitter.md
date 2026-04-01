# Dataset Splitter

**Source**: `src/model/dataset_splitter.py`

Generates a reproducible train/validation/test split for the People Clothing Segmentation dataset and saves the result as `.txt` files. Also computes and visualizes the pixel class distribution per split.

The same module also provides helper functions to compare the current split against an expected ratio and emit a warning when deviation is too large.

## Usage

```
python src/model/dataset_splitter.py \
  --raw_root dataset/segmentation \
  --seed 42 \
  --train_ratio 0.7 \
  --val_ratio 0.15 \
  --test_ratio 0.15
```

All arguments are optional - the values above are the defaults.

## Arguments 

|Argument|Type|Default|Description|
|---|---|---|---|
| `--raw_root` | `str` | `dataset/segmentation` | Root directory containing `png_images/` and `png_masks/` |
| `--seed` | `int` | `42` | random seed for reproducible shuffling |
| `--train_ratio` | `float` | `0.7` | Fraction of data used for training |  
| `--val_ratio` | `float` | `0.15` | Fraction of data used for validation |
| `--test_ratio` | `float` | `0.15` | Fraction of data used for testing |

Ratios must sum to `1.0`.

Ratio validation in training is configured in `src/model/segmentation/params.yaml` with:

- `split_ratios.train`
- `split_ratios.val`
- `split_ratios.test`
- `split_deviation_threshold` (default fallback in code: `0.05` = 5%)

## Expected Directory Structure

The script supports two layouts automatically:
```
raw_root/
├── png_images/
│   └── IMAGES/        ← or directly png_images/*.png
│       └── img_0001.png
└── png_masks/
    └── MASKS/         ← or directly png_masks/*.png
        └── seg_0001.png
```

## Output

### Split files

Saved to `raw_root/splits/`:

```
splits/
├── train.txt
├── val.txt
└── test.txt
```

Each `.txt` file contains one image filename per line (e.g. `img_0001.png`). These files are used downstream by the dataset loader.

### Pixel distribution plots

Three PNG files are saved alongside the split files in `raw_root/splits/`:

```
splits/
├── train.txt
├── val.txt
├── test.txt
├── train_pixel_distribution.png
├── val_pixel_distribution.png
└── test_pixel_distribution.png
```

## How the Split Works

Items are split using a **seeded random shuffle**: the full list of image filenames is shuffled with a fixed seed, then sliced into train/val/test according to the configured ratios. This makes the split:

- **Reproducible** — the same seed always produces the same split
- **Ratio-accurate** — slice boundaries are computed from the total count
- **Order-independent** — the initial `sorted()` glob ensures consistent input regardless of filesystem order

Note on rounding: `int()` truncation means any remainder from the ratio calculation goes to test. With typical dataset sizes this is at most 1–2 items and is intentional — train and val sizes stay predictable.

### Filename pairing
Images and masks are paired by numeric ID:
```
img_0001.png  →  seg_0001.png
```
The script extracts the numeric suffix from the image filename and looks up the corresponding mask with the `seg_` prefix.

### Source leakage

The current dataset contains independent photos of unique individuals, no source-grouping is needed. When self-collected data is introduced, name files as `{person_id}_{shot}.png` (e.g. `person001_02.png`) and switch
`generate_split()` to split on person IDs instead of individual filenames.

## Error Handling
The script raises early with a clear message for common issues:

| Situation | Error| 
| ---| ---| 
| `png_images/` or `png_masks/` not found| `FileNotFoundError` | 
| No image files found | `ValueError` (`No image files provided for splitting.`) |
| Image and mask count mismatch | `RuntimeError` (shows actual counts) | 
| Mask file missing for an image | `FileNotFoundError` (shows filename) |
| Ratios don't sum to `1.0` | `ValueError` | 

After splitting, the script counts pixels per class across all masks in each split. Masks are first remapped from the original 59-class format to the project's 9-class format using `remap_mask()` from `dataset.py`.

The 9 classes are defined in `NEW_CLASSES` in `dataset.py`:

| Index| Class | 
| --- | --- |
| 0 | background | 
| 1 | top | 
| 2 | bottom | 
| 3 | dress | 
| 4 | outerwear | 
| 5 | skirt | 
| 6 | shoes | 
| 7 | bag | 
| 8 | accessories |

Distribution output is printed to stdout and saved as plots via `plot_pixel_distribution()` from `pix_plot_segmentation.py`.

## Ratio Deviation Warning

The helper `check_split_ratio_deviation(current, expected, threshold=0.05)` compares current and desired train/val/test ratios.

- It computes absolute deviation per split.
- If any deviation is larger than `threshold`, it emits a `UserWarning` containing:
  - desired ratio (`Gewenst`)
  - current ratio (`Werkelijk`)
  - per-split deviation (`Afwijking`)

In the segmentation training flow, this check is called automatically when split files already exist (before training starts), using `split_deviation_threshold` from config.

## Related Files

| File | Role|
| --- | --- | 
| `src/model/dataset.py` | Defines `remap_mask()` and `NEW_CLASSES` |
| `src/model/pix_plot_segmentation.py` | Provides `plot_pixel_distributions()` |
| `src/model/segmentation/train.py` | Calls split distribution/deviation checks before training |
| `splits/train.txt` | Used by dataset loader during training |
| `splits/val.txt` | Used by dataset loader during validation|
| `splits/test.txt` | Used by dataset loader during testing |