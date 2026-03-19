# Dataset File Naming

## Naming Format

All dataset files follow this fixed pattern:

| Type | Pattern | Example |
|-----|-----|-----|
| Image | `img_{YYYYMMDD}_{NNNN}.png` | `img_20240319.0003.png` |
| Mask | `seg_{YYYYMMDD}_{NNNN}.png` | `seg_20240319_003.png` |

- `YYYYMMDD` - date the file was saved
- `NNNN` - zero-padded index, started at `0001`, incrementing until a free slot is found

## Implementation

### Module: `src/model/utils/file_naming.py`

Three public functions are available:

```
from src.model.utils.file_naming import {
    generate_image_filename,
    generate_mask_filename,
    generate_pair_filenames,
}
```

### `generate_image_filename(save_dir)`

Returns a unique image filename for the given directory.

```
name = generate_image_filename("dateset/segmentation/png_images/IMAGES")
# → "img_20240319_0003.png"
```

###  `generate_mask_filename(save_dir)`

Returns a unique mask filename for the given directory.

```
name = generate_mask_filename("dataset/segmentation/png_masks/MASKS")
# → "seg_20240319_0003.png"
```

### `generate_pair_filenames(image_dir, mask_dir)`

Returns a matched `(image, mask)` pair where the index is free in both directories simultaneously. Use this when saving a new image/mask pair to keep them in sync.

```
img_name, mask_name = generate_pair_filenames(
    "dataset/segmentation/png_images/IMAGES",
    "dataset/segmentation/png_masks/MASKS",
)
Image.fromarray(image).save(images_dir / img_name)
Image.fromarray(mask).save(masks_dir / mask_name)
```

## How Uniqueness Is Guaranteed

The function `_next_free_index()` scans the target directory at call time and increments the index until it finds a slot where no file exists yet. This means:

- No file is ever overwritten
- Indices may have gaps if files were deleted, but will never collide
- On a fresh directory, the firts file is always `_0001`

## Validation 

Every generated filename is checked by `_is_valid()`, which rejects any name containing characters outside `[a-z, A-Z, 0-9, _, .]`. Under normal use this check always passes - it is safeguard against unexpected future changes.

## Tests

File: `tests/test_file_naming.py`

Run from the project root:

```
pytest tests/test_file_naming.py -v
```

| Test class | What it covers |
| ---|---|
| `TestNamingPattern` | generated names match the fixed pattern |
| `TestNoInvalidCharacters` | generated names contain only safe characters |
| `TestUniqueness` | No duplicate names are returned across nultiple calls |
| `TestEdgeCases` | Missing directories raise errors; large existing sets are handled |

## Acceptance Criteria

| Criterion | How it is met | 
| --- | --- |
| Elk opgeslagen bestand krijgt een naam volgens één vast patroon | `_build_name()` enforces the format on every call |
| Bestandsnamen bevatten geen ongeldige tekens | `_is_valid()` validates every generated name | 
| Er worden geen bestanden overschreven door dubbele namen | `_next_free_index()` always finds a free slot before returning | 