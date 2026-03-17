from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Tuple

import numpy as np
from PIL import Image


NEW_CLASSES = {
    0: "background",
    1: "upper_body",
    2: "lower_body",
    3: "full_body",
    4: "shoes",
    5: "accessories",
    6: "skin",
    7: "hair",
    8: "other",
}


ORIGINAL_TO_NEW = {

    # background
    0: 0,

    # upper body
    4: 1, 5: 1, 11: 1, 13: 1, 22: 1, 24: 1, 26: 1,
    38: 1, 48: 1, 49: 1, 51: 1, 54: 1, 55: 1,

    # lower body
    25: 2, 27: 2, 31: 2, 40: 2, 42: 2, 45: 2, 53: 2,

    # full body
    6: 3, 14: 3, 23: 3, 35: 3, 46: 3, 50: 3,

    # shoes
    7: 4, 12: 4, 16: 4, 21: 4, 28: 4,
    32: 4, 36: 4, 39: 4, 43: 4, 58: 4,

    # accessories
    1: 5, 2: 5, 3: 5, 9: 5, 10: 5, 15: 5,
    17: 5, 18: 5, 20: 5, 29: 5, 30: 5,
    33: 5, 34: 5, 37: 5, 44: 5, 47: 5,
    52: 5, 56: 5, 57: 5,

    # skin
    41: 6,

    # hair
    19: 7,
}


def remap_mask(mask: np.ndarray) -> np.ndarray:
    """
    Remap original 59-class segmentation mask to simplified 9-class format.
    Classes not in ORIGINAL_TO_NEW mapping are set to class 8 ("other").
    """

    new_mask = np.full_like(mask, fill_value=8)

    # Apply class mapping using vectorized operations
    for original_class, new_class in ORIGINAL_TO_NEW.items():
        new_mask[mask == original_class] = new_class

    return new_mask


class PeopleClothingDataset:
    """
    Dataset loader for People Clothing Segmentation.

    Uses predefined dataset splits:
        train.txt
        val.txt
        test.txt

    Each split file contains image filenames.
    Masks are automatically resolved from image names.
    """

    def __init__(
        self,
        raw_root: str | Path,
        split: str = "train",
        transform: Optional[
            Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]
        ] = None,
    ) -> None:

        self.raw_root = Path(raw_root)

        self.images_dir = self.raw_root / "png_images" / "IMAGES"
        self.masks_dir = self.raw_root / "png_masks" / "MASKS"

        if not self.images_dir.exists():
            raise FileNotFoundError(f"Images dir not found: {self.images_dir}")

        if not self.masks_dir.exists():
            raise FileNotFoundError(f"Masks dir not found: {self.masks_dir}")

        splits_dir = self.raw_root / "splits"
        split_file = splits_dir / f"{split}.txt"

        if not split_file.exists():
            raise FileNotFoundError(f"Split file not found: {split_file}")

        filenames = split_file.read_text().splitlines()

        if len(filenames) == 0:
            raise RuntimeError(f"Split file {split_file} is empty.")

        self.image_files = [
            self.images_dir / name for name in filenames
        ]

        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_files)

    def _mask_path_from_image(self, image_path: Path) -> Path:
        """
        Convert image filename to corresponding mask filename.
        Relies on consistent naming: img_XXXX.png <-> seg_XXXX.png
        """

        numeric_id = image_path.stem.split("_")[-1]

        return self.masks_dir / f"seg_{numeric_id}.png"

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:

        image_path = self.image_files[idx]

        mask_path = self._mask_path_from_image(image_path)

        if not mask_path.exists():
            raise FileNotFoundError(f"Mask not found for {image_path.name}")

        image = np.array(
            Image.open(image_path).convert("RGB"),
            dtype=np.uint8
        )

        mask = np.array(
            Image.open(mask_path),
            dtype=np.int64
        )
        mask = remap_mask(mask)  # Convert to 9-class format

        # Apply augmentations if provided
        if self.transform:
            augmented = self.transform(image=image, mask=mask) # Implements augmentations for training and validation datasets during segmentation model training
            image = augmented["image"]
            mask = augmented["mask"]

        return image, mask


if __name__ == "__main__":

    print("Testing PeopleClothingDataset...")

    dataset_root = "dataset/segmentation"

    train_dataset = PeopleClothingDataset(dataset_root, split="train")
    val_dataset = PeopleClothingDataset(dataset_root, split="val")
    test_dataset = PeopleClothingDataset(dataset_root, split="test")

    print("Train size:", len(train_dataset))
    print("Val size:", len(val_dataset))
    print("Test size:", len(test_dataset))

    image, mask = train_dataset[0]

    print("Image shape:", image.shape)
    print("Mask shape:", mask.shape)

    print("Unique mask values:", np.unique(mask))

    print("Class names:", NEW_CLASSES)

    print("Dataset test complete.")