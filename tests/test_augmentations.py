import yaml
import matplotlib.pyplot as plt
import numpy as np
from src.backend.augmentation.augmentations import get_train_transforms

def test_augmentations():
    # Load config
    with open("src/backend/augmentation/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    # generate a dummy image and mask
    image = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
    mask = np.random.randint(0, 2, (512, 512), dtype=np.uint8)

    transform = get_train_transforms(config) # get the augmentation pipeline from the config

    _, axes = plt.subplots(2, 4, figsize=(20, 10)) # visualize 4 augmented images and their corresponding masks

    # Apply augmentations and visualize results
    for i in range(4):
        aug = transform(image=image, mask=mask)
        aug_image = aug["image"].permute(1, 2, 0).numpy()
        aug_mask = aug["mask"].numpy()

        axes[0, i].imshow(aug_image)
        axes[0, i].set_title(f"Augmented Image {i+1}")
        axes[1, i].imshow(aug_mask, cmap="gray")
        axes[1, i].set_title(f"Mask {i+1}")

    # Check that the augmented image and mask have the same spatial dimensions
    assert aug_image.shape[:2] == aug_mask.shape[:2]

    plt.tight_layout()
    plt.savefig("augmentation_check.png")
    print("Saved augmentation_check.png, inspect visually!")