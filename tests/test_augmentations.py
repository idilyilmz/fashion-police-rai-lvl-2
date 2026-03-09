import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from augmentations import get_train_transforms

# Load a sample image and mask
image = np.array(Image.open("sample_image.jpg").convert("RGB"))
mask = np.array(Image.open("sample_mask.png").convert("L"))

transform = get_train_transforms(config)

fig, axes = plt.subplots(2, 4, figsize=(16, 8))

for i in range(4):
    aug = transform(image=image, mask=mask)
    aug_image = aug["image"].permute(1, 2, 0).numpy()
    aug_mask = aug["mask"].numpy()

    axes[0, i].imshow(aug_image)
    axes[0, i].set_title(f"Augmented Image {i+1}")
    axes[1, i].imshow(aug_mask, cmap="gray")
    axes[1, i].set_title(f"Mask {i+1}")

plt.tight_layout()
plt.savefig("augmentation_check.png")
print("Saved augmentation_check.png, inspect visually!")