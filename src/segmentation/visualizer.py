import numpy as np
from PIL import Image

CLASS_COLORS = {
    0: (0,   0,   0),    # background   - black
    1: (255, 80,  80),   # upper_body   - red
    2: (80,  80,  255),  # lower_body   - blue
    3: (255, 140, 0),    # full_body    - orange
    4: (80,  200, 80),   # shoes        - green
    5: (200, 80,  200),  # accessories  - purple
    6: (255, 220, 150),  # skin         - peach
    7: (80,  200, 200),  # hair         - teal
    8: (150, 150, 150),  # other        - grey
}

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

def mask_to_image(mask_array):
    """Converts the raw int8 mask array to a vievable RGB PNG Image."""

    h, w = mask_array.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)

    for class_idx, color in CLASS_COLORS.items():
        rgb[mask_array == class_idx] = color
    
    unknown = set(np.unique(mask_array)) - set(CLASS_COLORS.keys())

    if unknown:
        print(f"Warning: Mask contains unknown class indices: {unknown}. These will be colored black.")

    return Image.fromarray(rgb)

def overlay_mask(original_image, mask_image, alpha=0.5):
    """Overlays the predicted mask on the original image for visualization.

    Args:
        original_image: PIL Image (the original input photo)
        mask_image: PIL Image (output of mask_to_image)
        alpha: float, transparancy of the mask (0=invisible, 1=opaque)

    Returns:
        PIL Image with mask blended on top
    """

    original = original_image.convert("RGB")
    mask_resized = mask_image.resize(original.size, resample=Image.NEAREST)
    return Image.blend(original, mask_resized, alpha=alpha)

# -- self-test --

if __name__ == "__main__":
    # create a fake mask with all 9 classes
    fake_mask = np.zeros((256, 256), dtype=np.int8)
    for i in range(9):
        fake_mask[i*28:(i+1)*28, :] = i  # horizontal stripe per class

    # test mask_to_image
    mask_img = mask_to_image(fake_mask)
    mask_img.save("test_mask.png")
    print("mask_to_image: OK")

    # test overlay_mask
    fake_original = Image.fromarray(np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8))
    overlay = overlay_mask(fake_original, mask_img)
    overlay.save("test_overlay.png")
    print("overlay_mask: OK")