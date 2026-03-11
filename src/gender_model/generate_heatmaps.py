from pathlib import Path
import sys

import cv2
import torch
import numpy as np
from PIL import Image
from torchvision import transforms

# zodat Python de src map kan vinden
sys.path.append(str(Path(__file__).resolve().parents[1]))

from gender_model.train_model import load_model, get_device, IMAGE_SIZE
from gender_model.gradcam import GradCAM


OUTPUT_DIR = Path("reports/heatmaps")
TEST_IMAGE_PATH = Path("test_image.jpeg")


def get_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor()
    ])


def overlay_heatmap(original_bgr, heatmap):
    heatmap_resized = cv2.resize(
        heatmap,
        (original_bgr.shape[1], original_bgr.shape[0])
    )

    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    colored_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(original_bgr, 0.6, colored_heatmap, 0.4, 0)

    return overlay


def generate_heatmap(image_path):
    device = get_device()

    model = load_model(device=device)
    model.eval()

    target_layer = model.layer4[-1]

    gradcam = GradCAM(model, target_layer)

    image = Image.open(image_path).convert("RGB")
    transform = get_transform()
    input_tensor = transform(image).unsqueeze(0).to(device)

    heatmap = gradcam.generate(input_tensor)

    original_bgr = cv2.imread(str(image_path))
    if original_bgr is None:
        raise FileNotFoundError(f"Afbeelding niet gevonden of kon niet worden geladen: {image_path}")

    overlay = overlay_heatmap(original_bgr, heatmap)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / f"{Path(image_path).stem}_heatmap.jpg"
    cv2.imwrite(str(output_path), overlay)

    print(f"Heatmap opgeslagen in: {output_path}")


if __name__ == "__main__":
    generate_heatmap(TEST_IMAGE_PATH)