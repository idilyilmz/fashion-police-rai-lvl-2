from pathlib import Path
import sys

import cv2
import torch
import numpy as np
import pandas as pd
from PIL import Image
from torchvision import transforms

# zodat Python de src map kan vinden
sys.path.append(str(Path(__file__).resolve().parents[1]))

from gender_model.train_model import load_model, get_device, IMAGE_SIZE
from gender_model.gradcam import GradCAM


TEST_IMAGES_DIR = Path("data/test_images")
OUTPUT_DIR = Path("reports/heatmaps")
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}

CLASS_NAMES = ["Female", "Male"]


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


def predict_image(model, input_tensor):
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.softmax(output, dim=1)
        predicted_idx = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0, predicted_idx].item()

    predicted_label = CLASS_NAMES[predicted_idx]
    return predicted_idx, predicted_label, confidence


def generate_heatmap_for_image(model, gradcam, image_path, device):
    image = Image.open(image_path).convert("RGB")
    transform = get_transform()
    input_tensor = transform(image).unsqueeze(0).to(device)

    predicted_idx, predicted_label, confidence = predict_image(model, input_tensor)
    heatmap = gradcam.generate(input_tensor, class_idx=predicted_idx)

    original_bgr = cv2.imread(str(image_path))
    if original_bgr is None:
        raise FileNotFoundError(
            f"Afbeelding niet gevonden of kon niet worden geladen: {image_path}"
        )

    overlay = overlay_heatmap(original_bgr, heatmap)

    output_filename = f"{image_path.stem}_heatmap.jpg"
    output_path = OUTPUT_DIR / output_filename

    cv2.imwrite(str(output_path), overlay)

    return {
        "filename": image_path.name,
        "predicted_class": predicted_label,
        "confidence": round(confidence, 4),
        "heatmap_file": output_filename
    }


def get_test_images():
    if not TEST_IMAGES_DIR.exists():
        raise FileNotFoundError(f"Map niet gevonden: {TEST_IMAGES_DIR}")

    image_paths = [
        path for path in TEST_IMAGES_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in ALLOWED_EXTENSIONS
    ]

    if not image_paths:
        raise FileNotFoundError(
            f"Geen afbeeldingen gevonden in {TEST_IMAGES_DIR}"
        )

    return sorted(image_paths)


def main():
    device = get_device()
    model = load_model(device=device)
    model.eval()

    target_layer = model.layer4[-1]
    gradcam = GradCAM(model, target_layer)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    image_paths = get_test_images()
    results = []

    print(f"Gevonden testafbeeldingen: {len(image_paths)}\n")

    for image_path in image_paths:
        try:
            result = generate_heatmap_for_image(
                model=model,
                gradcam=gradcam,
                image_path=image_path,
                device=device
            )
            results.append(result)

            print(
                f"{result['filename']} -> "
                f"{result['predicted_class']} "
                f"({result['confidence'] * 100:.2f}%) | "
                f"saved as {result['heatmap_file']}"
            )

        except Exception as error:
            print(f"Fout bij {image_path.name}: {error}")

    if results:
        results_df = pd.DataFrame(results)
        csv_path = OUTPUT_DIR / "predictions.csv"
        results_df.to_csv(csv_path, index=False)

        print(f"\nVoorspellingen opgeslagen in: {csv_path}")
        print(f"Heatmaps opgeslagen in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()