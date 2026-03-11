from pathlib import Path
import sys
import csv

import cv2
import torch
import numpy as np
from PIL import Image
import torchvision.transforms.v2 as T

CURRENT_DIR = Path(__file__).resolve().parent
SRC_DIR = CURRENT_DIR.parent
PROJECT_ROOT = SRC_DIR.parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from training.config import load_config
from gender_model.gradcam import GradCAM
from gender_model.model import get_model


EXPERIMENTS_DIR = CURRENT_DIR / "experiments"
LEGACY_MODEL_PATH = PROJECT_ROOT / "models" / "gender_model.pth"
TEST_IMAGE_DIR_CANDIDATES = [
    PROJECT_ROOT / "test_images",
    PROJECT_ROOT / "face_blur_test_images",
]
OUTPUT_DIR = PROJECT_ROOT / "reports" / "heatmaps"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}

CLASS_NAMES = ["male", "female"]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def find_checkpoint_path() -> Path:
    run_dirs = sorted(
        [path for path in EXPERIMENTS_DIR.glob("run_*") if path.is_dir()],
        key=lambda path: path.name,
        reverse=True,
    )

    for run_dir in run_dirs:
        best_checkpoint = run_dir / "best_model.pth"
        if best_checkpoint.exists():
            return best_checkpoint

        last_checkpoint = run_dir / "last_model.pth"
        if last_checkpoint.exists():
            return last_checkpoint

    if LEGACY_MODEL_PATH.exists():
        return LEGACY_MODEL_PATH

    raise FileNotFoundError(
        "No trained gender-model checkpoint found. Run src/gender_model/train.py first."
    )


def load_trained_model(device: torch.device) -> tuple[torch.nn.Module, int]:
    checkpoint_path = find_checkpoint_path()
    checkpoint = torch.load(checkpoint_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        config = checkpoint.get("config", {})
        num_classes = int(config.get("num_classes", len(CLASS_NAMES)))
        model = get_model(num_classes)
        try:
            model.load_state_dict(checkpoint["model_state_dict"])
        except RuntimeError as error:
            raise RuntimeError(
                f"Checkpoint at {checkpoint_path} is not compatible with the current gender model. "
                "Re-run src/gender_model/train.py to generate a fresh checkpoint."
            ) from error
        image_size = int(config.get("image_size", 224))
    else:
        # Legacy compatibility for plain state_dict exports.
        model = get_model(len(CLASS_NAMES))
        try:
            model.load_state_dict(checkpoint)
        except RuntimeError as error:
            raise RuntimeError(
                f"Legacy model file at {checkpoint_path} is not compatible with the current refactored "
                "gender model. Run src/gender_model/train.py and use the generated run checkpoint instead."
            ) from error

        config_path = CURRENT_DIR / "params.yaml"
        config = load_config(config_path)
        image_size = int(config.get("image_size", 224))

    model.to(device)
    model.eval()
    return model, image_size


def get_transform(image_size: int) -> T.Compose:
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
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

    predicted_label = CLASS_NAMES[predicted_idx].title()
    return predicted_idx, predicted_label, confidence


def generate_heatmap_for_image(model, gradcam, image_path, device, image_size: int):
    image = Image.open(image_path).convert("RGB")
    transform = get_transform(image_size)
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
    images_dir = next((path for path in TEST_IMAGE_DIR_CANDIDATES if path.exists()), None)

    if images_dir is None:
        searched = ", ".join(str(path) for path in TEST_IMAGE_DIR_CANDIDATES)
        raise FileNotFoundError(f"No input image directory found. Checked: {searched}")

    image_paths = [
        path for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in ALLOWED_EXTENSIONS
    ]

    if not image_paths:
        raise FileNotFoundError(
            f"No input images found in {images_dir}"
        )

    return sorted(image_paths)


def main():
    device = get_device()
    model, image_size = load_trained_model(device=device)

    target_layer = model.layer4[-1]
    gradcam = GradCAM(model, target_layer)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    image_paths = get_test_images()
    results = []

    print(f"Found input images: {len(image_paths)}\n")

    for image_path in image_paths:
        try:
            result = generate_heatmap_for_image(
                model=model,
                gradcam=gradcam,
                image_path=image_path,
                device=device,
                image_size=image_size,
            )
            results.append(result)

            print(
                f"{result['filename']} -> "
                f"{result['predicted_class']} "
                f"({result['confidence'] * 100:.2f}%) | "
                f"saved as {result['heatmap_file']}"
            )

        except Exception as error:
            print(f"Error for {image_path.name}: {error}")

    if results:
        csv_path = OUTPUT_DIR / "predictions.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["filename", "predicted_class", "confidence", "heatmap_file"],
            )
            writer.writeheader()
            writer.writerows(results)

        print(f"\nPredictions saved to: {csv_path}")
        print(f"Heatmaps saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()