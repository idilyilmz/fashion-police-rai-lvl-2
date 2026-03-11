from pathlib import Path
from PIL import Image


# allowed image extensions
ALLOWED_EXTENSIONS = [".jpg", ".jpeg", ".png"]

# minimum number of images per class
MIN_IMAGES_PER_CLASS = 100


def check_dataset_exists(dataset_path):
    if not dataset_path.exists():
        raise FileNotFoundError(f"❌ Dataset directory not found: {dataset_path}")

    print("✅ Dataset directory found")


def check_class_folders(dataset_path, classes):
    for class_name in classes:
        class_path = dataset_path / class_name

        if not class_path.exists():
            raise FileNotFoundError(f"❌ Class folder missing: {class_name}")

        print(f"✅ Class folder found: {class_name}")


def check_images_exist(dataset_path, classes):
    for class_name in classes:
        class_path = dataset_path / class_name

        images = [
            file for file in class_path.iterdir()
            if file.suffix.lower() in ALLOWED_EXTENSIONS
        ]

        image_count = len(images)

        if image_count == 0:
            raise ValueError(f"❌ No images found in: {class_name}")

        if image_count < MIN_IMAGES_PER_CLASS:
            raise ValueError(
                f"❌ Not enough images in '{class_name}'. "
                f"Found: {image_count}, minimum required: {MIN_IMAGES_PER_CLASS}"
            )

        print(f"✅ {image_count} images found in '{class_name}'")


def check_corrupt_images(dataset_path, classes):
    for class_name in classes:
        class_path = dataset_path / class_name

        images = [
            file for file in class_path.iterdir()
            if file.suffix.lower() in ALLOWED_EXTENSIONS
        ]

        for image_path in images:
            try:
                with Image.open(image_path) as img:
                    img.verify()
            except Exception:
                raise ValueError(f"❌ Corrupted image detected: {image_path}")

        print(f"✅ No corrupted images found in '{class_name}'")


def validate_dataset(dataset_path, classes, check_corrupt=True):

    dataset_path = Path(dataset_path)

    print("\n🔍 Dataset validation started...\n")

    check_dataset_exists(dataset_path)
    check_class_folders(dataset_path, classes)
    check_images_exist(dataset_path, classes)
    if check_corrupt:
        check_corrupt_images(dataset_path, classes)

    print("\n🎉 Dataset validation completed successfully.")


if __name__ == "__main__":
    validate_dataset(
        dataset_path="data/gender_dataset",
        classes=["male", "female"],
        check_corrupt=True
    )