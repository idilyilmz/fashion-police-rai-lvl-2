from pathlib import Path
from PIL import Image


# toegestane image extensies
ALLOWED_EXTENSIONS = [".jpg", ".jpeg", ".png"]

# minimaal aantal images per klasse
MIN_IMAGES_PER_CLASS = 100


def check_dataset_exists(dataset_path):
    if not dataset_path.exists():
        raise FileNotFoundError(f"❌ Dataset map niet gevonden: {dataset_path}")

    print("✅ Dataset map gevonden")


def check_class_folders(dataset_path, classes):
    for class_name in classes:
        class_path = dataset_path / class_name

        if not class_path.exists():
            raise FileNotFoundError(f"❌ Class map ontbreekt: {class_name}")

        print(f"✅ Class map gevonden: {class_name}")


def check_images_exist(dataset_path, classes):
    for class_name in classes:
        class_path = dataset_path / class_name

        images = [
            file for file in class_path.iterdir()
            if file.suffix.lower() in ALLOWED_EXTENSIONS
        ]

        image_count = len(images)

        if image_count == 0:
            raise ValueError(f"❌ Geen afbeeldingen gevonden in: {class_name}")

        if image_count < MIN_IMAGES_PER_CLASS:
            raise ValueError(
                f"❌ Te weinig afbeeldingen in '{class_name}'. "
                f"Gevonden: {image_count}, minimaal nodig: {MIN_IMAGES_PER_CLASS}"
            )

        print(f"✅ {image_count} afbeeldingen gevonden in '{class_name}'")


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
                raise ValueError(f"❌ Corrupte afbeelding gevonden: {image_path}")

        print(f"✅ Geen corrupte afbeeldingen in '{class_name}'")


def validate_dataset(dataset_path, classes):

    dataset_path = Path(dataset_path)

    print("\n🔍 Dataset validatie gestart...\n")

    check_dataset_exists(dataset_path)
    check_class_folders(dataset_path, classes)
    check_images_exist(dataset_path, classes)
    check_corrupt_images(dataset_path, classes)

    print("\n🎉 Dataset validatie succesvol afgerond.")


if __name__ == "__main__":
    validate_dataset(
        dataset_path="data/gender_dataset",
        classes=["male_faces", "female_faces"]
    )