from pathlib import Path
import matplotlib.pyplot as plt

from dataset import NEW_CLASSES


def plot_pixel_distribution(pixel_counter, title="Pixel distribution", filename="pixel_distribution.png"):

    classes = []
    values = []

    total_pixels = sum(pixel_counter.values())

    for cls in range(9):

        class_name = NEW_CLASSES.get(cls, str(cls))
        count = pixel_counter[cls]

        percentage = (count / total_pixels) * 100 if total_pixels > 0 else 0

        classes.append(class_name)
        values.append(percentage)

    plt.figure(figsize=(10, 6))

    plt.bar(classes, values)

    plt.ylabel("Percentage of pixels")
    plt.xlabel("Class")
    plt.title(title)

    plt.xticks(rotation=45)

    plt.tight_layout()

    images_dir = Path("docs/images")
    images_dir.mkdir(parents=True, exist_ok=True)

    save_path = images_dir / filename

    plt.savefig(save_path)

    print(f"Plot saved to: {save_path}")

    plt.close()