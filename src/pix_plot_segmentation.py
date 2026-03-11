import matplotlib.pyplot as plt

from dataset import NEW_CLASSES


def plot_pixel_distribution(pixel_counter, title="Pixel distribution", save_path=None):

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

    if save_path:
        plt.savefig(save_path)

    plt.show()