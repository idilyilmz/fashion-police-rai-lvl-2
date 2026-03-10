from pathlib import Path
import matplotlib.pyplot as plt

# Allowed image extensions
ALLOWED_EXTENSIONS = [".jpg", ".jpeg", ".png"]


def analyze_class_distribution(dataset_path, save_path=None, show_plot=True):
    """
    Analyze the class distribution of a dataset.

    Expected dataset structure:

    dataset/
        class_1/
        class_2/
        class_3/

    Parameters
    ----------
    dataset_path : str
        Path to the dataset folder.

    save_path : str, optional
        If provided, the plot will be saved to this location.

    show_plot : bool
        If True, display the plot.

    Returns
    -------
    dict
        Dictionary containing class counts.
    """

    dataset_path = Path(dataset_path)

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset folder not found: {dataset_path}")

    class_counts = {}

    # Detect class folders automatically
    for class_folder in dataset_path.iterdir():

        if class_folder.is_dir():

            image_files = [
                file for file in class_folder.iterdir()
                if file.is_file() and file.suffix.lower() in ALLOWED_EXTENSIONS
            ]

            class_counts[class_folder.name] = len(image_files)

    if not class_counts:
        raise ValueError("No class folders found in dataset.")

    # Print results
    print("\nClass distribution:\n")

    for class_name, count in class_counts.items():
        print(f"{class_name}: {count} images")

    # Create bar chart
    plt.figure()

    plt.bar(class_counts.keys(), class_counts.values())

    plt.title("Class Distribution")
    plt.xlabel("Classes")
    plt.ylabel("Number of images")

    # Save chart if path provided
    if save_path:

        save_path = Path(save_path)

        save_path.parent.mkdir(parents=True, exist_ok=True)

        plt.savefig(save_path)

        print(f"\nChart saved to: {save_path}")

    # Show plot
    if show_plot:
        plt.show()
    else:
        plt.close()

    return class_counts


if __name__ == "__main__":

    # Example run (adjust dataset path if needed)
    analyze_class_distribution(
        dataset_path="data/gender_dataset",
        save_path="reports/dataset_analysis/class_distribution.png"
    )