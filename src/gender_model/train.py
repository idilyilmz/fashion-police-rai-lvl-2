from pathlib import Path

import sys

# Add the src folder to the Python path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from dataset_validator import validate_dataset
from metrics import calculate_metrics, print_metrics, export_metrics


def train_model():
    """
    Placeholder function for model training.

    Replace this function later with the real model training code.
    It should return:
    - y_true: the true labels
    - y_pred: the predicted labels
    """

    print("\n Training started...\n")

    # Example labels for testing the metrics pipeline
    y_true = [0, 1, 0, 1, 1, 0]
    y_pred = [0, 1, 1, 1, 0, 0]

    print("Training finished.\n")

    return y_true, y_pred


def main():
    dataset_path = "data/gender_dataset"
    classes = ["male", "female"]

    # Step 1: Validate dataset structure
    validate_dataset(
        dataset_path=dataset_path,
        classes=classes
    )

    # Step 2: Analyze class distribution
    analyze_class_distribution(
        dataset_path=dataset_path,
        save_path="reports/class_distribution.png",
        show_plot=True
    )

    # Step 3: Train model and get labels
    y_true, y_pred = train_model()

    # Step 4: Calculate metrics
    metrics = calculate_metrics(y_true, y_pred)

    # Step 5: Print metrics
    print_metrics(metrics)

    # Step 6: Export metrics
    export_metrics(metrics, "reports/model_metrics.json")


if __name__ == "__main__":
    main()