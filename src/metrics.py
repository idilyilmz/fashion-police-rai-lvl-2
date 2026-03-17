from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import json
import csv
from pathlib import Path


def calculate_metrics(y_true, y_pred):
    """
    Calculate accuracy, precision, recall and F1-score for a classification model.

    Parameters
    ----------
    y_true : list
        Ground truth labels.
    y_pred : list
        Predicted labels from the model.

    Returns
    -------
    dict
        Dictionary containing the evaluation metrics.
    """

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1_score": f1_score(y_true, y_pred)
    }

    return metrics


def print_metrics(metrics):
    """
    Print metrics in a readable format.
    """

    print("\nModel Evaluation\n")

    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")


def export_metrics(metrics, path):
    """
    Export metrics to a JSON or CSV file.

    Parameters
    ----------
    metrics : dict
        Dictionary containing evaluation metrics.

    path : str
        Output file path (.json or .csv)
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.suffix == ".json":

        with open(path, "w") as f:
            json.dump(metrics, f, indent=4)

    elif path.suffix == ".csv":

        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["metric", "value"])

            for key, value in metrics.items():
                writer.writerow([key, value])

    else:
        raise ValueError("Export format must be .json or .csv")

    print(f"\nMetrics exported to: {path}")