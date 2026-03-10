from pathlib import Path
import sys

# Add src folder to python path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from metrics import calculate_metrics, print_metrics, export_metrics


def main():

    # Example labels to simulate model predictions
    y_true = [0, 1, 0, 1, 1, 0]
    y_pred = [0, 1, 1, 1, 0, 0]

    metrics = calculate_metrics(y_true, y_pred)

    print_metrics(metrics)

    export_metrics(metrics, "reports/model_metrics/metrics.json")


if __name__ == "__main__":
    main()