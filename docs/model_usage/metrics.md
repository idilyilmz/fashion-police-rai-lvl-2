# Model Evaluation Metrics

## Overview

This module calculates common evaluation metrics for a classification model.  
It helps determine how well the model performs by comparing the predicted labels with the true labels.

The following metrics are calculated:

- Accuracy
- Precision
- Recall
- F1-score

These metrics provide insight into the performance and reliability of the model.

---

## Location

The implementation is located in:

```
src/backend/evaluation/metrics.py
```

---

## Metrics Explained

### Accuracy
Accuracy measures the percentage of correct predictions made by the model.

```
accuracy = correct_predictions / total_predictions
```

### Precision
Precision measures how many predicted positive results are actually correct.

```
precision = true_positive / (true_positive + false_positive)
```

### Recall
Recall measures how many actual positive cases the model correctly identified.

```
recall = true_positive / (true_positive + false_negative)
```

### F1-score
The F1-score is the harmonic mean of precision and recall.

```
f1 = 2 * (precision * recall) / (precision + recall)
```

---

## Usage Example

Example usage in the project:

```python
from metrics import calculate_metrics, print_metrics, export_metrics

y_true = [0, 1, 0, 1]
y_pred = [0, 1, 1, 1]

metrics = calculate_metrics(y_true, y_pred)

print_metrics(metrics)

export_metrics(metrics, "reports/model_metrics/metrics.json")
```

---

## Output

### Terminal output

```
Model Evaluation

accuracy: 0.7500
precision: 0.6667
recall: 1.0000
f1_score: 0.8000
```

### Exported files

The metrics can be exported to:

```
reports/model_metrics/
```

Supported formats:

- JSON
- CSV

---

## Purpose

Evaluating the model with these metrics helps identify:

- how accurate the predictions are
- whether the model favors certain classes
- if further improvements or dataset adjustments are needed