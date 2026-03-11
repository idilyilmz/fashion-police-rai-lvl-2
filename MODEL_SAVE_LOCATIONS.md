# Model Save Locations

This file documents where model artifacts are currently saved.

## Gender model

- Best model checkpoint:
  - `checkpoints/gender_model/best_model.pth`
- Last model checkpoint (per run):
  - `src/gender_model/experiments/run_00x/last_model.pth`

## Segmentation model

- Best model checkpoint:
  - `src/segmentation/experiments/run_00x/best_model.pth`
- Last model checkpoint (per run):
  - `src/segmentation/experiments/run_00x/last_model.pth`

## Other outputs

- Heatmaps are saved in:
  - `reports/heatmaps`
- Metrics are saved in:
  - `reports/model_metrics`
