# Model Save Locations

This file documents where model artifacts are currently saved.

## Training structure (reusability)

Both model-specific train files use the shared training engine in `src/training/trainer.py`:

- `src/backend/gender_model/train.py`
- `src/backend/segmentation/train.py`

What still happens in the separate train files:

- Load model-specific config and parameters.
- Prepare model-specific datasets and dataloaders.
- Run model-specific preprocessing/hooks (for example segmentation batch/logit preparation).
- Create and pass model-specific paths:
  - `experiments_dir` for run folders (`run_00x`)
  - `checkpoints_dir` for the shared `best_model.pth`
- Build the correct model and loss function for that task.

What happens in the shared trainer file (`src/training/trainer.py`):

- Creates and manages run folders (`run_001`, `run_002`, ...).
- Executes the shared train/validation epoch loop.
- Handles optimizer/scaler setup and device management.
- Saves checkpoints:
  - Best model to `checkpoints_dir/best_model_YYYYMMDD_HHMMSS.pth`
  - Legacy best copy to `checkpoints_dir/best_model.pth`
  - Last model to `experiments_dir/run_00x/last_model_YYYYMMDD_HHMMSS.pth`
  - Legacy last copy to `experiments_dir/run_00x/last_model.pth`
- Supports continuing training from an existing checkpoint via `resume_from_checkpoint`.
- Saves run config/metrics and appends the results CSV.

## Gender model

- Best model checkpoint:
  - `checkpoints/gender_model/best_model.pth`
  - `checkpoints/gender_model/best_model_YYYYMMDD_HHMMSS.pth`
- Last model checkpoint (per run):
  - `src/gender_model/experiments/run_00x/last_model.pth`
  - `src/gender_model/experiments/run_00x/last_model_YYYYMMDD_HHMMSS.pth`

## Segmentation model

- Best model checkpoint:
  - `checkpoints/segmentation_model/best_model.pth`
  - `checkpoints/segmentation_model/best_model_YYYYMMDD_HHMMSS.pth`
- Last model checkpoint (per run):
  - `src/segmentation/experiments/run_00x/last_model.pth`
  - `src/segmentation/experiments/run_00x/last_model_YYYYMMDD_HHMMSS.pth`

## Other outputs

- Heatmaps are saved in:
  - `reports/heatmaps`
- Metrics are saved in:
  - `reports/model_metrics`

  
