# Project Structure

## Why reorganize the project?

Originally, source files were spread across the project root with no clear seperation between backend logic, configuration, and test utilities.

As the project grew, this became harder to navigate, especially when working across multiple features simultaneously.

## What changed?

### Backend (`src/backend/`)

All backend source code was moved into `src/backend/`. This seperates the actual application logic from top-level configuration files like `main.py`.

Inside `src/backend/`, dataset-related scripts were grouped together instead of sitting loose at the top level. This includes `dataset.py`, `dataset_splitter.py`, `dataset_validator.py`, and `dataset_analysis.py`, which all deal with loading and preparing data and belong together logically.

### Test (`tests/`)

Test image folders (`test_images/`, `face_blur_test_images`) were placed under `test/samples/`. These are small representative files used for manual and adhoc testing. 

#### Why not `test/dataset/`?

They are kept seperate from `dataset/` which holds the full training data and is excluded from version control.

The `.gitignore` rule `data/` was replaced with more specific rules (`/dataset/`, `/checkpoints/`) so that `samples/` can be tracked in Git without conflict.

## Current top-level structure

```
studio-rai-group-project-HX1R/
├── api/
├── checkpoints/
├── dataset/
├── docs/
├── experiments/
├── reports/
├── src/
│   ├── backend/
│   │   ├── augmentation/
│   │   ├── data/
│   │   ├── evaluation/
│   │   ├── face_blur/
│   │   ├── gender_model/
│   │   ├── segmentation/
│   │   ├── training/
│   │   └── utils/
│   └── frontend/
├── tests/
│   └── samples/
├── main.py
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
└── README.md
```