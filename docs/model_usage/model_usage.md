# Model Usage Guide (Hugging Face + uv)

This document explains how to download and use the trained model weights
from Hugging Face using **uv**.

------------------------------------------------------------------------

## Overview

The model weights are hosted on Hugging Face and are **not stored in the
GitLab repository**.

This means: - The repository stays lightweight - Model weights are
versioned separately - Team members can easily download the latest model

------------------------------------------------------------------------

## Requirements

Make sure you have:

-   Python ≥ 3.12
-   uv installed
-   A Hugging Face account (if the model is private)

------------------------------------------------------------------------

## 1. Install dependencies using uv

From the project root:

``` bash
uv sync
```

If `huggingface_hub` is not yet included:

``` bash
uv add huggingface_hub
```

------------------------------------------------------------------------

## 2. Authenticate with Hugging Face

If the model repository is **private**, you must log in.

``` bash
uv run hf auth login
```

Paste your Hugging Face access token.

Verify login:

``` bash
uv run hf auth whoami
```

------------------------------------------------------------------------

## 3. Download the model
run this code or run the download_model.py file
fill in the specific model you would like at FILENAME
``` python
from pathlib import Path
from huggingface_hub import hf_hub_download

REPO_ID = "blokidde/firstmodel"
FILENAME = ""

LOCAL_DIR = Path("checkpoints/segmentation_model")
LOCAL_DIR.mkdir(parents=True, exist_ok=True)

file_path = hf_hub_download(
    repo_id=REPO_ID,
    filename=FILENAME,
    repo_type="model",
)

target_path = LOCAL_DIR / FILENAME
target_path.write_bytes(Path(file_path).read_bytes())

print(f"Model downloaded to: {target_path}")
```

Run:

``` bash
uv run python src/backend/segmentation/download_model.py
```

------------------------------------------------------------------------

## 4. Load the model in PyTorch

``` python
import torch

model = torch.load("checkpoints/best_model.pth")
model.eval()
```

------------------------------------------------------------------------

## 5. Recommended project structure

    project-root/
    ├─ src/
    ├─ checkpoints/
    ├─ scripts/
    │  └─ download_model.py
    ├─ pyproject.toml
    ├─ README.md
    └─ .gitignore

Add to `.gitignore`:

    checkpoints/

------------------------------------------------------------------------

## Summary

Workflow:

    train → save → upload to HuggingFace → download via code
