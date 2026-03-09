Here is the **English translation of your document**, keeping the same structure and formatting.

---

# Dataset Validator

## Overview

The **Dataset Validator** checks whether a dataset is correctly structured before training a machine learning model.
The goal is to detect common dataset problems early so that training does not crash or produce incorrect results.

The validator checks for:

* Whether the dataset directory exists
* Whether the required class folders are present
* Whether images exist in each class
* Whether there are at least enough images per class
* Whether corrupted images are present

If any of these checks fail, the program stops with a clear error message.

---

# File

```
src/dataset_validator.py
```

---

# Features

The validator performs the following checks.

## 1. Dataset directory check

Checks whether the specified dataset directory exists.

Example error message:

```
Dataset directory not found: data/gender_dataset
```

---

## 2. Class folder check

Checks whether all required class folders are present.

Example structure:

```
data/gender_dataset/
    male/
    female/
```

If a class folder is missing, an error message will be shown.

---

## 3. Image check

Checks whether images are present in each class folder.

Allowed extensions:

```
.jpg
.jpeg
.png
```

---

## 4. Minimum number of images

To train a reliable model, each class must contain at least a minimum number of images.

Currently defined in the code as:

```
MIN_IMAGES_PER_CLASS = 100
```

If a class contains fewer images, the validator stops.

---

## 5. Corrupted image detection

The validator attempts to open each image using Pillow.

If an image is corrupted or not a valid image file, an error message will be shown.

---

# Usage

The validator can be run directly or used within other scripts.

---

## Run directly

Run from the project root:

```
python src/dataset_validator.py
```

This uses the following default configuration:

```
dataset_path="data/gender_dataset"
classes=["male", "female"]
```

---

## Using it in other scripts

The validator can also be imported into other Python scripts.

Example:

```python
from dataset_validator import validate_dataset

validate_dataset(
    dataset_path="data/gender_dataset",
    classes=["male", "female"]
)
```

This is typically used before starting model training.

---

# Example integration in training

File:

```
src/gender_model/train.py
```

Example:

```python
from dataset_validator import validate_dataset

validate_dataset(
    dataset_path="data/gender_dataset",
    classes=["male", "female"]
)

train_model()
```

This ensures that training only starts if the dataset is valid.

---

# Dataset structure

The validator expects a dataset structure such as:

```
data/gender_dataset/
    male/
        img1.jpg
        img2.jpg
    female/
        img3.jpg
        img4.jpg
```

Each class has its own folder containing images.

---

# Configuration

The validator can easily be used for other datasets by passing different parameters.

Example:

```python
validate_dataset("data/animals", ["cat", "dog"])
```

This allows the same validator to be used for another classification dataset.

---

# Requirements

The validator uses the following Python libraries:

```
Pillow
pathlib
```

Install Pillow with:

```
pip install pillow
```

---

# Summary

The Dataset Validator helps to:

* detect dataset errors early
* prevent training problems
* create a more reliable ML pipeline

By using this validator before training, the quality of the model training process improves.

---
