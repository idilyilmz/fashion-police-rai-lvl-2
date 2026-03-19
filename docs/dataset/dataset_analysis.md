# Dataset Analysis

## Overview

This module analyzes the distribution of classes inside a dataset.  
It counts the number of images per class and visualizes the result using a bar chart.

This helps detect **class imbalance**, which can negatively affect machine learning model performance.

---

## Expected Dataset Structure

The dataset must follow this structure:

```
dataset/
├── class_1/
│   ├── image1.jpg
│   └── image2.jpg
└── class_2/
    ├── image1.jpg
    └── image2.jpg
```

Example:

```
data/
└── gender_dataset/
    ├── male/
    └── female/
```

---

## Features

- Automatically detects class folders
- Counts the number of images per class
- Generates a bar chart visualization
- Optionally saves the chart as an image
- Works for any dataset with the same folder structure

---

## Usage

Run the analysis script from the project root:

```
python src/backend/dataset_analysis.py
```

---

## Example Output (Terminal)

```
Class distribution

male: 2480 images
female: 2320 images
```

---

## Output Files

If enabled, the script saves a chart to:

```
reports/class_distribution.png
```

---

## Purpose

Understanding the class distribution helps identify **class imbalance**.  
If one class contains significantly more samples than another, the model may learn biased predictions.

This analysis helps determine whether techniques like:

- data augmentation
- class weighting
- collecting more data

are needed.