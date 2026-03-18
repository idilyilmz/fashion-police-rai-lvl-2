# Explainable AI – Heatmap Visualization with Grad-CAM

## Overview

To improve the transparency of the gender classification model, an explainability technique called **Grad-CAM (Gradient-weighted Class Activation Mapping)** was implemented.

Grad-CAM generates **visual heatmaps** that highlight which regions of an image contribute most to the model’s prediction. This allows us to verify whether the model focuses on relevant facial features rather than irrelevant information such as the background.

This functionality helps to:

* Increase model transparency
* Understand model behavior
* Detect possible bias
* Validate whether the model learns meaningful patterns

---

# What is Grad-CAM?

Grad-CAM is an explainability method designed for **Convolutional Neural Networks (CNNs)**.

The method works by:

1. Computing gradients of the predicted class
2. Using these gradients to weight the feature maps of the last convolutional layer
3. Generating a heatmap that highlights the most influential image regions
4. Overlaying this heatmap on the original image

### Heatmap color interpretation

| Color         | Meaning                        |
| ------------- | ------------------------------ |
| Red / Yellow  | Strong influence on prediction |
| Green         | Medium influence               |
| Blue / Purple | Low influence                  |

---

# Implementation

The following components were implemented in the project:

```
src/
└── backend/
    └── gender_model/
        ├── generate_heatmaps.py
        ├── gradcam.py
        ├── model.py
        ├── params.yaml
        └── train.py
```

### train_model.py

Responsible for:

* Training the gender classification model
* Using a **ResNet18 architecture**
* Saving the trained model
* Loading the model for inference

The trained model is saved in:

```
models/gender_model.pth
```

---

### gradcam.py

This file implements the **Grad-CAM algorithm**.

Responsibilities include:

* Hooking into the final convolutional layer (`layer4`)
* Capturing gradients and activations
* Computing the class activation map
* Normalizing the heatmap

---

### generate_heatmaps.py

This script automatically processes images from the **test_images** folder.

Steps performed:

1. Load the trained model
2. Predict the class (Male / Female)
3. Compute Grad-CAM heatmap
4. Overlay the heatmap on the original image
5. Save the resulting image
6. Store prediction results in a CSV file

Output files are stored in:

```
reports/heatmaps/
```

Example output:

```
reports/
└── heatmaps/
    ├── 1_heatmap.jpg
    ├── 2_heatmap.jpg
    ├── 3_heatmap.jpg
    ├── ...
    ├── 10_heatmap.jpg
    └── predictions.csv
```

---

# How to Generate Heatmaps

## Step 1 – Train the model

Run:

```
python src/backend/gender_model/train.py
```

This generates the trained model file:

```
models/gender_model.pth
```

---

## Step 2 – Add test images

Place images inside the following folder:

```
tests/
└── samples/
    └── test_images/
```

Example:

```
test_images/
├── 1.jpg
├── 2.jpg
├── 3.png
├── ...
```

---

## Step 3 – Generate heatmaps

Run the script:

```
python src/backend/gender_model/generate_heatmaps.py
```

The script will:

* Predict the gender
* Generate Grad-CAM heatmaps
* Save the results

Example console output:

```
3.png -> Female (99.99%) | saved as 3_heatmap.jpg
4.jpeg -> Female (100.00%) | saved as 4_heatmap.jpg
5.jpg -> Female (100.00%) | saved as 5_heatmap.jpg
6.png -> Male (96.72%) | saved as 6_heatmap.jpg
```

---

# Example Results

Below are examples of generated heatmaps.

*(Insert some of the generated heatmaps here)*

The heatmaps show that the model focuses mainly on:

* Jawline
* Nose
* Eyes
* Mouth
* Facial structure

These are relevant facial features, indicating that the model bases its predictions on meaningful information rather than background artifacts.

<img src="../reports/heatmaps/3_heatmap.jpg" width="250">
<img src="../reports/heatmaps/4_heatmap.jpg" width="250">
<img src="../reports/heatmaps/5_heatmap.jpg" width="250">
<img src="../reports/heatmaps/6_heatmap.jpg" width="250">

---

# Prediction Results

The script also generates a file:

```
reports/heatmaps/predictions.csv
```

This file contains:

| filename | predicted_class | confidence | heatmap_file  |
| -------- | --------------- | ---------- | ------------- |
| 1.jpg    | Female          | 0.9998     | 1_heatmap.jpg |
| 2.jpg    | Male            | 0.9821     | 2_heatmap.jpg |

This allows further analysis of model predictions.

---

# Validation of Model Behavior

The Grad-CAM heatmaps demonstrate that the model:

* Focuses primarily on **facial regions**
* Does not rely on background patterns
* Uses **structural facial features** to make predictions

This confirms that the model learns meaningful patterns.

---


# Conclusion

Grad-CAM provides a clear visual explanation of how the gender classification model makes decisions.

By visualizing important image regions, we gain:

* Better model transparency
* Improved validation of learned features
* Greater trust in the AI system

Explainability techniques like Grad-CAM are essential for evaluating and understanding machine learning models.
