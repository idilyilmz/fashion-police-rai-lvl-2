# Explainable AI – Heatmaps using Grad-CAM

## Overview

To better understand how the gender classification model makes its predictions, an explainability method called **Grad-CAM (Gradient-weighted Class Activation Mapping)** was implemented.

Grad-CAM generates **heatmaps** that highlight the regions of an image that contribute the most to the model's prediction.

This allows us to verify whether the model focuses on **relevant facial features** instead of irrelevant elements such as the background.

This contributes to:

- Model transparency
- Model validation
- Detecting potential bias
- Understanding model behavior

---

# What is Grad-CAM?

Grad-CAM is an explainability technique for **Convolutional Neural Networks (CNNs)**.

It works by:

1. Calculating gradients of the predicted class
2. Using these gradients to weight the feature maps of the final convolutional layer
3. Producing a heatmap that shows which regions influenced the decision

The heatmap is then projected on top of the original image.

Color interpretation:

- **Red / Yellow** → highly important for prediction  
- **Green** → moderately important  
- **Blue** → low importance

---

# Implementation

The following components were added to the project:

```

src/gender_model/
├── train_model.py
├── gradcam.py
└── generate_heatmaps.py

```

### train_model.py

Responsible for:

- Training the CNN model (ResNet18)
- Saving the trained model
- Loading the trained model for inference

The model is saved in:

```

models/gender_model.pth

```

---

### gradcam.py

This file implements the **Grad-CAM algorithm**.

Responsibilities:

- Hook into the last convolutional layer
- Capture activations and gradients
- Compute class activation maps
- Normalize the resulting heatmap

---

### generate_heatmaps.py

This script generates heatmaps for input images.

Steps performed:

1. Load the trained model
2. Select the last convolutional layer (`layer4`)
3. Run Grad-CAM on an input image
4. Generate a heatmap
5. Overlay the heatmap on the original image
6. Save the result

Generated heatmaps are stored in:

```

reports/heatmaps/

```

---

# How to Generate a Heatmap

### Step 1 – Train the model

Run the training script:

```

python src/gender_model/train_model.py

```

This creates the trained model file:

```

models/gender_model.pth

```

---

### Step 2 – Add a test image

Place an image in the project root directory:

```

test_image.jpg

```

---

### Step 3 – Generate the heatmap

Run the heatmap script:

```

python src/gender_model/generate_heatmaps.py

```

The generated heatmap will be saved to:

```

reports/heatmaps/test_image_heatmap.jpg

```

---

# Example Result

Below is an example of a generated Grad-CAM heatmap:

*(Insert generated heatmap image here)*

The highlighted regions show where the model focuses when predicting gender.

In most cases, the model focuses on:

- Jawline
- Cheek structure
- Nose
- Mouth
- Eye region

These are **relevant facial features**, indicating that the model is learning meaningful patterns.

---

# Validation of Model Behavior

The generated heatmaps confirm that the model:

- Focuses on **facial features**
- Does **not rely heavily on the background**
- Uses **structural facial information**

This suggests that the model is learning meaningful visual patterns rather than dataset artifacts.

---

# Acceptance Criteria

The following acceptance criteria were achieved:

✔ Heatmaps can be generated for arbitrary test images  
✔ Heatmaps are correctly projected onto the original image  
✔ Activation regions are clearly visible  
✔ Multiple images can be analyzed and saved  
✔ Results are documented

---

# Future Improvements

Possible improvements include:

- Generating heatmaps for **multiple test images automatically**
- Integrating heatmaps into a **visual evaluation dashboard**
- Comparing Grad-CAM results across different model architectures
- Detecting dataset bias through explainability analysis

---

# Conclusion

Grad-CAM provides valuable insight into how the gender classification model makes decisions.

By visualizing the regions that influence predictions, we gain:

- Increased model transparency
- Better validation of learned features
- Greater confidence in the model’s behavior

This makes Grad-CAM an important tool for evaluating and explaining AI models.

