# Inference / Segmentation Prediction

## Overview

The inference module allows a user to upload a single image and receive a predicted segmentation mask in return. This makes it easy to evaluate the trained segmentation model on new images without needing to run the full training pipeline.

The uploaded image is automatically preprocessed to be compatible with the model (resizing, normalization, tensor conversion). The model then generates a predicted mask, which is visualized either as a standalone colored mask or as an overlay on top of the original image.

## Key Components

### 1. Predictor (`src/segmentation/predictor.py`)

The predictor handles all model-related logic: preprocessing, loading, and inference.

#### `pre_process(image_bytes, config)`
Opens an image from raw bytes, resizes it to the configured input size, normalizes it, and converts it to a PyTorch tensor. Returns both the tensor and the original PIL image (used later for overlay visualization).

#### `load_model(config)`
Loads the trained model from the checkpoint path defined in config. The model is loaded once at startup and reused for all subsequent requests. Sets the model to evaluation mode automatically.

#### `predict(tensor)`
Runs the preprocessed tensor through the model and returns the predicted segmentation mask as a 2D numpy array where each value is a class index.

#### Usage
```python
from src.segmentation.predictor import pre_process, load_model, predict

config = yaml.safe_load(open("src/segmentation/inference_config.yaml"))

load_model(config)
tensor, original_image = pre_process(image_bytes, config)
mask_array = predict(tensor)
```

---

### 2. Visualizer (`src/segmentation/visualizer.py`)

The visualizer converts the raw mask array into viewable images.

#### `mask_to_image(mask_array)`
Converts the raw integer mask into a colored RGB image where each class is assigned a distinct color.

#### `overlay_mask(original_image, mask_image, alpha=0.5)`
Blends the colored mask on top of the original image. The `alpha` parameter controls transparency (0 = invisible, 1 = fully opaque). The mask is resized to match the original image resolution using nearest-neighbour interpolation to preserve class boundaries.

#### Class Colors

| Class Index | Class Name | Color |
|---|---|---|
| 0 | background | Black |
| 1 | upper_body | Red |
| 2 | lower_body | Blue |
| 3 | full_body | Orange |
| 4 | shoes | Green |
| 5 | accessories | Purple |
| 6 | skin | Peach |
| 7 | hair | Teal |
| 8 | other | Grey |

#### Usage
```python
from src.segmentation.visualizer import mask_to_image, overlay_mask

mask_image = mask_to_image(mask_array)
overlay_image = overlay_mask(original_image, mask_image, alpha=0.5)
```

---

### 3. API Endpoint (`api/predict.py`)

Exposes the inference functionality over HTTP so any client can upload an image and receive results.

#### Route
```
POST /predict
```

#### Accepts
- `multipart/form-data` with a single file field named `file`
- Supported types: `image/jpeg`, `image/png`, `image/webp`, `image/bmp`

#### Returns
A JSON response with two base64-encoded PNG strings:
```json
{
  "mask": "<base64 encoded PNG of the segmentation mask>",
  "overlay": "<base64 encoded PNG of the mask overlaid on the original image>"
}
```

#### Example curl request
```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@/path/to/your/image.jpg" \
  -o result.json
```

---

### 4. Config (`src/segmentation/inference_config.yaml`)
```yaml
inference:
  checkpoint: checkpoints/best_model.pth
  input_size: [256, 256]
  normalize_mean: [0.485, 0.456, 0.406]
  normalize_std: [0.229, 0.224, 0.225]

model:
  num_classes: 9
```

| Field | Description |
|---|---|
| `checkpoint` | Path to the trained model weights, relative to project root |
| `input_size` | Image dimensions the model expects as input |
| `normalize_mean` | Per-channel mean used during normalization (ImageNet values) |
| `normalize_std` | Per-channel standard deviation used during normalization (ImageNet values) |
| `num_classes` | Number of segmentation classes the model was trained on |

---

## Directory Structure
```
studio-rai-group-project-HX1R/
├── main.py                               # Starts the FastAPI server, loads model on startup
├── checkpoints/
│   └── best_model.pth                    # Trained model weights
├── api/
│   ├── __init__.py
│   └── predict.py                        # POST /predict endpoint
└── src/
    └── segmentation/
        ├── predictor.py                  # Preprocessing, model loading, inference
        ├── visualizer.py                 # Mask and overlay visualization
        └── inference_config.yaml         # Inference configuration
```

---

## Testing

Run the predictor tests with:
```bash
pytest tests/test_predictor.py
```

The test suite verifies:
- `pre_process()` returns a tensor of the correct shape `(1, 3, 512, 512)`
- `pre_process()` returns a float32 tensor
- Normalized values are no longer in the `[0, 255]` range
- `load_model()` returns a non-null model
- Calling `load_model()` twice returns the same object (singleton)
- The model is in evaluation mode after loading
- `predict()` returns a 2D numpy array
- The mask shape matches the configured input size
- All class indices in the mask are within the valid range `(0-8)`
- The mask dtype is `int8`

---

## Running the Server

Start the server from the project root:
```bash
cd studio-rai-group-project-HX1R
python main.py
```

The server starts on `http://0.0.0.0:8000`. You should see:
```
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000
```

To interactively test the `/predict` endpoint without any frontend, open:
```
http://localhost:8000/docs
```

This opens the automatic FastAPI documentation page where you can upload an image and inspect the response directly in the browser.

---

## Dependencies

| Package | Purpose |
|---|---|
| `torch` | Model inference and tensor operations |
| `torchvision` | DeepLabV3 model architecture and image transforms |
| `Pillow` | Image loading, resizing, and visualization |
| `fastapi` | HTTP API framework |
| `uvicorn` | ASGI server for running FastAPI |
| `python-multipart` | Required for file upload support in FastAPI |
| `PyYAML` | Loading inference config |
| `numpy` | Mask array manipulation |