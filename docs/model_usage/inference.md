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
Loads the trained model from the checkpoint path defined in config. Uses a module-level singleton (`_model`) so the model is only loaded once — on server startup — and reused for all subsequent requests. Sets the model to evaluation mode automatically.

#### `predict(tensor)`
Runs the preprocessed tensor through the model and returns the predicted segmentation mask as a 2D numpy array where each value is a class index.

#### Usage
```python
from src.segmentation.predictor import pre_process, load_model, predict

config = yaml.safe_load(open("src/segmentation/backend/inference_config.yaml"))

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
- Maximum file size: 10 MB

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

#### Design decisions
- `load_model()` is **not** called inside the request handler. The model is loaded once at server startup via the `lifespan` context manager in `main.py` and reused for all requests.
- The inference config is loaded once at module level (`_config`) rather than on every request.
- A 10 MB file size limit is enforced to prevent memory issues on resource-constrained hardware.

---

### 4. Server (`main.py`)

The FastAPI server uses the modern `lifespan` context manager (replacing the deprecated `@app.on_event("startup")`) to load the model once at startup.

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    with open("src/backend/segmentation/inference_config.yaml") as f:
        config = yaml.safe_load(f)
    load_model(config)
    yield

app = FastAPI(lifespan=lifespan)
```

> **Note:** `reload=False` is set in `uvicorn.run()`. Using `reload=True` causes uvicorn to restart the entire app (including the 464 MB model) on every file change, making startup extremely slow.

---

### 5. Frontend (`frontend/index.html`)

A self-contained HTML/JS frontend that allows users to:

- Upload an image via a file picker
- Preview the original image before running inference
- Run segmentation with a single button click
- View the original image, segmentation mask, and overlay side by side
- Download the mask and overlay as PNG files
- View a color legend mapping each class to its color

The frontend communicates with the backend via a `POST /predict` request using `FormData` and renders the base64-encoded results directly in `<img>` tags.

---

### 6. Config (`src/segmentation/backend/inference_config.yaml`)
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

> **Note:** The checkpoint path must point to an existing `.pth` file. The model is saved under `checkpoints/best_model.pth` or `experiments/run_XXX/best_model.pth` depending on which training run produced it.

---

## Directory Structure
```
studio-rai-group-project-HX1R/
├── main.py                               # Starts the FastAPI server, loads model on startup
├── checkpoints/
│   └── best_model.pth                    # Trained model weights (copy from experiments/run_XXX/)
├── api/
│   ├── __init__.py
│   └── predict.py                        # POST /predict endpoint
├── frontend/
│   └── index.html                        # Upload UI with result display and class legend
└── src/
    └── segmentation/
        ├── predictor.py                  # Preprocessing, model loading, inference
        ├── visualizer.py                 # Mask and overlay visualization
        └── inference_config.yaml         # Inference configuration
```

---

## Dataset

The segmentation model is trained on the **People Clothing Segmentation** dataset from Kaggle:

```
https://www.kaggle.com/datasets/rajkumarl/people-clothing-segmentation
```

### Downloading the dataset

```bash
pip install kaggle

# Place your kaggle.json API token at ~/.kaggle/kaggle.json
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

# Download and extract
mkdir -p dataset/segmentation
kaggle datasets download -d rajkumarl/people-clothing-segmentation -p dataset/segmentation
cd dataset/segmentation
unzip people-clothing-segmentation.zip
```

### Expected structure after extraction

```
dataset/segmentation/
├── png_images/IMAGES/      # 1000 RGB images (img_0001.png ... img_1000.png)
├── png_masks/MASKS/        # 1000 segmentation masks (seg_0001.png ... seg_1000.png)
├── jpeg_images/
├── jpeg_masks/
├── labels.csv
└── splits/                 # Auto-generated by training script
    ├── train.txt
    ├── val.txt
    └── test.txt
```

> **Important:** The dataset extracts into `png_images/IMAGES/` and `png_masks/MASKS/` subfolders. Both `dataset.py` and `dataset_splitter.py` must reference these full paths consistently.

---

## Training

Training is handled separately in `src/segmentation/train.py` and is independent of the inference server.

### Recommended params (`src/segmentation/params.yaml`)

For a machine with a capable GPU:
```yaml
learning_rate: 0.0001
batch_size: 16
num_workers: 6
epochs: 40
optimizer: adam
image_size: 512
num_classes: 9
compute_miou: true
use_class_weights: true
pin_memory: false
persistent_workers: false
prefetch_factor: 1
use_aux_classifier: false
```

For resource-constrained hardware (e.g. Jetson on CPU):
```yaml
learning_rate: 0.0001
batch_size: 2
num_workers: 0
epochs: 15
optimizer: adam
image_size: 128
num_classes: 9
```

### Running training

```bash
python src/segmentation/train.py
```

Best checkpoints are saved to `checkpoints/segmentation_model/` and run artifacts are saved to `src/segmentation/experiments/run_XXX/`.

To continue training from an existing checkpoint, set this in `src/segmentation/params.yaml`:

```yaml
resume_from_checkpoint: "checkpoints/segmentation_model/best_model.pth"
resume_optimizer_state: true
resume_best_val_loss: true
epochs: 10
```

For inference, point `inference_config.yaml` to your preferred checkpoint file.

Example copy command:

```bash
cp checkpoints/segmentation_model/best_model.pth checkpoints/best_model.pth
```

> **Note:** Training on CPU is very slow and may be killed by the OS on low-memory devices due to out-of-memory errors. A GPU is strongly recommended for training.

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
# Activate virtual environment first
source .venv/bin/activate

cd studio-rai-group-project-HX1R
python main.py
```

The server starts on `http://0.0.0.0:8000`. You should see:
```
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000
```

Open `http://localhost:8000` in your browser to use the frontend.

To interactively test the `/predict` endpoint without the frontend, open:
```
http://localhost:8000/docs
```

This opens the automatic FastAPI documentation page where you can upload an image and inspect the response directly in the browser.

### Troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'uvicorn'` | Virtual environment not active | Run `source .venv/bin/activate` first |
| `[Errno 98] address already in use` | Previous server still running | Run `pkill -f "python main.py"` |
| Server loads very slowly | `reload=True` in uvicorn or model loading on every request | Ensure `reload=False` and `load_model()` is only called at startup |
| `Killed` during training | Out of memory on CPU | Reduce `batch_size` to 2, `image_size` to 128, `num_workers` to 0 |
| Mask predicts one class for everything | Model trained for only 1 epoch | Retrain with more epochs on a GPU machine |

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
| `kaggle` | Downloading the dataset from Kaggle |