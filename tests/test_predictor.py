import io
import sys
import os
import pytest
import numpy as np
from PIL import Image

# make sure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.model.segmentation.predictor import pre_process, load_model, predict

import src.model.segmentation.predictor as predictor_module

@pytest.fixture(autouse=True)
def reset_model():
    """Reset singleton between tests to avoid state bleeding."""
    predictor_module._model = None
    predictor_module._device = None
    yield
    predictor_module._model = None
    predictor_module._device = None

CONFIG = {
    "inference": { 
        "checkpoint": "checkpoints/segmentation_model/best_model_20260316_183413.pth",
        "input_size": [512, 512],
        "normalize_mean": [0.485, 0.456, 0.406],
        "normalize_std":  [0.229, 0.224, 0.225],
    },
    "model": {
        "num_classes": 9
    }
}

def make_dummy_image_bytes(width=640, height=480):
    """Creates a dummy RGB image and returns it as bytes."""

    arr = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG")

    return buf.getvalue()

# -- preprocess --

def test_preprocess_output_shape():
    image_bytes = make_dummy_image_bytes()
    tensor, _ = pre_process(image_bytes, CONFIG)

    assert tensor.shape == (1, 3, 512, 512), f"Unexpected shape: {tensor.shape}"

def test_preprocess_retruns_float_tensor():
    import torch

    image_bytes = make_dummy_image_bytes()
    tensor, _ = pre_process(image_bytes, CONFIG)

    assert tensor.dtype == torch.float32

def test_preprocess_normalized_range():
    """Normalized values should not be in [0, 255] range anymore."""

    image_bytes = make_dummy_image_bytes()
    tensor, _ = pre_process(image_bytes, CONFIG)

    assert tensor.min().item() < 1.0
    assert tensor.max().item() < 10.0

# -- load_model --

def test_load_model_returns_something():
    model = load_model(CONFIG)

    assert model is not None

def test_load_model_is_singleton():
    """Calling load_model twice should return the same object."""

    model1 = load_model(CONFIG)
    model2 = load_model(CONFIG)

    assert model1 is model2

def test_load_model_is_in_eval_mode():
    import torch.nn as nn
    model = load_model(CONFIG)
    assert not model.training, "Model should be in eval mode after load_model()"

# -- predict --

@pytest.fixture
def predicted_mask():
    image_bytes = make_dummy_image_bytes()
    tensor, _ = pre_process(image_bytes, CONFIG)
    load_model(CONFIG)
    return predict(tensor)

def test_predict_returns_numpy_array(predicted_mask):
    assert isinstance(predicted_mask, np.ndarray)

def test_predict_mask_shape(predicted_mask):
    assert predicted_mask.ndim == 2
    assert predicted_mask.shape == (512, 512)

def test_predict_valid_class_indices(predicted_mask):
    assert predicted_mask.min() >= 0
    assert predicted_mask.max() <= 8

def test_predict_dtype(predicted_mask):
    assert predicted_mask.dtype == np.int8
