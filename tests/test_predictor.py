import io
import sys
import os
import pytest
import numpy as np
import src.model.segmentation.predictor as predictor_module
from unittest.mock import patch, MagicMock

from PIL import Image

# make sure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.model.segmentation.predictor import pre_process, load_model, predict, _resolve_segmentation_model_path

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

# -- load_model (gemockt, geen checkpoint nodig) --

def make_fake_checkpoint():
    """Maakt een nep checkpoint dict zoals predictor.py verwacht."""
    from src.model.segmentation.model import get_model
    model = get_model(num_classes=9)
    return {"model_state_dict": model.state_dict()}

def fake_exists(self):
    # self is the Path instance
    if "best_model_20260316_183413.pth" in self.name:
        return True
    return False

def test_load_model_returns_something():
    with patch("src.model.segmentation.predictor.torch.load", return_value=make_fake_checkpoint()), \
         patch("src.model.segmentation.predictor.Path.exists", autospec=True, side_effect=fake_exists):
        model = load_model(CONFIG)
    assert model is not None

def test_load_model_is_singleton():
    with patch("src.model.segmentation.predictor.torch.load", return_value=make_fake_checkpoint()), \
         patch("src.model.segmentation.predictor.Path.exists", autospec=True, side_effect=fake_exists):
        model1 = load_model(CONFIG)
        model2 = load_model(CONFIG)
    assert model1 is model2

def test_load_model_is_in_eval_mode():
    with patch("src.model.segmentation.predictor.torch.load", return_value=make_fake_checkpoint()), \
         patch("src.model.segmentation.predictor.Path.exists", autospec=True, side_effect=fake_exists):
        model = load_model(CONFIG)
    assert not model.training

def test_resolve_model_path_allows_both_names():
    # As long as it doesn't raise FileNotFoundError for these names, we consider them allowed.
    with patch("src.model.segmentation.predictor.Path.exists", return_value=False):
        # We need Path.exists() to be False for preferred and checkpoint to test the name validation alone
        _resolve_segmentation_model_path("checkpoints/segmentation_model/best.pt")
        _resolve_segmentation_model_path("checkpoints/segmentation_model/best_model_20260316_183413.pth")
    
    with pytest.raises(FileNotFoundError, match="must be best.pt or best_model_20260316_183413.pth"):
        with patch("src.model.segmentation.predictor.Path.exists", return_value=False):
            _resolve_segmentation_model_path("checkpoints/segmentation_model/invalid_name.pth")

# -- predict (gemockt) --

@pytest.fixture
def predicted_mask():
    image_bytes = make_dummy_image_bytes()
    tensor, _ = pre_process(image_bytes, CONFIG)
    with patch("src.model.segmentation.predictor.torch.load", return_value=make_fake_checkpoint()), \
         patch("src.model.segmentation.predictor.Path.exists", autospec=True, side_effect=fake_exists):
        load_model(CONFIG)
    mask_array, _ = predict(tensor)
    return mask_array