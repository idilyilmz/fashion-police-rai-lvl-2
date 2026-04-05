"""Tests: verify that the FastAPI app and /predict endpoint respond correctly."""

import io
import pytest
import torch
import numpy as np
from unittest.mock import patch, MagicMock
from PIL import Image
from unittest.mock import patch
from fastapi.testclient import TestClient


def make_fake_model():
    """Returns a mock model in eval mode that outputs a plausible segmentation tensor."""
    mock_model = MagicMock()
    mock_model.eval.return_value = mock_model
    # /predict will call model(input) — return a fake segmentation output
    fake_output = torch.zeros(1, 9, 128, 128)  # (batch, num_classes, H, W)
    mock_model.return_value = {"out": fake_output}
    return mock_model


@pytest.fixture
def client():
    """Import the FastAPI app and return a test client with mocked model."""

    fake_model = make_fake_model()

    with patch("main.load_model", return_value=fake_model), \
         patch("src.model.segmentation.predictor._model", fake_model), \
         patch("src.model.segmentation.predictor._device", "cpu"):
        from main import app
        with TestClient(app) as c:
            yield c


def test_health_endpoint(client):

    """A basic health check: the app must respond with 200."""

    response = client.get("/health")
    assert response.status_code == 200, f"Expected status code 200, got {response.status_code}"


def test_predict_returns_json(client):

    """The /predict endpoint must return a JSON response, not crash."""

    # Create a small fake image to send
    img = Image.new("RGB", (128, 128), color="red")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    response = client.post("/predict", files={"file": ("test.png", buf, "image/png")})
    assert response.status_code == 200
    assert "application/json" in response.headers["content-type"]