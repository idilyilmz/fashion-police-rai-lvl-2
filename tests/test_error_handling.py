"""Integration tests: error handling scenarios from docs/research/error-handling-ontwerp.md.

Covers all four foutscenario's uit sectie 4 van het ontwerpdocument:
  1. Model niet geladen         -> POST /predict -> 503 model_not_loaded
  2. Ongeldige afbeelding       -> POST /predict -> 400 invalid_image
  3. Bestand te groot           -> POST /predict -> 413 file_too_large
  4. Server status via health   -> GET  /health  -> model_loaded true/false
"""

import io
import pytest
import torch
from unittest.mock import patch, MagicMock
from PIL import Image
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_fake_model():
    mock_model = MagicMock()
    mock_model.eval.return_value = mock_model
    mock_model.return_value = {"out": torch.zeros(1, 9, 128, 128)}
    return mock_model


def _png_bytes(size=(128, 128)) -> io.BytesIO:
    img = Image.new("RGB", size, color="blue")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def client():
    """App client with a working (mocked) segmentation model."""
    fake_model = _make_fake_model()
    with patch("main.load_model"), \
         patch("src.model.segmentation.predictor._model", fake_model), \
         patch("src.model.segmentation.predictor._device", "cpu"):
        from main import app
        with TestClient(app, raise_server_exceptions=False) as c:
            yield c


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------

class TestHealthEndpoint:
    def test_returns_200(self, client):
        assert client.get("/health").status_code == 200

    def test_model_loaded_true_when_model_present(self, client):
        data = client.get("/health").json()
        assert data["model_loaded"] is True
        assert data["status"] == "ok"

    def test_model_loaded_false_when_model_absent(self, client):
        with patch("src.model.segmentation.predictor._model", None):
            data = client.get("/health").json()
        assert data["model_loaded"] is False
        assert data["status"] == "degraded"


# ---------------------------------------------------------------------------
# /predict — ongeldige invoer
# ---------------------------------------------------------------------------

class TestPredictInvalidInput:
    def test_invalid_content_type_returns_400(self, client):
        """Scenario 2a: niet-ondersteund bestandstype -> 400 invalid_image."""
        buf = io.BytesIO(b"dit is geen afbeelding")
        response = client.post("/predict", files={"file": ("test.txt", buf, "text/plain")})
        assert response.status_code == 400

    def test_invalid_content_type_error_type_field(self, client):
        buf = io.BytesIO(b"x")
        response = client.post("/predict", files={"file": ("f.txt", buf, "text/plain")})
        assert response.json()["type"] == "invalid_image"

    def test_invalid_content_type_has_user_message(self, client):
        buf = io.BytesIO(b"x")
        response = client.post("/predict", files={"file": ("f.txt", buf, "text/plain")})
        assert "user_message" in response.json()

    def test_file_too_large_returns_413(self, client):
        """Scenario 2b: bestand groter dan 10 MB -> 413 file_too_large."""
        large = io.BytesIO(b"x" * (10 * 1024 * 1024 + 1))
        response = client.post("/predict", files={"file": ("big.jpg", large, "image/jpeg")})
        assert response.status_code == 413

    def test_file_too_large_error_type_field(self, client):
        large = io.BytesIO(b"x" * (10 * 1024 * 1024 + 1))
        response = client.post("/predict", files={"file": ("big.jpg", large, "image/jpeg")})
        assert response.json()["type"] == "file_too_large"

    def test_file_too_large_has_user_message(self, client):
        large = io.BytesIO(b"x" * (10 * 1024 * 1024 + 1))
        response = client.post("/predict", files={"file": ("big.jpg", large, "image/jpeg")})
        assert "user_message" in response.json()


# ---------------------------------------------------------------------------
# /predict — model niet geladen
# ---------------------------------------------------------------------------

class TestPredictModelNotLoaded:
    def test_returns_503(self, client):
        """Scenario 1: model niet geladen -> 503 model_not_loaded."""
        buf = _png_bytes()
        with patch("src.backend.api.predict.predict",
                   side_effect=RuntimeError("Model not loaded. Call load_model(config) first.")):
            response = client.post("/predict", files={"file": ("img.png", buf, "image/png")})
        assert response.status_code == 503

    def test_error_type_field(self, client):
        buf = _png_bytes()
        with patch("src.backend.api.predict.predict",
                   side_effect=RuntimeError("Model not loaded.")):
            response = client.post("/predict", files={"file": ("img.png", buf, "image/png")})
        assert response.json()["type"] == "model_not_loaded"

    def test_has_user_message(self, client):
        buf = _png_bytes()
        with patch("src.backend.api.predict.predict",
                   side_effect=RuntimeError("Model not loaded.")):
            response = client.post("/predict", files={"file": ("img.png", buf, "image/png")})
        assert "user_message" in response.json()


# ---------------------------------------------------------------------------
# /predict — happy path
# ---------------------------------------------------------------------------

class TestPredictSuccess:
    def test_valid_image_returns_200(self, client):
        response = client.post("/predict", files={"file": ("img.png", _png_bytes(), "image/png")})
        assert response.status_code == 200

    def test_valid_image_returns_mask_and_overlay(self, client):
        data = client.post(
            "/predict", files={"file": ("img.png", _png_bytes(), "image/png")}
        ).json()
        assert "mask" in data
        assert "overlay" in data


# ---------------------------------------------------------------------------
# Acceptatiecriteria: geen technische stacktraces, Nederlandse user_message
# ---------------------------------------------------------------------------

class TestErrorResponseQuality:
    """Validates the three acceptance criteria from the user story."""

    def _error_response(self, client):
        buf = io.BytesIO(b"x")
        return client.post("/predict", files={"file": ("f.txt", buf, "text/plain")})

    def test_no_traceback_in_response_body(self, client):
        """Foutmeldingen bevatten geen technische stacktraces."""
        body = self._error_response(client).text
        assert "Traceback" not in body
        assert 'File "' not in body

    def test_user_message_is_in_dutch(self, client):
        """user_message is in het Nederlands (bevat verwachte Nederlandse woorden)."""
        msg = self._error_response(client).json()["user_message"]
        dutch_words = {"afbeelding", "verwerkt", "beschikbaar", "groot", "server", "camera"}
        assert any(word in msg.lower() for word in dutch_words), (
            f"user_message lijkt niet Nederlands: {msg!r}"
        )

    def test_app_does_not_crash_on_error(self, client):
        """De applicatie crasht niet bij een fout maar blijft bruikbaar."""
        self._error_response(client)
        # App is still reachable after the error
        assert client.get("/health").status_code == 200
