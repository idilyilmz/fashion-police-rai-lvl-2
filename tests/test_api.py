"""Tests: verify that the FastAPI app and /predict endpoint respond correctly."""

import io
import pytest
from PIL import Image
from fastapi.testclient import TestClient


@pytest.fixture
def client():

    """Import the FastAPI app and return a test client."""

    from main import app
    with TestClient(app) as c:  # 'with' triggers lifespan startup/shutdown
        yield c


def test_health_endpoint(client):

    """A basic health check: the app must respond with 200."""

    response = client.get("/health")
    assert response.status_code == 200, f"Expected status code 200, got {response.status_code}"


def test_predict_returns_json(client):

    """The /predict endpoint must return a JSON response, not crash."""

    img = Image.new("RGB", (128, 128), color=(255, 255, 255))  # tuple, not string
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)

    response = client.post(
        "/predict",
        files={"file": ("test.jpg", buf, "image/jpeg")}
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")