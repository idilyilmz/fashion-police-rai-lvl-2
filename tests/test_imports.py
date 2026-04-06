"""Smoke tests: verify that all critical modules can be imported without errors."""

def test_fastapi_importable():
    """Verify that FastAPI can be imported."""
    import fastapi  # noqa: F401

def test_torch_importable():
    """Verify that PyTorch can be imported."""
    import torch  # noqa: F401

def test_torchvision_importable():
    """Verify that torchvision can be imported."""
    import torchvision  # noqa: F401

def test_cv2_importable():
    """Verify that OpenCV can be imported."""
    import cv2  # noqa: F401

def test_albumentations_importable():
    """Verify that Albumentations can be imported."""
    import albumentations  # noqa: F401
