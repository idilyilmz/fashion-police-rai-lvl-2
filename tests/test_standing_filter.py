import numpy as np
from types import SimpleNamespace

from src.model.face_blur.standing_filter import (
    frame_has_standing_person,
    is_standing_bbox,
    is_standing_pose_landmarks,
)


def _build_landmarks(overrides: dict[int, tuple[float, float]]):
    landmarks = [SimpleNamespace(x=0.5, y=0.5, visibility=0.99) for _ in range(33)]
    for index, (x, y) in overrides.items():
        landmarks[index] = SimpleNamespace(x=x, y=y, visibility=0.99)
    return landmarks


def test_standing_bbox_is_detected_as_standing():
    standing_bbox = (10, 10, 80, 220, 0.95)
    assert is_standing_bbox(standing_bbox) is True


def test_pose_landmarks_detect_standing_person():
    # shoulders above hips, legs extended downwards
    landmarks = _build_landmarks(
        {
            11: (0.45, 0.28),
            12: (0.55, 0.28),
            23: (0.46, 0.48),
            24: (0.54, 0.48),
            25: (0.46, 0.66),
            26: (0.54, 0.66),
            27: (0.46, 0.86),
            28: (0.54, 0.86),
        }
    )
    assert is_standing_pose_landmarks(landmarks) is True


def test_pose_landmarks_detect_sitting_person_as_not_standing():
    # bent knees roughly around hip level
    landmarks = _build_landmarks(
        {
            11: (0.45, 0.30),
            12: (0.55, 0.30),
            23: (0.46, 0.50),
            24: (0.54, 0.50),
            25: (0.58, 0.58),
            26: (0.62, 0.58),
            27: (0.72, 0.62),
            28: (0.76, 0.62),
        }
    )
    assert is_standing_pose_landmarks(landmarks) is False


def test_pose_landmarks_detect_lying_person_as_not_standing():
    # torso mostly horizontal
    landmarks = _build_landmarks(
        {
            11: (0.30, 0.45),
            12: (0.45, 0.46),
            23: (0.55, 0.47),
            24: (0.70, 0.47),
            25: (0.75, 0.48),
            26: (0.80, 0.48),
            27: (0.85, 0.49),
            28: (0.90, 0.49),
        }
    )
    assert is_standing_pose_landmarks(landmarks) is False


def test_sitting_bbox_is_not_detected_as_standing():
    sitting_bbox = (10, 10, 190, 120, 0.95)
    assert is_standing_bbox(sitting_bbox) is False


def test_lying_bbox_is_not_detected_as_standing():
    lying_bbox = (10, 10, 240, 90, 0.95)
    assert is_standing_bbox(lying_bbox) is False


def test_empty_frame_returns_false():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    assert frame_has_standing_person(frame, detections=[]) is False


def test_multiple_people_with_one_standing_returns_true():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    detections = [
        (5, 5, 210, 115, 0.8),   # sitting-like
        (100, 40, 75, 210, 0.9), # standing-like
    ]
    assert frame_has_standing_person(frame, detections=detections) is True
