from functools import lru_cache
from typing import Iterable
import math

import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError:  # pragma: no cover - optional runtime dependency
    mp = None

MIN_DETECTION_CONFIDENCE = 0.3
MIN_STANDING_ASPECT_RATIO = 1.35
MIN_STANDING_HEIGHT_PX = 120
POSE_MIN_VISIBILITY = 0.45
STANDING_KNEE_ANGLE_MIN = 145.0
TORSO_VERTICAL_RATIO_MIN = 1.2
LEG_EXTENSION_MIN = 0.18

LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28


@lru_cache(maxsize=1)
def _get_people_detector() -> cv2.HOGDescriptor:
    detector = cv2.HOGDescriptor()
    detector.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    return detector


@lru_cache(maxsize=1)
def _get_pose_estimator():
    if mp is None:
        return None

    return mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=0,
        min_detection_confidence=0.45,
        min_tracking_confidence=0.45,
    )


def detect_people_bboxes(
    frame_bgr: np.ndarray,
    min_confidence: float = MIN_DETECTION_CONFIDENCE,
) -> list[tuple[int, int, int, int, float]]:
    """Return detected person boxes as (x, y, w, h, confidence)."""

    if frame_bgr is None or frame_bgr.size == 0:
        return []

    detector = _get_people_detector()
    boxes, weights = detector.detectMultiScale(
        frame_bgr,
        winStride=(8, 8),
        padding=(8, 8),
        scale=1.05,
    )

    results: list[tuple[int, int, int, int, float]] = []
    for (x, y, w, h), confidence in zip(boxes, weights):
        score = float(confidence)
        if score < min_confidence:
            continue
        results.append((int(x), int(y), int(w), int(h), score))

    return results


def is_standing_bbox(
    bbox: tuple[int, int, int, int, float] | tuple[int, int, int, int],
    min_aspect_ratio: float = MIN_STANDING_ASPECT_RATIO,
    min_height_px: int = MIN_STANDING_HEIGHT_PX,
) -> bool:
    """Classify a person box as standing using a height/width posture heuristic."""

    x, y, w, h = bbox[:4]
    _ = (x, y)

    if w <= 0 or h <= 0:
        return False

    aspect_ratio = h / float(w)
    return h >= min_height_px and aspect_ratio >= min_aspect_ratio


def _point_from_landmarks(
    landmarks: list,
    index: int,
    min_visibility: float,
):
    if index >= len(landmarks):
        return None

    point = landmarks[index]
    visibility = getattr(point, "visibility", 1.0)
    if visibility < min_visibility:
        return None

    return point


def _average_point(point_a, point_b):
    return ((point_a.x + point_b.x) / 2.0, (point_a.y + point_b.y) / 2.0)


def _angle_degrees(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    ab = (a[0] - b[0], a[1] - b[1])
    cb = (c[0] - b[0], c[1] - b[1])
    dot = (ab[0] * cb[0]) + (ab[1] * cb[1])
    norm_ab = math.hypot(ab[0], ab[1])
    norm_cb = math.hypot(cb[0], cb[1])
    if norm_ab == 0.0 or norm_cb == 0.0:
        return 0.0

    cos_angle = max(-1.0, min(1.0, dot / (norm_ab * norm_cb)))
    return math.degrees(math.acos(cos_angle))


def is_standing_pose_landmarks(
    landmarks: list,
    min_visibility: float = POSE_MIN_VISIBILITY,
) -> bool:
    """Classify standing posture from pose landmarks."""

    left_shoulder = _point_from_landmarks(landmarks, LEFT_SHOULDER, min_visibility)
    right_shoulder = _point_from_landmarks(landmarks, RIGHT_SHOULDER, min_visibility)
    left_hip = _point_from_landmarks(landmarks, LEFT_HIP, min_visibility)
    right_hip = _point_from_landmarks(landmarks, RIGHT_HIP, min_visibility)

    if not all([left_shoulder, right_shoulder, left_hip, right_hip]):
        return False

    shoulder_mid = _average_point(left_shoulder, right_shoulder)
    hip_mid = _average_point(left_hip, right_hip)
    torso_dx = abs(shoulder_mid[0] - hip_mid[0])
    torso_dy = abs(shoulder_mid[1] - hip_mid[1])
    torso_is_vertical = torso_dy >= (torso_dx * TORSO_VERTICAL_RATIO_MIN)

    left_knee = _point_from_landmarks(landmarks, LEFT_KNEE, min_visibility)
    right_knee = _point_from_landmarks(landmarks, RIGHT_KNEE, min_visibility)
    left_ankle = _point_from_landmarks(landmarks, LEFT_ANKLE, min_visibility)
    right_ankle = _point_from_landmarks(landmarks, RIGHT_ANKLE, min_visibility)

    leg_checks: list[bool] = []
    if left_hip and left_knee and left_ankle:
        angle = _angle_degrees((left_hip.x, left_hip.y), (left_knee.x, left_knee.y), (left_ankle.x, left_ankle.y))
        leg_extension = left_ankle.y - left_hip.y
        leg_checks.append(
            angle >= STANDING_KNEE_ANGLE_MIN
            and left_ankle.y > left_knee.y > left_hip.y
            and leg_extension >= LEG_EXTENSION_MIN
        )

    if right_hip and right_knee and right_ankle:
        angle = _angle_degrees((right_hip.x, right_hip.y), (right_knee.x, right_knee.y), (right_ankle.x, right_ankle.y))
        leg_extension = right_ankle.y - right_hip.y
        leg_checks.append(
            angle >= STANDING_KNEE_ANGLE_MIN
            and right_ankle.y > right_knee.y > right_hip.y
            and leg_extension >= LEG_EXTENSION_MIN
        )

    if not leg_checks:
        return False

    return torso_is_vertical and any(leg_checks)


def _bbox_within_frame(frame_bgr: np.ndarray, bbox: tuple[int, int, int, int, float] | tuple[int, int, int, int]):
    frame_h, frame_w = frame_bgr.shape[:2]
    x, y, w, h = bbox[:4]

    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(frame_w, x + w)
    y2 = min(frame_h, y + h)

    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _pose_detects_standing_person(
    frame_bgr: np.ndarray,
    detections: list[tuple[int, int, int, int, float] | tuple[int, int, int, int]],
) -> bool:
    pose_estimator = _get_pose_estimator()
    if pose_estimator is None:
        return False

    for bbox in detections:
        roi_bounds = _bbox_within_frame(frame_bgr, bbox)
        if roi_bounds is None:
            continue

        x1, y1, x2, y2 = roi_bounds
        roi_bgr = frame_bgr[y1:y2, x1:x2]
        if roi_bgr.size == 0:
            continue

        roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
        result = pose_estimator.process(roi_rgb)

        if result.pose_landmarks and is_standing_pose_landmarks(result.pose_landmarks.landmark):
            return True

    return False


def frame_has_standing_person(
    frame_bgr: np.ndarray,
    detections: Iterable[tuple[int, int, int, int, float] | tuple[int, int, int, int]] | None = None,
) -> bool:
    """Return True when at least one detected person appears to be standing."""

    person_detections = list(detections) if detections is not None else detect_people_bboxes(frame_bgr)
    if not person_detections:
        return False

    # Prefer pose landmarks for posture classification. If pose is unavailable,
    # fall back to bbox heuristics to keep the pipeline functional.
    if _pose_detects_standing_person(frame_bgr, person_detections):
        return True

    return any(is_standing_bbox(bbox) for bbox in person_detections)
