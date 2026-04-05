from functools import lru_cache
from typing import Iterable
import math

import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError:  # pragma: no cover - optional runtime dependency
    mp = None

# ========== Lenient mode (live display) ==========
MIN_DETECTION_CONFIDENCE = 0.3
MIN_STANDING_ASPECT_RATIO = 1.35
MIN_STANDING_HEIGHT_PX = 120
POSE_MIN_VISIBILITY = 0.5  # Landmark visibility threshold
STANDING_KNEE_ANGLE_MIN = 148.0  # Min knee angle to accept (degrees, 180=fully extended)
TORSO_VERTICAL_RATIO_MIN = 1.25  # Torso must be more vertical than horizontal
LEG_EXTENSION_MIN = 0.18  # Min vertical leg stretch (normalized to frame height)
HIP_TO_KNEE_MIN = 0.05  # Min upper leg length
KNEE_TO_ANKLE_MIN = 0.05  # Min lower leg length

# ========== Strict mode (save gate) ==========
# Used when actually saving frames to dataset; requires straighter legs and better visibility.
STRICT_POSE_MIN_VISIBILITY = 0.57
STRICT_STANDING_KNEE_ANGLE_MIN = 152.0  # Straighter knees required for save
STRICT_TORSO_VERTICAL_RATIO_MIN = 1.35
STRICT_LEG_EXTENSION_MIN = 0.20
STRICT_HIP_TO_KNEE_MIN = 0.06
STRICT_KNEE_TO_ANKLE_MIN = 0.06

# ========== Setup quality gates ==========
# Ensures person is fully visible in frame (not cropped at top/sides).
STRICT_MIN_BBOX_HEIGHT_RATIO = 0.35  # Person must take up at least 35% of frame height
STRICT_MIN_BBOX_BOTTOM_RATIO = 0.75  # Person's bottom must be in lower 75% of frame (not cropped)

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
    min_visibility: float | None = None,
    strict: bool = False,
) -> bool:
    """Classify standing posture from pose landmarks."""

    if strict:
        visibility_threshold = STRICT_POSE_MIN_VISIBILITY if min_visibility is None else min_visibility
        knee_angle_threshold = STRICT_STANDING_KNEE_ANGLE_MIN
        torso_ratio_threshold = STRICT_TORSO_VERTICAL_RATIO_MIN
        leg_extension_threshold = STRICT_LEG_EXTENSION_MIN
        hip_to_knee_threshold = STRICT_HIP_TO_KNEE_MIN
        knee_to_ankle_threshold = STRICT_KNEE_TO_ANKLE_MIN
    else:
        visibility_threshold = POSE_MIN_VISIBILITY if min_visibility is None else min_visibility
        knee_angle_threshold = STANDING_KNEE_ANGLE_MIN
        torso_ratio_threshold = TORSO_VERTICAL_RATIO_MIN
        leg_extension_threshold = LEG_EXTENSION_MIN
        hip_to_knee_threshold = HIP_TO_KNEE_MIN
        knee_to_ankle_threshold = KNEE_TO_ANKLE_MIN

    left_shoulder = _point_from_landmarks(landmarks, LEFT_SHOULDER, visibility_threshold)
    right_shoulder = _point_from_landmarks(landmarks, RIGHT_SHOULDER, visibility_threshold)
    left_hip = _point_from_landmarks(landmarks, LEFT_HIP, visibility_threshold)
    right_hip = _point_from_landmarks(landmarks, RIGHT_HIP, visibility_threshold)

    if not all([left_shoulder, right_shoulder, left_hip, right_hip]):
        return False

    shoulder_mid = _average_point(left_shoulder, right_shoulder)
    hip_mid = _average_point(left_hip, right_hip)
    torso_dx = abs(shoulder_mid[0] - hip_mid[0])
    torso_dy = abs(shoulder_mid[1] - hip_mid[1])
    torso_is_vertical = torso_dy >= (torso_dx * torso_ratio_threshold)

    left_knee = _point_from_landmarks(landmarks, LEFT_KNEE, visibility_threshold)
    right_knee = _point_from_landmarks(landmarks, RIGHT_KNEE, visibility_threshold)
    left_ankle = _point_from_landmarks(landmarks, LEFT_ANKLE, visibility_threshold)
    right_ankle = _point_from_landmarks(landmarks, RIGHT_ANKLE, visibility_threshold)

    leg_checks: list[bool] = []
    if left_hip and left_knee and left_ankle:
        angle = _angle_degrees((left_hip.x, left_hip.y), (left_knee.x, left_knee.y), (left_ankle.x, left_ankle.y))
        leg_extension = left_ankle.y - left_hip.y
        upper_leg = left_knee.y - left_hip.y
        lower_leg = left_ankle.y - left_knee.y
        leg_checks.append(
            angle >= knee_angle_threshold
            and left_ankle.y > left_knee.y > left_hip.y
            and leg_extension >= leg_extension_threshold
            and upper_leg >= hip_to_knee_threshold
            and lower_leg >= knee_to_ankle_threshold
        )

    if right_hip and right_knee and right_ankle:
        angle = _angle_degrees((right_hip.x, right_hip.y), (right_knee.x, right_knee.y), (right_ankle.x, right_ankle.y))
        leg_extension = right_ankle.y - right_hip.y
        upper_leg = right_knee.y - right_hip.y
        lower_leg = right_ankle.y - right_knee.y
        leg_checks.append(
            angle >= knee_angle_threshold
            and right_ankle.y > right_knee.y > right_hip.y
            and leg_extension >= leg_extension_threshold
            and upper_leg >= hip_to_knee_threshold
            and lower_leg >= knee_to_ankle_threshold
        )

    if not leg_checks:
        return False

    if strict and len(leg_checks) >= 2:
        return torso_is_vertical and all(leg_checks)

    return torso_is_vertical and any(leg_checks)


def _pose_detects_standing_person(
    frame_bgr: np.ndarray,
    detections: list[tuple[int, int, int, int, float] | tuple[int, int, int, int]],
    strict: bool = False,
) -> tuple[bool, bool, bool]:
    """Run pose estimation and classify posture.
    
    Returns: (is_standing, saw_landmarks, setup_ok)
    - is_standing: posture classification result
    - saw_landmarks: True if pose detected any landmarks (used to short-circuit bbox fallback)
    - setup_ok: whether landmarks indicate full-body visibility (fallback for when HOG misses bbox)
    """
    pose_estimator = _get_pose_estimator()
    if pose_estimator is None:
        return False, False, False

    # IMPORTANT: Run pose on the full frame (not per-bbox crops).
    # Full-frame is more stable when limbs extend beyond detected bounding box.
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    result = pose_estimator.process(frame_rgb)
    if not result.pose_landmarks:
        return False, False, False

    landmarks = result.pose_landmarks.landmark
    pose_setup_ok = _has_setup_compatible_pose_landmarks(landmarks)
    return is_standing_pose_landmarks(landmarks, strict=strict), True, pose_setup_ok


def _has_setup_compatible_pose_landmarks(landmarks: list) -> bool:
    """Fallback setup quality check when person detector (HOG) misses a box.
    
    When HOG doesn't detect a person but pose finds one, verify the person
    is full-body visible: hips must be in upper 62% and ankles in lower 78%.
    Adjust thresholds (0.62, 0.78) if the framing is too strict/loose.
    """
    left_ankle = _point_from_landmarks(landmarks, LEFT_ANKLE, 0.55)
    right_ankle = _point_from_landmarks(landmarks, RIGHT_ANKLE, 0.55)
    left_hip = _point_from_landmarks(landmarks, LEFT_HIP, 0.55)
    right_hip = _point_from_landmarks(landmarks, RIGHT_HIP, 0.55)

    if not all([left_ankle, right_ankle, left_hip, right_hip]):
        return False

    ankle_y = max(left_ankle.y, right_ankle.y)
    hip_y = (left_hip.y + right_hip.y) / 2.0
    # Tunable thresholds: higher values = stricter full-body visibility requirement
    return ankle_y >= 0.78 and hip_y <= 0.62


def _has_setup_compatible_person_bbox(
    frame_bgr: np.ndarray,
    detections: list[tuple[int, int, int, int, float] | tuple[int, int, int, int]],
    min_height_ratio: float = STRICT_MIN_BBOX_HEIGHT_RATIO,
    min_bottom_ratio: float = STRICT_MIN_BBOX_BOTTOM_RATIO,
) -> bool:
    """Check if at least one person bbox looks like full-body framing for strict save decisions."""

    frame_h = frame_bgr.shape[0]
    if frame_h <= 0:
        return False

    for bbox in detections:
        _, y, _, h = bbox[:4]
        height_ratio = h / float(frame_h)
        bottom_ratio = (y + h) / float(frame_h)

        if height_ratio >= min_height_ratio and bottom_ratio >= min_bottom_ratio:
            return True

    return False


def get_setup_quality_info(
    frame_bgr: np.ndarray,
    detections: Iterable[tuple[int, int, int, int, float] | tuple[int, int, int, int]] | None = None,
) -> dict[str, float | int | bool]:
    """Return setup metrics that indicate if strict full-body framing is likely valid."""

    person_detections = list(detections) if detections is not None else detect_people_bboxes(frame_bgr)
    frame_h = frame_bgr.shape[0] if frame_bgr is not None else 0

    max_height_ratio = 0.0
    max_bottom_ratio = 0.0
    for bbox in person_detections:
        _, y, _, h = bbox[:4]
        if frame_h > 0:
            height_ratio = h / float(frame_h)
            bottom_ratio = (y + h) / float(frame_h)
            max_height_ratio = max(max_height_ratio, height_ratio)
            max_bottom_ratio = max(max_bottom_ratio, bottom_ratio)

    setup_ok = _has_setup_compatible_person_bbox(frame_bgr, person_detections)
    return {
        "person_count": len(person_detections),
        "max_height_ratio": max_height_ratio,
        "max_bottom_ratio": max_bottom_ratio,
        "required_min_height_ratio": STRICT_MIN_BBOX_HEIGHT_RATIO,
        "required_min_bottom_ratio": STRICT_MIN_BBOX_BOTTOM_RATIO,
        "setup_ok": setup_ok,
    }


def frame_has_standing_person(
    frame_bgr: np.ndarray,
    detections: Iterable[tuple[int, int, int, int, float] | tuple[int, int, int, int]] | None = None,
    allow_bbox_fallback: bool = False,
    strict: bool = False,
) -> bool:
    """Classify if frame contains a standing person.
    
    STRATEGY (pose-first with selective fallback):
    1. If pose landmarks detected: use pose landmark angles (most reliable)
    2. If pose runs but finds no landmarks: return False (conservative)
    3. If pose disabled/fails and allow_bbox_fallback=True: use bbox aspect ratio
    4. In strict mode: additionally verify setup quality (full-body framing)
    """
    person_detections = list(detections) if detections is not None else detect_people_bboxes(frame_bgr)

    # ===== Pose-first strategy: prefer landmarks when available ====="
    if _get_pose_estimator() is not None:
        pose_is_standing, saw_pose_landmarks, pose_setup_ok = _pose_detects_standing_person(
            frame_bgr,
            person_detections,
            strict=strict,
        )
        if pose_is_standing:
            # Pose found standing pose. In strict mode, verify full-body framing (setup quality).
            if strict:
                bbox_setup_ok = _has_setup_compatible_person_bbox(frame_bgr, person_detections) if person_detections else False
                if not (bbox_setup_ok or pose_setup_ok):
                    return False  # Pose says standing but framing is too cropped
            return True
        if saw_pose_landmarks:
            # Pose detected landmarks but posture wasn't standing.
            # Do NOT fall back to bbox; pose is more reliable.
            return False
        # Pose couldn't detect landmarks; allow fallback only if explicitly enabled.
        if not allow_bbox_fallback:
            return False

    # ===== Fallback: bbox aspect ratio heuristic (only when pose failed/disabled) ====="
    if not allow_bbox_fallback:
        return False
    
    if not person_detections:
        return False

    bbox_based_standing = any(is_standing_bbox(bbox) for bbox in person_detections)
    if not bbox_based_standing:
        return False

    if strict and not _has_setup_compatible_person_bbox(frame_bgr, person_detections):
        return False  # Person detected but framing is too cropped

    return True
