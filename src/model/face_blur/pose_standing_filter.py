from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Any

import numpy as np


# COCO keypoint indices used by Ultralytics pose models.
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_HIP = 11
RIGHT_HIP = 12
LEFT_KNEE = 13
RIGHT_KNEE = 14
LEFT_ANKLE = 15
RIGHT_ANKLE = 16


@lru_cache(maxsize=2)
def _get_pose_model(model_name: str):
    try:
        from ultralytics import YOLO  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "YOLO pose standing filter requires ultralytics. Install it with: pip install ultralytics"
        ) from exc

    return YOLO(model_name)


@dataclass(slots=True)
class PoseStandingFilterConfig:
    model_name: str = "yolo11n-pose.pt"
    detection_confidence: float = 0.25
    keypoint_confidence: float = 0.25
    min_leg_angle_deg: float = 130.0
    min_body_height_ratio: float = 0.45
    device: str | None = None


@dataclass(slots=True)
class PoseStandingThrottleConfig:
    min_interval_seconds: float = 0.25


def _midpoint(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    return (p1 + p2) / 2.0


def _angle_degrees(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba = a - b
    bc = c - b

    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return 0.0

    cosine = float(np.dot(ba, bc) / (norm_ba * norm_bc))
    cosine = max(-1.0, min(1.0, cosine))
    return math.degrees(math.acos(cosine))


def _extract_keypoint_xy_conf(
    keypoints_xy: np.ndarray,
    keypoints_conf: np.ndarray,
    idx: int,
) -> tuple[np.ndarray, float]:
    x, y = keypoints_xy[idx]
    conf = keypoints_conf[idx]
    return np.array([float(x), float(y)], dtype=np.float32), float(conf)


def is_standing_pose(
    keypoints_xy: np.ndarray,
    keypoints_conf: np.ndarray,
    keypoint_confidence: float,
    min_leg_angle_deg: float,
    min_body_height_ratio: float,
) -> bool:
    def is_valid(idx: int) -> bool:
        _, conf = _extract_keypoint_xy_conf(keypoints_xy, keypoints_conf, idx)
        return conf >= keypoint_confidence

    # Torso anchors must be reliable.
    torso_required = [LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP]
    if not all(is_valid(idx) for idx in torso_required):
        return False

    l_shoulder, _ = _extract_keypoint_xy_conf(keypoints_xy, keypoints_conf, LEFT_SHOULDER)
    r_shoulder, _ = _extract_keypoint_xy_conf(keypoints_xy, keypoints_conf, RIGHT_SHOULDER)
    l_hip, _ = _extract_keypoint_xy_conf(keypoints_xy, keypoints_conf, LEFT_HIP)
    r_hip, _ = _extract_keypoint_xy_conf(keypoints_xy, keypoints_conf, RIGHT_HIP)
    l_knee, _ = _extract_keypoint_xy_conf(keypoints_xy, keypoints_conf, LEFT_KNEE)
    r_knee, _ = _extract_keypoint_xy_conf(keypoints_xy, keypoints_conf, RIGHT_KNEE)
    l_ankle, _ = _extract_keypoint_xy_conf(keypoints_xy, keypoints_conf, LEFT_ANKLE)
    r_ankle, _ = _extract_keypoint_xy_conf(keypoints_xy, keypoints_conf, RIGHT_ANKLE)

    shoulder_mid = _midpoint(l_shoulder, r_shoulder)
    hip_mid = _midpoint(l_hip, r_hip)
    valid_left_leg = is_valid(LEFT_HIP) and is_valid(LEFT_KNEE) and is_valid(LEFT_ANKLE)
    valid_right_leg = is_valid(RIGHT_HIP) and is_valid(RIGHT_KNEE) and is_valid(RIGHT_ANKLE)

    left_leg_ok = False
    right_leg_ok = False
    if valid_left_leg:
        left_leg_angle = _angle_degrees(l_hip, l_knee, l_ankle)
        left_leg_ok = (left_leg_angle >= min_leg_angle_deg) and (l_hip[1] < l_knee[1] < l_ankle[1])
    if valid_right_leg:
        right_leg_angle = _angle_degrees(r_hip, r_knee, r_ankle)
        right_leg_ok = (right_leg_angle >= min_leg_angle_deg) and (r_hip[1] < r_knee[1] < r_ankle[1])

    leg_ok = left_leg_ok or right_leg_ok
    if not leg_ok:
        return False

    ankle_ys: list[float] = []
    if valid_left_leg:
        ankle_ys.append(float(l_ankle[1]))
    if valid_right_leg:
        ankle_ys.append(float(r_ankle[1]))
    if not ankle_ys:
        return False

    lowest_ankle_y = max(ankle_ys)
    vertical_order_ok = shoulder_mid[1] < hip_mid[1] < lowest_ankle_y

    body_height = float(lowest_ankle_y - shoulder_mid[1])
    shoulder_width = float(np.linalg.norm(r_shoulder - l_shoulder))
    if shoulder_width < 1e-6:
        shoulder_width = 1.0
    body_height_ratio = body_height / shoulder_width
    height_ok = body_height_ratio >= min_body_height_ratio

    return bool(vertical_order_ok and leg_ok and height_ok)


class YoloPoseStandingFilter:
    def __init__(self, config: PoseStandingFilterConfig | None = None):
        self.config = config or PoseStandingFilterConfig()

    def frame_has_standing_person(self, frame_bgr: np.ndarray) -> bool:
        if frame_bgr is None or frame_bgr.size == 0:
            return False

        model = _get_pose_model(self.config.model_name)
        results = model.predict(
            source=frame_bgr,
            conf=self.config.detection_confidence,
            classes=[0],
            device=self.config.device,
            verbose=False,
        )

        if not results:
            return False

        result = results[0]
        boxes = getattr(result, "boxes", None)
        keypoints = getattr(result, "keypoints", None)

        if boxes is None or keypoints is None:
            return False
        if boxes.xyxy is None or len(boxes.xyxy) == 0:
            return False
        if getattr(keypoints, "xy", None) is None:
            return False

        classes = boxes.cls.cpu().numpy() if boxes.cls is not None else np.zeros(len(boxes.xyxy), dtype=np.float32)
        kpts_xy = keypoints.xy.cpu().numpy()
        kpts_conf = (
            keypoints.conf.cpu().numpy()
            if keypoints.conf is not None
            else np.ones((len(kpts_xy), 17), dtype=np.float32)
        )

        for idx in range(len(kpts_xy)):
            cls_id = int(classes[idx]) if idx < len(classes) else 0
            if cls_id != 0:
                continue

            if is_standing_pose(
                kpts_xy[idx],
                kpts_conf[idx],
                keypoint_confidence=self.config.keypoint_confidence,
                min_leg_angle_deg=self.config.min_leg_angle_deg,
                min_body_height_ratio=self.config.min_body_height_ratio,
            ):
                return True

        return False


class TimedStandingPoseEvaluator:
    """Evaluate standing posture on a throttled interval and cache the last result."""

    def __init__(
        self,
        filter_config: PoseStandingFilterConfig | None = None,
        throttle_config: PoseStandingThrottleConfig | None = None,
    ):
        self._standing_filter = YoloPoseStandingFilter(filter_config)
        self._throttle = throttle_config or PoseStandingThrottleConfig()
        self._last_eval_monotonic = -1.0
        self._last_result = False
        self._last_error: str | None = None

    def evaluate(self, frame_bgr: np.ndarray, now_monotonic: float, force: bool = False) -> bool:
        if not force and self._last_eval_monotonic >= 0.0:
            elapsed = now_monotonic - self._last_eval_monotonic
            if elapsed < self._throttle.min_interval_seconds:
                return self._last_result

        try:
            self._last_result = self._standing_filter.frame_has_standing_person(frame_bgr)
            self._last_error = None
        except Exception as exc:  # pragma: no cover - runtime safety
            self._last_result = False
            self._last_error = str(exc)

        self._last_eval_monotonic = now_monotonic
        return self._last_result

    @property
    def last_result(self) -> bool:
        return self._last_result

    @property
    def last_error(self) -> str | None:
        return self._last_error
