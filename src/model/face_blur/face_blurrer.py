import threading
from datetime import date, datetime, timezone
from collections import deque

import sys
from pathlib import Path

# Add project root to sys.path so we can run this file directly
project_root = Path(__file__).resolve().parents[3]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import numpy as np
import argparse
import time
import cv2
import yaml

from typing import Optional, Union

from PIL import Image, ImageDraw

from src.model.face_blur.face_recognizer import detect_face_area_and_landmarks, get_face_analyzer, verify_no_faces_recognized
from src.model.face_blur.standing_filter import detect_people_bboxes, get_setup_quality_info
from src.model.face_blur.capture_decision import evaluate_capture_decision_from_flags
from src.model.face_blur.pose_standing_filter import (
	PoseStandingFilterConfig,
	PoseStandingThrottleConfig,
	TimedStandingPoseEvaluator,
	is_standing_pose,
)
from src.model.utils.person_extraction import (
	PersonSample,
	PersonDatasetSelectionConfig,
	create_person_dataset_selection_state,
	detect_people_with_yolo,
	extract_person_samples,
	select_person_detections_for_save,
	persist_person_samples,
)
# ========== Frame filtering configuration ==========
<<<<<<< HEAD
# Strict confirmation: Requires multiple frames in a row to confirm standing (reduces false positives).
# These are tunable parameters - adjust for your use case:
STRICT_CONFIRMATION_WINDOW_SIZE = 4  # Keep last 4 strict evaluations
STRICT_CONFIRMATION_MIN_POSITIVES = 2  # Need 2/4 to be "standing" to save (more lenient = 2/4, stricter = 3/4)
STRICT_EVALUATION_INTERVAL_SECONDS = 0.25  # Check strict mode every 250ms
POSE_EVALUATION_INTERVAL_SECONDS = 0.25  # Run pose inference at most every 250ms unless forced by sampling.
SAVE_INTERVAL_SECONDS = 1.0  # Sample frames every 1 second
SAVE_ALL_SAMPLED_FRAMES_FOR_REVIEW = False  # Disable to save disk space (set True for debugging)
REVIEW_OUTPUT_DIR = "face_blur_review_frames"
POSE_STANDING_MODEL_NAME = "yolo11n-pose.pt"
POSE_STANDING_DETECTION_CONFIDENCE = 0.25
POSE_STANDING_DEVICE = "cpu"
PERSON_EXTRACTION_OVERLAP_IOU_THRESHOLD = 0.30
DRAW_POSE_DEBUG_OVERLAY = True
POSE_DEBUG_OVERLAY_INTERVAL_FRAMES = 3
POSE_DEBUG_KEYPOINT_CONFIDENCE = 0.20
INFO_PANEL_HEIGHT_PX = 78
DATASET_DUPLICATE_IOU_THRESHOLD = 0.45
DATASET_DUPLICATE_COOLDOWN_SECONDS = 35.0
DATASET_DUPLICATE_CENTER_DISTANCE_RATIO = 0.14
DATASET_DUPLICATE_AREA_RATIO_DELTA = 0.45
DATASET_MIN_BBOX_WIDTH_RATIO = 0.14
DATASET_MIN_BBOX_HEIGHT_RATIO = 0.38
DATASET_MIN_BBOX_WIDTH_PX = 150
DATASET_MIN_BBOX_HEIGHT_PX = 300
=======
# Runtime tuning comes from config/camera_person_extraction.yaml.
# Keep only minimal safety fallbacks in _load_camera_runtime_config.
>>>>>>> 7db7da890ff937407b9e82fb41facb52a9b6fb1f

DATASET_CREATION_RUNS_FOLDER = "dataset_creation_runs"
DEFAULT_CAMERA_CONFIG_PATH = project_root / "config" / "camera_person_extraction.yaml"


def _as_bool(value: object) -> bool:
	if isinstance(value, bool):
		return value
	if isinstance(value, str):
		normalized = value.strip().lower()
		if normalized in {"true", "1", "yes", "y", "on"}:
			return True
		if normalized in {"false", "0", "no", "n", "off"}:
			return False
	return bool(value)


def _load_camera_runtime_config(config_path: Path = DEFAULT_CAMERA_CONFIG_PATH) -> dict[str, object]:
	"""Load runtime camera settings from YAML with sane fallbacks."""

	defaults: dict[str, object] = {
		"model": "yolo11n-pose.pt",
		"conf": 0.45,
		"device": "cpu",
		"overlap_iou_threshold": 0.80,
		"min_stable_frames_before_save": 3,
		"track_timeout_seconds": 30.0,
		"min_detection_width": 100,
		"min_detection_height": 200,
		"standing_only": True,
		"standing_eval_interval_frames": 2,
		"standing_keypoint_confidence": 0.35,
		"standing_min_leg_angle_deg": 130.0,
		"standing_min_body_height_ratio": 0.45,
		"strict_confirmation_window_size": 4,
		"strict_confirmation_min_positives": 2,
		"strict_evaluation_interval_seconds": 0.25,
		"pose_evaluation_interval_seconds": 0.25,
		"save_interval_seconds": 1.0,
		"save_all_sampled_frames_for_review": False,
		"review_output_dir": "face_blur_review_frames",
		"draw_pose_debug_overlay": True,
		"pose_debug_overlay_interval_frames": 3,
		"pose_debug_keypoint_confidence": 0.20,
		"info_panel_height_px": 78,
		"dataset_duplicate_iou_threshold": 0.45,
		"dataset_duplicate_cooldown_seconds": 35.0,
		"dataset_duplicate_center_distance_ratio": 0.14,
		"dataset_duplicate_area_ratio_delta": 0.45,
		"dataset_min_bbox_width_ratio": 0.08,
		"dataset_min_bbox_height_ratio": 0.24,
		"dataset_min_bbox_width_px": 90,
		"dataset_min_bbox_height_px": 180,
	}

	if not config_path.exists():
		return defaults

	try:
		with config_path.open("r", encoding="utf-8") as f:
			loaded = yaml.safe_load(f) or {}
	except Exception:
		return defaults

	if not isinstance(loaded, dict):
		return defaults

	merged = dict(defaults)
	merged.update(loaded)

	return {
		"model": str(merged["model"]),
		"conf": float(merged["conf"]),
		"device": merged.get("device", "cpu"),
		"overlap_iou_threshold": float(merged["overlap_iou_threshold"]),
		"min_stable_frames_before_save": max(1, int(merged["min_stable_frames_before_save"])),
		"track_timeout_seconds": float(merged["track_timeout_seconds"]),
		"min_detection_width": max(1, int(merged["min_detection_width"])),
		"min_detection_height": max(1, int(merged["min_detection_height"])),
		"standing_only": _as_bool(merged["standing_only"]),
		"standing_eval_interval_frames": max(1, int(merged["standing_eval_interval_frames"])),
		"standing_keypoint_confidence": float(merged["standing_keypoint_confidence"]),
		"standing_min_leg_angle_deg": float(merged["standing_min_leg_angle_deg"]),
		"standing_min_body_height_ratio": float(merged["standing_min_body_height_ratio"]),
		"strict_confirmation_window_size": max(1, int(merged["strict_confirmation_window_size"])),
		"strict_confirmation_min_positives": max(1, int(merged["strict_confirmation_min_positives"])),
		"strict_evaluation_interval_seconds": max(0.01, float(merged["strict_evaluation_interval_seconds"])),
		"pose_evaluation_interval_seconds": max(0.01, float(merged["pose_evaluation_interval_seconds"])),
		"save_interval_seconds": max(0.05, float(merged["save_interval_seconds"])),
		"save_all_sampled_frames_for_review": _as_bool(merged["save_all_sampled_frames_for_review"]),
		"review_output_dir": str(merged["review_output_dir"]),
		"draw_pose_debug_overlay": _as_bool(merged["draw_pose_debug_overlay"]),
		"pose_debug_overlay_interval_frames": max(1, int(merged["pose_debug_overlay_interval_frames"])),
		"pose_debug_keypoint_confidence": float(merged["pose_debug_keypoint_confidence"]),
		"info_panel_height_px": max(0, int(merged["info_panel_height_px"])),
		"dataset_duplicate_iou_threshold": float(merged["dataset_duplicate_iou_threshold"]),
		"dataset_duplicate_cooldown_seconds": max(0.0, float(merged["dataset_duplicate_cooldown_seconds"])),
		"dataset_duplicate_center_distance_ratio": max(0.0, float(merged["dataset_duplicate_center_distance_ratio"])),
		"dataset_duplicate_area_ratio_delta": max(0.0, float(merged["dataset_duplicate_area_ratio_delta"])),
		"dataset_min_bbox_width_ratio": max(0.0, float(merged["dataset_min_bbox_width_ratio"])),
		"dataset_min_bbox_height_ratio": max(0.0, float(merged["dataset_min_bbox_height_ratio"])),
		"dataset_min_bbox_width_px": max(1, int(merged["dataset_min_bbox_width_px"])),
		"dataset_min_bbox_height_px": max(1, int(merged["dataset_min_bbox_height_px"])),
	}



def get_face_areas(model, np_image) -> list:
	rgb_image = cv2.cvtColor(np_image, cv2.COLOR_BGR2RGB)
	_, face_areas, _ = detect_face_area_and_landmarks(model, rgb_image)
	return face_areas

def apply_blur(np_image, face_areas: list, file_path: Path, output_dir: Path, save_frame_to_disk: bool = True):
	rgb_image = cv2.cvtColor(np_image, cv2.COLOR_BGR2RGB)
	image = Image.fromarray(rgb_image)
	image_censor = ImageDraw.Draw(image)

	for left, top, right, bottom in face_areas:
		# Ensure coordinates are in the correct order for PIL
		x0, x1 = min(left, right), max(left, right)
		y0, y1 = min(top, bottom), max(top, bottom)
		image_censor.rectangle([(x0, y0), (x1, y1)], fill="black")

	if save_frame_to_disk:
		output_path = output_dir / f"Uploaded - {file_path.stem}.png"
		image.save(output_path)

	return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def save_review_frame(np_image, frame_name: str, review_output_dir: str, subfolder: str = "raw"):
	"""Save sampled frames for later manual review of correct/incorrect decisions."""

	output_dir = Path(__file__).resolve().parents[3] / review_output_dir / subfolder
	output_dir.mkdir(parents=True, exist_ok=True)
	output_path = output_dir / f"{frame_name}.png"
	cv2.imwrite(str(output_path), np_image)


def _detection_is_standing_pose(
	detection: dict[str, object],
	keypoint_confidence: float = 0.25,
	min_leg_angle_deg: float = 130.0,
	min_body_height_ratio: float = 0.45,
) -> bool:
	keypoints_xy = detection.get("keypoints_xy")
	if keypoints_xy is None:
		return False

	keypoints_conf = detection.get("keypoints_conf")
	keypoints_xy_np = np.asarray(keypoints_xy)
	if keypoints_xy_np.ndim != 2 or keypoints_xy_np.shape[0] < 17:
		return False

	if keypoints_conf is None:
		keypoints_conf_np = np.ones((keypoints_xy_np.shape[0],), dtype=np.float32)
	else:
		keypoints_conf_np = np.asarray(keypoints_conf)

	if keypoints_conf_np.ndim != 1 or keypoints_conf_np.shape[0] < 17:
		return False

	return is_standing_pose(
		keypoints_xy=keypoints_xy_np,
		keypoints_conf=keypoints_conf_np,
		keypoint_confidence=keypoint_confidence,
		min_leg_angle_deg=min_leg_angle_deg,
		min_body_height_ratio=min_body_height_ratio,
	)


def _draw_pose_debug_overlay(
	frame_bgr: np.ndarray,
	detections: list[dict[str, object]],
	standing_keypoint_confidence: float,
	standing_min_leg_angle_deg: float,
	standing_min_body_height_ratio: float,
	keypoint_conf_threshold: float,
) -> np.ndarray:
	output = frame_bgr.copy()

	for idx, detection in enumerate(detections, start=1):
		bbox_raw = detection.get("bbox")
		if bbox_raw is None or len(bbox_raw) != 4:
			continue

		x1, y1, x2, y2 = [int(v) for v in bbox_raw]
		is_standing = _detection_is_standing_pose(
			detection,
			keypoint_confidence=standing_keypoint_confidence,
			min_leg_angle_deg=standing_min_leg_angle_deg,
			min_body_height_ratio=standing_min_body_height_ratio,
		)
		box_color = (0, 220, 0) if is_standing else (0, 0, 220)
		cv2.rectangle(output, (x1, y1), (x2, y2), box_color, 2)

		label = f"P{idx} standing={'Y' if is_standing else 'N'}"
		cv2.putText(
			output,
			label,
			(x1, max(20, y1 - 8)),
			cv2.FONT_HERSHEY_SIMPLEX,
			0.5,
			box_color,
			2,
			cv2.LINE_AA,
		)

		keypoints_xy = detection.get("keypoints_xy")
		if keypoints_xy is None:
			continue

		kpts_xy = np.asarray(keypoints_xy)
		kpts_conf = detection.get("keypoints_conf")
		if kpts_conf is None:
			kpts_conf_np = np.ones((kpts_xy.shape[0],), dtype=np.float32)
		else:
			kpts_conf_np = np.asarray(kpts_conf)

		for kp_idx in range(min(len(kpts_xy), len(kpts_conf_np))):
			if float(kpts_conf_np[kp_idx]) < keypoint_conf_threshold:
				continue
			px, py = int(kpts_xy[kp_idx][0]), int(kpts_xy[kp_idx][1])
			cv2.circle(output, (px, py), 3, (255, 200, 0), -1, cv2.LINE_AA)

	return output


def _select_primary_detection(
	detections: list[dict[str, object]],
	frame_shape: tuple[int, ...],
) -> dict[str, object] | None:
	"""Pick one main person detection, favoring central and larger boxes."""

	if not detections:
		return None

	frame_h, frame_w = frame_shape[:2]
	center_x = frame_w * 0.5
	center_y = frame_h * 0.5
	max_center_dist = max((center_x ** 2 + center_y ** 2) ** 0.5, 1.0)
	max_area = max(1, frame_w * frame_h)

	def score(det: dict[str, object]) -> float:
		bbox = det.get("bbox")
		if bbox is None or len(bbox) != 4:
			return -1e9

		x1, y1, x2, y2 = [int(v) for v in bbox]
		w = max(1, x2 - x1)
		h = max(1, y2 - y1)
		area_norm = (w * h) / max_area

		cx = (x1 + x2) * 0.5
		cy = (y1 + y2) * 0.5
		dist_norm = (((cx - center_x) ** 2 + (cy - center_y) ** 2) ** 0.5) / max_center_dist

		# Higher is better: prefer central persons, then larger crops.
		return (1.35 * area_norm) - (0.85 * dist_norm)

	return max(detections, key=score)


def _bbox_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
	ax1, ay1, ax2, ay2 = box_a
	bx1, by1, bx2, by2 = box_b

	inter_x1 = max(ax1, bx1)
	inter_y1 = max(ay1, by1)
	inter_x2 = min(ax2, bx2)
	inter_y2 = min(ay2, by2)

	inter_w = max(0, inter_x2 - inter_x1)
	inter_h = max(0, inter_y2 - inter_y1)
	inter_area = inter_w * inter_h

	if inter_area <= 0:
		return 0.0

	area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
	area_b = max(1, (bx2 - bx1) * (by2 - by1))
	union = max(1, area_a + area_b - inter_area)
	return float(inter_area / union)


def _is_recent_duplicate_bbox(
	bbox: tuple[int, int, int, int],
	recent_saved_bboxes: deque[tuple[float, tuple[int, int, int, int]]],
	now_monotonic: float,
	cooldown_seconds: float,
	iou_threshold: float,
<<<<<<< HEAD
=======
	center_distance_ratio_threshold: float,
	area_ratio_delta_threshold: float,
>>>>>>> 7db7da890ff937407b9e82fb41facb52a9b6fb1f
	frame_shape: tuple[int, ...],
) -> bool:
	frame_h, frame_w = frame_shape[:2]
	frame_diag = max((frame_w ** 2 + frame_h ** 2) ** 0.5, 1.0)
	x1, y1, x2, y2 = bbox
	center_x = (x1 + x2) * 0.5
	center_y = (y1 + y2) * 0.5
	area = max(1.0, float((x2 - x1) * (y2 - y1)))

	for saved_time, saved_bbox in recent_saved_bboxes:
		if (now_monotonic - saved_time) > cooldown_seconds:
			continue
		sx1, sy1, sx2, sy2 = saved_bbox
		saved_center_x = (sx1 + sx2) * 0.5
		saved_center_y = (sy1 + sy2) * 0.5
		saved_area = max(1.0, float((sx2 - sx1) * (sy2 - sy1)))

		center_dist_ratio = (
			(((center_x - saved_center_x) ** 2 + (center_y - saved_center_y) ** 2) ** 0.5)
			/ frame_diag
		)
		area_ratio_delta = abs(area - saved_area) / max(area, saved_area)

		if _bbox_iou(bbox, saved_bbox) >= iou_threshold:
			return True
		if (
<<<<<<< HEAD
			center_dist_ratio <= DATASET_DUPLICATE_CENTER_DISTANCE_RATIO
			and area_ratio_delta <= DATASET_DUPLICATE_AREA_RATIO_DELTA
=======
			center_dist_ratio <= center_distance_ratio_threshold
			and area_ratio_delta <= area_ratio_delta_threshold
>>>>>>> 7db7da890ff937407b9e82fb41facb52a9b6fb1f
		):
			return True
	return False


def _filter_detections_by_min_bbox_size(
	detections: list[dict[str, object]],
	frame_shape: tuple[int, ...],
	min_width_ratio: float,
	min_height_ratio: float,
	min_width_px: int,
	min_height_px: int,
) -> list[dict[str, object]]:
	frame_h, frame_w = frame_shape[:2]
	required_w = max(int(frame_w * min_width_ratio), int(min_width_px))
	required_h = max(int(frame_h * min_height_ratio), int(min_height_px))

	filtered: list[dict[str, object]] = []
	for det in detections:
		bbox_raw = det.get("bbox")
		if bbox_raw is None or len(bbox_raw) != 4:
			continue
		x1, y1, x2, y2 = [int(v) for v in bbox_raw]
		if (x2 - x1) < required_w or (y2 - y1) < required_h:
			continue
		filtered.append(det)

	return filtered


def _compose_frame_with_info_panel(
	frame_bgr: np.ndarray,
	status_text: str,
	status_color: tuple[int, int, int],
	setup_text: str,
	setup_color: tuple[int, int, int],
	panel_height: int,
) -> np.ndarray:
	h, w = frame_bgr.shape[:2]
	canvas = np.zeros((h + panel_height, w, 3), dtype=np.uint8)
	canvas[:panel_height, :] = (24, 24, 24)
	canvas[panel_height:, :] = frame_bgr

	if status_text:
		cv2.putText(
			canvas,
			status_text,
			(12, 30),
			cv2.FONT_HERSHEY_SIMPLEX,
			0.72,
			status_color,
			2,
			cv2.LINE_AA,
		)
	if setup_text:
		cv2.putText(
			canvas,
			setup_text,
			(12, 62),
			cv2.FONT_HERSHEY_SIMPLEX,
			0.62,
			setup_color,
			2,
			cv2.LINE_AA,
		)

	return canvas

class WebcamStream:
	"""Captures a webcam or video stream and applies real-time face blurring to every frame."""

	def __init__(self, camera_source: Union[int, str] = 0):
		self.camera_source = camera_source
		self.capture = None
		self.capture_lock = threading.RLock()
		self._writer = None
		self._fps: float = 30.0
		self._processed_frames_per_second = 50
		self.model = get_face_analyzer()
		self.model_lock = threading.Lock()
		self.latest_frame = None
		self.stop_requested = False
		self.current_frame_for_eval = None
		self.eval_thread = None
		self.status_text = ""
		self.status_color = (255, 255, 255)
		self.setup_text = ""
		self.setup_color = (255, 255, 255)
		self.disable_standing = False
		self._debug_frame_counter = 0
		self._last_pose_overlay_detections: list[dict[str, object]] = []
		self.last_error: str | None = None
		self._is_streaming = False
		self.preferred_width = 640
		self.preferred_height = 480
		self.dataset_mode = False
		self.run_stop_face_verification = False
<<<<<<< HEAD
=======
		self.runtime_config = _load_camera_runtime_config()
>>>>>>> 7db7da890ff937407b9e82fb41facb52a9b6fb1f

	def _release_capture_locked(self):
		if self.capture is not None:
			try:
				self.capture.release()
			except Exception:
				pass
			self.capture = None

	def _open_capture_locked(self, width: int | None = None, height: int | None = None):
		# Ensure no stale handle survives before opening a new one.
		self._release_capture_locked()

		preferred_w = int(width if width is not None else self.preferred_width)
		preferred_h = int(height if height is not None else self.preferred_height)
		# Stable fallback set for USB cams on Raspberry Pi.
		resolution_attempts: list[tuple[int, int]] = [(preferred_w, preferred_h)]
		if (preferred_w, preferred_h) != (640, 480):
			resolution_attempts.append((640, 480))
		if (preferred_w, preferred_h) != (1280, 720):
			resolution_attempts.append((1280, 720))

		last_error: str | None = None
		for attempt_idx, (target_width, target_height) in enumerate(resolution_attempts, start=1):
			if sys.platform.startswith("linux"):
				cap = cv2.VideoCapture(self.camera_source, cv2.CAP_V4L2)
			elif sys.platform == "win32":
				cap = None
				# On Windows, external USB cameras are often more stable/accessible via DirectShow.
				for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
					candidate = cv2.VideoCapture(self.camera_source, backend)
					if candidate.isOpened():
						cap = candidate
						break
					candidate.release()
				if cap is None:
					cap = cv2.VideoCapture(self.camera_source)
			else:
				cap = cv2.VideoCapture(self.camera_source)

			if not cap.isOpened():
				cap.release()
				last_error = f"Unable to open camera source: {self.camera_source}"
				time.sleep(0.08)
				continue

			# Request MJPG (avoid heavy YUYV bandwidth on USB/V4L2).
			cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
			cap.set(cv2.CAP_PROP_FRAME_WIDTH, target_width)
			cap.set(cv2.CAP_PROP_FRAME_HEIGHT, target_height)
			cap.set(cv2.CAP_PROP_FPS, 30)

			# CAP_PROP_BUFFERSIZE is unreliable on some V4L2 drivers; keep best-effort only.
			try:
				cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
			except Exception:
				pass

			ok = False
			for _ in range(14):
				ret, _ = cap.read()
				if ret:
					ok = True
					break
				time.sleep(0.04)

			if ok:
				self.capture = cap
				fps = self.capture.get(cv2.CAP_PROP_FPS)
				self._fps = fps if fps and fps > 0 else 30.0
				self.preferred_width = target_width
				self.preferred_height = target_height
				return

			cap.release()
			last_error = (
				"Camera opened but failed to read frames "
				f"(attempt {attempt_idx} {target_width}x{target_height}, possible USB/V4L2 instability)."
			)
			time.sleep(0.10)

		raise RuntimeError(last_error or "Failed to initialize camera capture.")

	def _recover_capture_after_read_failure_locked(self) -> bool:
		"""Try a lightweight capture reopen after transient V4L2 read failures."""

		try:
			self._open_capture_locked(width=self.preferred_width, height=self.preferred_height)
			return True
		except Exception:
			return False

	def _run_evaluation_loop(self, run_output_dir):
		cfg = self.runtime_config
		start_time = time.monotonic()
		next_save_time = start_time
		next_strict_eval_time = start_time
		strict_confirmation_history: deque[bool] = deque(
			maxlen=int(cfg["strict_confirmation_window_size"])
		)
		last_strict_standing_confirmed = False
		selection_state = create_person_dataset_selection_state()
		recent_saved_bboxes: deque[tuple[float, tuple[int, int, int, int]]] = deque(maxlen=128)
		if self.dataset_mode:
			selection_config = PersonDatasetSelectionConfig(
<<<<<<< HEAD
				min_detection_width=96,
				min_detection_height=170,
				min_stable_frames_before_save=1,
				track_timeout_seconds=30.0,
				overlap_iou_threshold=PERSON_EXTRACTION_OVERLAP_IOU_THRESHOLD,
				# Global standing gate already controls should_save; avoid second-pass false negatives.
				standing_only=False,
				standing_keypoint_confidence=0.25,
				standing_min_leg_angle_deg=130.0,
				standing_min_body_height_ratio=0.45,
			)
		else:
			selection_config = PersonDatasetSelectionConfig(
				min_detection_width=140,
				min_detection_height=220,
				min_stable_frames_before_save=8,
				track_timeout_seconds=30.0,
				overlap_iou_threshold=PERSON_EXTRACTION_OVERLAP_IOU_THRESHOLD,
				standing_only=True,
				standing_keypoint_confidence=0.25,
				standing_min_leg_angle_deg=130.0,
				standing_min_body_height_ratio=0.45,
=======
				min_detection_width=int(cfg["min_detection_width"]),
				min_detection_height=int(cfg["min_detection_height"]),
				min_stable_frames_before_save=int(cfg["min_stable_frames_before_save"]),
				track_timeout_seconds=float(cfg["track_timeout_seconds"]),
				overlap_iou_threshold=float(cfg["overlap_iou_threshold"]),
				# Global standing gate already controls should_save; avoid second-pass false negatives.
				standing_only=False,
				standing_keypoint_confidence=float(cfg["standing_keypoint_confidence"]),
				standing_min_leg_angle_deg=float(cfg["standing_min_leg_angle_deg"]),
				standing_min_body_height_ratio=float(cfg["standing_min_body_height_ratio"]),
			)
		else:
			selection_config = PersonDatasetSelectionConfig(
				min_detection_width=int(cfg["min_detection_width"]),
				min_detection_height=int(cfg["min_detection_height"]),
				min_stable_frames_before_save=int(cfg["min_stable_frames_before_save"]),
				track_timeout_seconds=float(cfg["track_timeout_seconds"]),
				overlap_iou_threshold=float(cfg["overlap_iou_threshold"]),
				standing_only=bool(cfg["standing_only"]),
				standing_keypoint_confidence=float(cfg["standing_keypoint_confidence"]),
				standing_min_leg_angle_deg=float(cfg["standing_min_leg_angle_deg"]),
				standing_min_body_height_ratio=float(cfg["standing_min_body_height_ratio"]),
>>>>>>> 7db7da890ff937407b9e82fb41facb52a9b6fb1f
			)
		pose_evaluator = TimedStandingPoseEvaluator(
			filter_config=PoseStandingFilterConfig(
				model_name=str(cfg["model"]),
				detection_confidence=float(cfg["conf"]),
				keypoint_confidence=float(cfg["standing_keypoint_confidence"]),
				min_leg_angle_deg=float(cfg["standing_min_leg_angle_deg"]),
				min_body_height_ratio=float(cfg["standing_min_body_height_ratio"]),
				device=cfg["device"],
			),
			throttle_config=PoseStandingThrottleConfig(
				min_interval_seconds=float(cfg["pose_evaluation_interval_seconds"]),
			),
		)
		last_setup_info = {
			"setup_ok": False,
			"person_count": 0,
			"max_height_ratio": 0.0,
			"max_bottom_ratio": 0.0,
			"required_min_height_ratio": 0.0,
			"required_min_bottom_ratio": 0.0,
		}
		pose_eval_frame_index = 0
		
		while not self.stop_requested:
			if self.current_frame_for_eval is None:
				time.sleep(0.01)
				continue
				
			# Grab the latest frame to evaluate
			frame = self.current_frame_for_eval.copy()
			
			now = time.monotonic()
			should_sample_frame = now >= next_save_time
			should_run_strict_eval = now >= next_strict_eval_time
			should_run_pose_eval = (
				(pose_eval_frame_index % int(cfg["standing_eval_interval_frames"])) == 0
			)
			should_force_pose_eval = should_run_pose_eval or should_sample_frame
			should_refresh_setup_info = should_run_strict_eval or should_sample_frame

			# Force a fresh pose result for strict eval or when a sample decision is due.
			live_standing_candidate = pose_evaluator.evaluate(
				frame,
				now_monotonic=now,
				force=should_force_pose_eval,
			)
			pose_eval_frame_index += 1

			if should_refresh_setup_info:
				detections = detect_people_bboxes(frame)
				setup_info = get_setup_quality_info(frame, detections=detections)
				last_setup_info = setup_info
			else:
				setup_info = last_setup_info

			decision = evaluate_capture_decision_from_flags(
				confirmation_history=strict_confirmation_history,
				should_sample_frame=should_sample_frame,
				should_run_strict_eval=should_run_strict_eval,
				last_strict_standing_confirmed=last_strict_standing_confirmed,
				window_size=int(cfg["strict_confirmation_window_size"]),
				min_positives=int(cfg["strict_confirmation_min_positives"]),
				live_standing_candidate=live_standing_candidate,
				strict_standing_result=live_standing_candidate,
			)
			last_strict_standing_confirmed = decision.last_strict_standing_confirmed
			if should_run_strict_eval:
				next_strict_eval_time = now + float(cfg["strict_evaluation_interval_seconds"])

			should_save = decision.should_save
			
			# Safely update the shared UI parameters 
			self.status_text = decision.status_text
			self.status_color = decision.status_color
			self.setup_text = (
				f"Setup: {'OK' if setup_info['setup_ok'] else 'Adjust'} | "
				f"people={setup_info['person_count']} "
				f"h={setup_info['max_height_ratio']:.2f}/{setup_info['required_min_height_ratio']:.2f} "
				f"b={setup_info['max_bottom_ratio']:.2f}/{setup_info['required_min_bottom_ratio']:.2f}"
			)
			self.setup_color = (0, 180, 0) if setup_info["setup_ok"] else (0, 140, 255)

			if should_sample_frame:
				sample_name = f"Live Video - {format(date.today())} - {time.strftime('%H-%M-%S')}"
				if should_save:
					print(
						"Sample approved: standing confirmed by "
						f"{int(cfg['strict_confirmation_min_positives'])}/"
						f"{int(cfg['strict_confirmation_window_size'])} strict window check."
					)

					frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
					try:
						detections = detect_people_with_yolo(
							frame=frame_rgb,
<<<<<<< HEAD
							model_name=POSE_STANDING_MODEL_NAME,
							confidence=POSE_STANDING_DETECTION_CONFIDENCE,
							device=POSE_STANDING_DEVICE,
=======
							model_name=str(cfg["model"]),
							confidence=float(cfg["conf"]),
							device=cfg["device"],
>>>>>>> 7db7da890ff937407b9e82fb41facb52a9b6fb1f
							use_tracking=True,
							include_keypoints=True,
						)
					except Exception as exc:
						print(f"Dataset detection failed, skipping sample: {exc}")
						detections = []
					selection = select_person_detections_for_save(
						detections=detections,
						frame_shape=frame_rgb.shape,
						state=selection_state,
						now_monotonic=time.monotonic(),
						config=selection_config,
					)

					detections_to_crop = selection.detections_to_save
					if self.dataset_mode and not detections_to_crop:
						# Tracking IDs can be missing when tracker fallback is active.
						# Keep dataset capture working by using filtered person boxes.
						detections_to_crop = list(selection.filtered_detections)
					if self.dataset_mode and detections_to_crop:
						detections_to_crop = _filter_detections_by_min_bbox_size(
							detections=detections_to_crop,
							frame_shape=frame_rgb.shape,
<<<<<<< HEAD
							min_width_ratio=DATASET_MIN_BBOX_WIDTH_RATIO,
							min_height_ratio=DATASET_MIN_BBOX_HEIGHT_RATIO,
							min_width_px=DATASET_MIN_BBOX_WIDTH_PX,
							min_height_px=DATASET_MIN_BBOX_HEIGHT_PX,
=======
							min_width_ratio=float(cfg["dataset_min_bbox_width_ratio"]),
							min_height_ratio=float(cfg["dataset_min_bbox_height_ratio"]),
							min_width_px=int(cfg["dataset_min_bbox_width_px"]),
							min_height_px=int(cfg["dataset_min_bbox_height_px"]),
>>>>>>> 7db7da890ff937407b9e82fb41facb52a9b6fb1f
						)
					if self.dataset_mode and detections_to_crop:
						now_for_dedupe = time.monotonic()
						# Expire old entries first.
						while recent_saved_bboxes and (
							now_for_dedupe - recent_saved_bboxes[0][0]
<<<<<<< HEAD
						) > DATASET_DUPLICATE_COOLDOWN_SECONDS:
=======
						) > float(cfg["dataset_duplicate_cooldown_seconds"]):
>>>>>>> 7db7da890ff937407b9e82fb41facb52a9b6fb1f
							recent_saved_bboxes.popleft()

						filtered_to_crop: list[dict[str, object]] = []
						for det in detections_to_crop:
							bbox_raw = det.get("bbox")
							if bbox_raw is None or len(bbox_raw) != 4:
								continue
							bbox = tuple(int(v) for v in bbox_raw)
							if _is_recent_duplicate_bbox(
								bbox=bbox,
								recent_saved_bboxes=recent_saved_bboxes,
								now_monotonic=now_for_dedupe,
<<<<<<< HEAD
								cooldown_seconds=DATASET_DUPLICATE_COOLDOWN_SECONDS,
								iou_threshold=DATASET_DUPLICATE_IOU_THRESHOLD,
=======
								cooldown_seconds=float(cfg["dataset_duplicate_cooldown_seconds"]),
								iou_threshold=float(cfg["dataset_duplicate_iou_threshold"]),
								center_distance_ratio_threshold=float(cfg["dataset_duplicate_center_distance_ratio"]),
								area_ratio_delta_threshold=float(cfg["dataset_duplicate_area_ratio_delta"]),
>>>>>>> 7db7da890ff937407b9e82fb41facb52a9b6fb1f
								frame_shape=frame_rgb.shape,
							):
								continue
							filtered_to_crop.append(det)
						detections_to_crop = filtered_to_crop

					samples = extract_person_samples(
						frame=frame_rgb,
						detections=detections_to_crop,
						metadata={
							"source": "webcam",
							"timestamp": datetime.now(timezone.utc).isoformat(),
						},
					)

					for sample in samples:
						crop_bgr = cv2.cvtColor(sample.cropped_image, cv2.COLOR_RGB2BGR)
						with self.model_lock:
							face_areas = get_face_areas(self.model, crop_bgr)
						blurred_bgr = apply_blur(
							crop_bgr,
							face_areas,
							Path(sample_name),
							output_dir=run_output_dir,
							save_frame_to_disk=False,
						)
						sample.cropped_image = cv2.cvtColor(blurred_bgr, cv2.COLOR_BGR2RGB)

					records, _ = persist_person_samples(
						samples=samples,
						output_dir=run_output_dir,
						image_stem=sample_name.replace(" ", "_"),
						default_source="webcam",
						default_timestamp=datetime.now(timezone.utc).isoformat(),
						sample_cooldown_seconds=0.0,
					)
					if self.dataset_mode and len(records) == 0:
						fallback_samples: list[PersonSample] = []
						fallback_candidates = _filter_detections_by_min_bbox_size(
							detections=selection.filtered_detections,
							frame_shape=frame_rgb.shape,
<<<<<<< HEAD
							min_width_ratio=DATASET_MIN_BBOX_WIDTH_RATIO,
							min_height_ratio=DATASET_MIN_BBOX_HEIGHT_RATIO,
							min_width_px=DATASET_MIN_BBOX_WIDTH_PX,
							min_height_px=DATASET_MIN_BBOX_HEIGHT_PX,
=======
							min_width_ratio=float(cfg["dataset_min_bbox_width_ratio"]),
							min_height_ratio=float(cfg["dataset_min_bbox_height_ratio"]),
							min_width_px=int(cfg["dataset_min_bbox_width_px"]),
							min_height_px=int(cfg["dataset_min_bbox_height_px"]),
>>>>>>> 7db7da890ff937407b9e82fb41facb52a9b6fb1f
						)
						fallback_detection = _select_primary_detection(fallback_candidates, frame_rgb.shape)
						if fallback_detection is not None:
							fallback_bbox_raw = fallback_detection.get("bbox")
							if fallback_bbox_raw is not None and len(fallback_bbox_raw) == 4:
								fallback_bbox = tuple(int(v) for v in fallback_bbox_raw)
								now_for_fallback = time.monotonic()
								if _is_recent_duplicate_bbox(
									bbox=fallback_bbox,
									recent_saved_bboxes=recent_saved_bboxes,
									now_monotonic=now_for_fallback,
<<<<<<< HEAD
									cooldown_seconds=DATASET_DUPLICATE_COOLDOWN_SECONDS,
									iou_threshold=DATASET_DUPLICATE_IOU_THRESHOLD,
=======
									cooldown_seconds=float(cfg["dataset_duplicate_cooldown_seconds"]),
									iou_threshold=float(cfg["dataset_duplicate_iou_threshold"]),
									center_distance_ratio_threshold=float(cfg["dataset_duplicate_center_distance_ratio"]),
									area_ratio_delta_threshold=float(cfg["dataset_duplicate_area_ratio_delta"]),
>>>>>>> 7db7da890ff937407b9e82fb41facb52a9b6fb1f
									frame_shape=frame_rgb.shape,
								):
									fallback_detection = None
						if fallback_detection is not None:
							fallback_samples = extract_person_samples(
								frame=frame_rgb,
								detections=[fallback_detection],
								metadata={
									"source": "webcam",
									"timestamp": datetime.now(timezone.utc).isoformat(),
									"note": "fallback_primary_detection_on_green_check",
								},
							)
						if fallback_samples:
							for fallback_sample in fallback_samples:
								crop_bgr = cv2.cvtColor(fallback_sample.cropped_image, cv2.COLOR_RGB2BGR)
								with self.model_lock:
									crop_face_areas = get_face_areas(self.model, crop_bgr)
								blurred_crop_bgr = apply_blur(
									crop_bgr,
									crop_face_areas,
									Path(sample_name),
									output_dir=run_output_dir,
									save_frame_to_disk=False,
								)
								fallback_sample.cropped_image = cv2.cvtColor(blurred_crop_bgr, cv2.COLOR_BGR2RGB)
						fallback_records, _ = persist_person_samples(
							samples=fallback_samples,
							output_dir=run_output_dir,
							image_stem=sample_name.replace(" ", "_"),
							default_source="webcam",
							default_timestamp=datetime.now(timezone.utc).isoformat(),
							sample_cooldown_seconds=0.0,
						)
						records.extend(fallback_records)
						if fallback_records:
							print("Saved dataset fallback frame for approved standing sample.")
						elif not fallback_samples:
							print("Approved sample had no valid person crop candidates; skipping save.")
					for record in records:
						tracking_id = record.get("tracking_id")
						if tracking_id is not None:
							selection_state.saved_track_ids.add(int(tracking_id))
						if self.dataset_mode:
							bbox_raw = record.get("bbox")
							if isinstance(bbox_raw, list) and len(bbox_raw) == 4:
								recent_saved_bboxes.append(
									(time.monotonic(), tuple(int(v) for v in bbox_raw))
								)
					print(
						f"Saved extracted standing persons: {len(records)} "
						f"(raw={len(detections)} kept={len(selection.filtered_detections)} standing={len(selection.detections_to_save)})"
					)
					
					if bool(cfg["save_all_sampled_frames_for_review"]):
						setup_tag = "setup_ok" if setup_info["setup_ok"] else "setup_adjust"
						review_name = f"{sample_name}_saved_{setup_tag}"
						save_review_frame(
							frame,
							review_name,
							review_output_dir=str(cfg["review_output_dir"]),
							subfolder="raw",
						)
						save_review_frame(
							frame,
							review_name,
							review_output_dir=str(cfg["review_output_dir"]),
							subfolder="preview",
						)
				else:
					print(
						"Skipped sampled frame: standing not confirmed by "
						f"{int(cfg['strict_confirmation_min_positives'])}/"
						f"{int(cfg['strict_confirmation_window_size'])} strict window check."
					)
					
					if bool(cfg["save_all_sampled_frames_for_review"]):
						setup_tag = "setup_ok" if setup_info["setup_ok"] else "setup_adjust"
						review_name = f"{sample_name}_skipped_{setup_tag}"
						save_review_frame(
							frame,
							review_name,
							review_output_dir=str(cfg["review_output_dir"]),
							subfolder="raw",
						)

				next_save_time = now + float(cfg["save_interval_seconds"])
			
			# Don't max out the CPU entirely
			time.sleep(0.01)

	def start_stream(self, max_seconds: Optional[float] = None, headless: bool = False, disable_standing: bool = False, dataset_mode: bool = False):
		"""Open the camera and start reading frames in a loop.""" 
		if self._is_streaming:
			# Prevent duplicate openings/races from multiple API start calls.
			return

<<<<<<< HEAD
=======
		self.runtime_config = _load_camera_runtime_config()
		cfg = self.runtime_config

>>>>>>> 7db7da890ff937407b9e82fb41facb52a9b6fb1f
		self.disable_standing = disable_standing
		self.dataset_mode = bool(dataset_mode)
		self.last_error = None
		if disable_standing:
			self.status_text = ""
			self.setup_text = ""
			self._last_pose_overlay_detections = []
			self._debug_frame_counter = 0

		with self.capture_lock:
			try:
				self._open_capture_locked(width=self.preferred_width, height=self.preferred_height)
			except Exception as exc:
				self.last_error = str(exc)
				self.stop_requested = True
				self._is_streaming = False
				print(f"Camera start failed: {self.last_error}")
				return
					
		start_time = time.monotonic()
		self.stop_requested = False
		self._is_streaming = True
		
		dataset_creation_runs_path = Path(__file__).resolve().parents[3] / DATASET_CREATION_RUNS_FOLDER
		dataset_creation_runs_path.mkdir(parents=True, exist_ok=True)
		run_output_dir = dataset_creation_runs_path / f"dataset_creation_run_{format(date.today())} - {time.strftime('%H-%M-%S')}"
		run_output_dir.mkdir(parents=True, exist_ok=True)
		
		try:
			# Start the background evaluation thread if not disabled
			if not disable_standing:
				self.eval_thread = threading.Thread(target=self._run_evaluation_loop, args=(run_output_dir,), daemon=True)
				self.eval_thread.start()

			while not self.stop_requested:
				if max_seconds and (time.monotonic() - start_time) >= max_seconds:
					print(f"Reached {max_seconds:.1f}s. Stopping.")
					break
				
				# Continually read frames from the buffer so it doesn't get stale
				with self.capture_lock:
					if self.capture is None:
						self.last_error = "Camera capture handle was released unexpectedly."
						break
					ret, frame = self.capture.read()
				if not ret:
					# Retry once by reopening the capture. This handles transient V4L2 driver drops.
					print("Failed to grab frame from camera; attempting capture recovery...")
					if not self._recover_capture_after_read_failure_locked():
						self.last_error = "Failed to grab frame from camera after recovery attempt."
						print(self.last_error)
						break
					continue

				# Pass the raw frame down to the evaluation thread
				self.current_frame_for_eval = frame

				# Use the model lock so the C++ FaceDetectorYN isn't used by both threads at once
				with self.model_lock:
					face_areas = get_face_areas(self.model, frame)
					
				blurred_frame = apply_blur(
					frame,
					face_areas,
					Path("temp"),
					output_dir=run_output_dir,
					save_frame_to_disk=False
				)

				if bool(cfg["draw_pose_debug_overlay"]) and not self.disable_standing:
					self._debug_frame_counter += 1
					if (self._debug_frame_counter % int(cfg["pose_debug_overlay_interval_frames"])) == 0:
						frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
						self._last_pose_overlay_detections = detect_people_with_yolo(
							frame=frame_rgb,
							model_name=str(self.runtime_config["model"]),
							confidence=float(self.runtime_config["conf"]),
							device=self.runtime_config["device"],
							use_tracking=False,
							include_keypoints=True,
						)

					blurred_frame = _draw_pose_debug_overlay(
						blurred_frame,
						self._last_pose_overlay_detections,
						standing_keypoint_confidence=float(self.runtime_config["standing_keypoint_confidence"]),
						standing_min_leg_angle_deg=float(self.runtime_config["standing_min_leg_angle_deg"]),
						standing_min_body_height_ratio=float(self.runtime_config["standing_min_body_height_ratio"]),
						keypoint_conf_threshold=float(cfg["pose_debug_keypoint_confidence"]),
					)

				if self.disable_standing:
					composed_frame = blurred_frame
				else:
					composed_frame = _compose_frame_with_info_panel(
						blurred_frame,
						status_text=self.status_text,
						status_color=self.status_color,
						setup_text=self.setup_text,
						setup_color=self.setup_color,
						panel_height=int(cfg["info_panel_height_px"]),
					)
				
				self.latest_frame = composed_frame.copy()
				
				if not headless:
					cv2.imshow("Face Blur Preview", composed_frame)
					if cv2.waitKey(1) & 0xFF == ord("q"):
						break
				else:
					# Minimal sleep to prevent maxing out the core, allowing high FPS
					time.sleep(0.001)

		except KeyboardInterrupt:
			print("Stopping (KeyboardInterrupt).")
		except Exception as exc:
			self.last_error = str(exc)
			print(f"Camera stream error: {self.last_error}")
		finally:
			self.stop()

	def stop(self):
		"""Release the VideoWriter and camera capture to free resources."""
		self.stop_requested = True
		self._is_streaming = False
		self.current_frame_for_eval = None
		if self.eval_thread and self.eval_thread.is_alive() and threading.current_thread() is not self.eval_thread:
			self.eval_thread.join(timeout=2.0)
		self.eval_thread = None
		if self._writer:
			self._writer.release()
		with self.capture_lock:
			self._release_capture_locked()
		try:
			cv2.destroyAllWindows()
		except Exception:
			pass
		# Optional expensive verification, disabled for normal API server shutdown.
		if self.run_stop_face_verification and threading.current_thread() is threading.main_thread():
			verify_no_faces_recognized(self.model)

if __name__ == "__main__":
	parser = argparse.ArgumentParser(description="Live face blur for webcam/stream input.")
	parser.add_argument("--source", default="0", help="Camera source index or path.")
	parser.add_argument("--max-seconds", type=float, default=None, help="Stop after N seconds.")
	args = parser.parse_args()
	
	source = int(args.source) if args.source.isdigit() else args.source
	WebcamStream(camera_source=source).start_stream(
        max_seconds=args.max_seconds
    )