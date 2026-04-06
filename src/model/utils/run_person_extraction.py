from __future__ import annotations

import argparse
from collections import Counter
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model.utils.person_extraction import (
    PersonDatasetSelectionConfig,
    create_person_dataset_selection_state,
    detect_people_with_yolo,
    extract_person_samples,
    filter_detections_by_overlap,
    persist_person_samples,
    select_person_detections_for_save,
)
from src.model.face_blur.pose_standing_filter import is_standing_pose

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "person_extraction.yaml"
DEFAULT_CAMERA_CONFIG_PATH = PROJECT_ROOT / "config" / "camera_person_extraction.yaml"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

DEFAULT_STANDING_KEYPOINT_CONFIDENCE = 0.25
DEFAULT_STANDING_MIN_LEG_ANGLE_DEG = 130.0
DEFAULT_STANDING_MIN_BODY_HEIGHT_RATIO = 0.45


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "y", "on"}:
            return True
        if normalized in {"false", "0", "no", "n", "off"}:
            return False
    return bool(value)


def _load_config(config_path: Path) -> dict[str, Any]:
    """Load extraction settings from a YAML file."""

    if not config_path.exists():
        raise FileNotFoundError(
            f"Config not found: {config_path}. Create it or pass --config <path>."
        )

    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError("Config file must contain a top-level mapping/dictionary.")

    return data


def _resolve_settings(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, Any]:
    """Resolve effective settings from defaults, config, and CLI overrides."""

    def pick(key: str, cli_value: Any, default: Any) -> Any:
        if cli_value is not None:
            return cli_value
        if key in config:
            return config[key]
        return default

    image_value = pick("image", args.image, None)
    if image_value is None:
        raise ValueError("Missing input image. Set 'image' in config or pass it via CLI.")

    image_path = Path(image_value)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    output_dir = Path(pick("output_dir", args.output_dir, "outputs/person_crops"))

    metadata_file_value = pick("metadata_file", args.metadata_file, None)
    metadata_file = Path(metadata_file_value) if metadata_file_value is not None else None

    debug_image_value = pick("debug_image_path", args.debug_image_path, None)
    debug_image_path = Path(debug_image_value) if debug_image_value is not None else None

    return {
        "image": image_path,
        "model": str(pick("model", args.model, "yolo11n-pose.pt")),
        "conf": float(pick("conf", args.conf, 0.25)),
        "device": pick("device", args.device, None),
        "use_tracking": _as_bool(pick("use_tracking", args.use_tracking, True)),
        "tracker_config": str(pick("tracker_config", args.tracker_config, "bytetrack.yaml")),
        "output_dir": output_dir,
        "video_sample_step_seconds": float(
            pick("video_sample_step_seconds", args.video_sample_step_seconds, 1.0)
        ),
        "video_start_second": float(
            pick("video_start_second", args.video_start_second, 0.0)
        ),
        "video_max_seconds": pick("video_max_seconds", args.video_max_seconds, None),
        "overlap_iou_threshold": float(
            pick("overlap_iou_threshold", args.overlap_iou_threshold, 0.3)
        ),
        "sample_cooldown_seconds": float(
            pick("sample_cooldown_seconds", args.sample_cooldown_seconds, 0.0)
        ),
        "standing_only": _as_bool(pick("standing_only", args.standing_only, True)),
        "standing_eval_interval_frames": int(
            pick("standing_eval_interval_frames", args.standing_eval_interval_frames, 3)
        ),
        "standing_keypoint_confidence": float(
            pick("standing_keypoint_confidence", args.standing_keypoint_confidence, DEFAULT_STANDING_KEYPOINT_CONFIDENCE)
        ),
        "standing_min_leg_angle_deg": float(
            pick("standing_min_leg_angle_deg", args.standing_min_leg_angle_deg, DEFAULT_STANDING_MIN_LEG_ANGLE_DEG)
        ),
        "standing_min_body_height_ratio": float(
            pick("standing_min_body_height_ratio", args.standing_min_body_height_ratio, DEFAULT_STANDING_MIN_BODY_HEIGHT_RATIO)
        ),
        "metadata_file": metadata_file,
        "debug_image_path": debug_image_path,
        "source": str(pick("source", None, "config")),
    }


def _detection_key(detection: dict[str, object]) -> tuple[tuple[int, int, int, int], int | None]:
    bbox = tuple(int(v) for v in detection["bbox"])
    tracking_id = detection.get("tracking_id")
    return bbox, None if tracking_id is None else int(tracking_id)


def _save_debug_image(
    image: Image.Image,
    detections: list[dict[str, object]],
    filtered_detections: list[dict[str, object]],
    output_path: Path,
) -> None:
    """Save original image with bbox overlays for quick debugging.

    Green boxes are kept after overlap filtering, red boxes are rejected.
    """

    keep_counts = Counter(_detection_key(d) for d in filtered_detections)
    draw = ImageDraw.Draw(image)

    for idx, detection in enumerate(detections, start=1):
        bbox, tracking_id = _detection_key(detection)
        x1, y1, x2, y2 = bbox

        key = (bbox, tracking_id)
        is_kept = keep_counts[key] > 0
        if is_kept:
            keep_counts[key] -= 1

        color = "lime" if is_kept else "red"
        label = f"#{idx} {'KEEP' if is_kept else 'REJECT'}"

        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
        text_x = max(0, x1 + 2)
        text_y = max(0, y1 - 14)
        draw.text((text_x, text_y), label, fill=color)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def _is_video_file(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_EXTENSIONS


def _is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def _resolve_camera_settings(config: dict[str, Any]) -> dict[str, Any]:
    """Resolve webcam extraction settings from YAML config and defaults."""

    return {
        "model": str(config.get("model", "yolo11n-pose.pt")),
        "conf": float(config.get("conf", 0.45)),
        "device": config.get("device", "cpu"),
        "use_tracking": _as_bool(config.get("use_tracking", True)),
        "tracker_config": str(config.get("tracker_config", "bytetrack.yaml")),
        "overlap_iou_threshold": float(config.get("overlap_iou_threshold", 0.3)),
        "min_stable_frames_before_save": int(config.get("min_stable_frames_before_save", 8)),
        "track_timeout_seconds": float(config.get("track_timeout_seconds", 30.0)),
        "min_detection_width": int(config.get("min_detection_width", 140)),
        "min_detection_height": int(config.get("min_detection_height", 220)),
        "standing_only": _as_bool(config.get("standing_only", True)),
        "standing_eval_interval_frames": int(config.get("standing_eval_interval_frames", 3)),
        "standing_keypoint_confidence": float(
            config.get("standing_keypoint_confidence", DEFAULT_STANDING_KEYPOINT_CONFIDENCE)
        ),
        "standing_min_leg_angle_deg": float(
            config.get("standing_min_leg_angle_deg", DEFAULT_STANDING_MIN_LEG_ANGLE_DEG)
        ),
        "standing_min_body_height_ratio": float(
            config.get("standing_min_body_height_ratio", DEFAULT_STANDING_MIN_BODY_HEIGHT_RATIO)
        ),
        "output_dir": Path(config.get("output_dir", "outputs/camera_person_crops")),
    }


def _normalize_detection(
    detection: dict[str, Any],
) -> tuple[tuple[int, int, int, int], int | None]:
    bbox = tuple(int(v) for v in detection["bbox"])
    tracking_id_raw = detection.get("tracking_id")
    tracking_id = None if tracking_id_raw is None else int(tracking_id_raw)
    return bbox, tracking_id


def _detection_is_standing_pose(
    detection: dict[str, Any],
    keypoint_confidence: float,
    min_leg_angle_deg: float,
    min_body_height_ratio: float,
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


def is_valid_storage_candidate(
    bbox: tuple[int, int, int, int],
    min_width: int = 140,
    min_height: int = 220,
) -> bool:
    """Filter small detections so partial persons are not persisted."""

    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1

    if width <= 0 or height <= 0:
        return False

    if width < min_width:
        return False

    if height < min_height:
        return False

    return True


def draw_camera_detections(
    frame_bgr: np.ndarray,
    detections: list[dict[str, Any]],
    filtered_detections: list[dict[str, Any]],
    saved_track_ids: set[int],
    stable_track_ids: set[int],
    min_detection_width: int,
    min_detection_height: int,
) -> np.ndarray:
    """Draw color-coded detection state overlays on the webcam frame."""

    output = frame_bgr.copy()

    kept_counts: dict[tuple[tuple[int, int, int, int], int | None], int] = {}
    for detection in filtered_detections:
        key = _normalize_detection(detection)
        kept_counts[key] = kept_counts.get(key, 0) + 1

    for idx, detection in enumerate(detections, start=1):
        bbox, tracking_id = _normalize_detection(detection)
        x1, y1, x2, y2 = bbox

        key = (bbox, tracking_id)
        is_kept = kept_counts.get(key, 0) > 0
        if is_kept:
            kept_counts[key] -= 1

        if not is_kept:
            color = (0, 0, 255)
            status = "REJECT"
        elif not is_valid_storage_candidate(
            bbox,
            min_width=min_detection_width,
            min_height=min_detection_height,
        ):
            color = (255, 0, 255)
            status = "SMALL"
        elif tracking_id is None:
            color = (255, 255, 0)
            status = "NOID"
        elif tracking_id in saved_track_ids:
            color = (0, 255, 255)
            status = "SEEN"
        elif tracking_id not in stable_track_ids:
            color = (0, 165, 255)
            status = "WAIT"
        else:
            color = (0, 255, 0)
            status = "NEW"

        label = f"#{idx} {status} id={tracking_id}"

        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

        text_y = y1 - 10
        if text_y < 20:
            text_y = y1 + 20

        cv2.putText(
            output,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )

    return output


def run_camera_person_extraction_loop(
    cap: cv2.VideoCapture,
    config_path: Path = DEFAULT_CAMERA_CONFIG_PATH,
    model_name: str | None = None,
    confidence: float | None = None,
    device: str | None = None,
    use_tracking: bool | None = None,
    tracker_config: str | None = None,
    overlap_iou_threshold: float | None = None,
    min_stable_frames_before_save: int | None = None,
    track_timeout_seconds: float | None = None,
    min_detection_width: int | None = None,
    min_detection_height: int | None = None,
    standing_only: bool | None = None,
    standing_eval_interval_frames: int | None = None,
    standing_keypoint_confidence: float | None = None,
    standing_min_leg_angle_deg: float | None = None,
    standing_min_body_height_ratio: float | None = None,
    output_dir: Path | None = None,
) -> int:
    """Run live webcam person extraction on an already-open capture device."""

    camera_config: dict[str, Any] = {}
    if config_path.exists():
        camera_config = _load_config(config_path)
    else:
        print(f"Camera config not found at {config_path}. Using defaults.")

    resolved = _resolve_camera_settings(camera_config)

    model_name = model_name if model_name is not None else resolved["model"]
    confidence = confidence if confidence is not None else resolved["conf"]
    device = device if device is not None else resolved["device"]
    use_tracking = use_tracking if use_tracking is not None else resolved["use_tracking"]
    tracker_config = tracker_config if tracker_config is not None else resolved["tracker_config"]
    overlap_iou_threshold = (
        overlap_iou_threshold
        if overlap_iou_threshold is not None
        else resolved["overlap_iou_threshold"]
    )
    min_stable_frames_before_save = (
        min_stable_frames_before_save
        if min_stable_frames_before_save is not None
        else resolved["min_stable_frames_before_save"]
    )
    track_timeout_seconds = (
        track_timeout_seconds
        if track_timeout_seconds is not None
        else resolved["track_timeout_seconds"]
    )
    min_detection_width = (
        min_detection_width
        if min_detection_width is not None
        else resolved["min_detection_width"]
    )
    min_detection_height = (
        min_detection_height
        if min_detection_height is not None
        else resolved["min_detection_height"]
    )
    standing_only = standing_only if standing_only is not None else resolved["standing_only"]
    standing_eval_interval_frames = (
        standing_eval_interval_frames
        if standing_eval_interval_frames is not None
        else resolved["standing_eval_interval_frames"]
    )
    standing_keypoint_confidence = (
        standing_keypoint_confidence
        if standing_keypoint_confidence is not None
        else resolved["standing_keypoint_confidence"]
    )
    standing_min_leg_angle_deg = (
        standing_min_leg_angle_deg
        if standing_min_leg_angle_deg is not None
        else resolved["standing_min_leg_angle_deg"]
    )
    standing_min_body_height_ratio = (
        standing_min_body_height_ratio
        if standing_min_body_height_ratio is not None
        else resolved["standing_min_body_height_ratio"]
    )
    if output_dir is None:
        output_dir = PROJECT_ROOT / resolved["output_dir"]

    if standing_eval_interval_frames <= 0:
        standing_eval_interval_frames = 1

    print("Webcam gestart.")
    print("Automatische opslag staat aan.")
    print("Optie 1 actief: minimale bbox-grootte.")
    print("Optie 2 actief: track moet eerst stabiel bestaan.")
    if standing_only:
        print(
            f"Optie 3 actief: alleen staande personen opslaan (eval elke {standing_eval_interval_frames} frames)."
        )
    print("Een actieve track wordt maar 1 keer opgeslagen.")
    print("Druk op q om te stoppen.")

    saved_total = 0
    selection_state = create_person_dataset_selection_state()
    selection_config = PersonDatasetSelectionConfig(
        min_detection_width=min_detection_width,
        min_detection_height=min_detection_height,
        min_stable_frames_before_save=min_stable_frames_before_save,
        track_timeout_seconds=track_timeout_seconds,
        overlap_iou_threshold=overlap_iou_threshold,
        standing_only=standing_only,
        standing_keypoint_confidence=standing_keypoint_confidence,
        standing_min_leg_angle_deg=standing_min_leg_angle_deg,
        standing_min_body_height_ratio=standing_min_body_height_ratio,
    )
    frame_index = 0

    try:
        while True:
            success, frame_bgr = cap.read()
            if not success:
                print("Kon geen frame lezen van de webcam.")
                break

            now_monotonic = time.monotonic()
            timestamp = datetime.now(timezone.utc).isoformat()
            frame_index += 1
            should_refresh_standing_state = (frame_index % standing_eval_interval_frames) == 0

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            try:
                detections = detect_people_with_yolo(
                    frame=frame_rgb,
                    model_name=model_name,
                    confidence=confidence,
                    device=device,
                    use_tracking=use_tracking,
                    tracker_config=tracker_config,
                    include_keypoints=standing_only,
                )
            except Exception as exc:
                print(f"YOLO detectie fout: {exc}")
                return 1

            filtered_detections, _ = filter_detections_by_overlap(
                detections=detections,
                frame_shape=frame_rgb.shape,
                iou_threshold=overlap_iou_threshold,
            )

            selection = select_person_detections_for_save(
                detections=filtered_detections,
                frame_shape=frame_rgb.shape,
                state=selection_state,
                now_monotonic=now_monotonic,
                config=selection_config,
            )

            detections_to_save = selection.detections_to_save
            skipped_overlap_or_other = selection.skipped_overlap_or_other
            skipped_small = selection.skipped_small
            skipped_no_id = selection.skipped_no_id
            skipped_wait = selection.skipped_wait
            skipped_seen = selection.skipped_seen
            skipped_not_standing = selection.skipped_not_standing
            stable_track_ids = selection.stable_track_ids

            samples = extract_person_samples(
                frame=frame_rgb,
                detections=detections_to_save,
                metadata={
                    "source": "webcam",
                    "timestamp": timestamp,
                },
            )

            image_stem = datetime.now(timezone.utc).strftime("webcam_%Y%m%d_%H%M%S_%f")

            records, _ = persist_person_samples(
                samples=samples,
                output_dir=output_dir,
                image_stem=image_stem,
                default_source="webcam",
                default_timestamp=timestamp,
                sample_cooldown_seconds=0.0,
            )

            for record in records:
                tracking_id = record.get("tracking_id")
                if tracking_id is not None:
                    selection_state.saved_track_ids.add(int(tracking_id))

            saved_now = len(records)
            saved_total += saved_now

            debug_frame = draw_camera_detections(
                frame_bgr=frame_bgr,
                detections=detections,
                filtered_detections=filtered_detections,
                saved_track_ids=selection_state.saved_track_ids,
                stable_track_ids=stable_track_ids,
                min_detection_width=min_detection_width,
                min_detection_height=min_detection_height,
            )

            info_line_1 = (
                f"raw={len(detections)} kept={len(filtered_detections)} "
                f"saved_now={saved_now} saved_total={saved_total}"
            )
            info_line_2 = (
                f"skip_overlap={skipped_overlap_or_other} skip_small={skipped_small} "
                f"skip_no_id={skipped_no_id} skip_wait={skipped_wait} skip_seen={skipped_seen}"
            )
            if standing_only:
                info_line_2 = f"{info_line_2} skip_not_standing={skipped_not_standing}"
            info_line_3 = (
                f"conf={confidence:.2f} stable_frames={min_stable_frames_before_save} "
                f"timeout={track_timeout_seconds:.1f}s"
            )
            info_line_4 = (
                f"min=({min_detection_width}x{min_detection_height}) "
                "NEW=groen | SEEN=geel | WAIT=oranje | SMALL=paars | q=stop"
            )

            cv2.putText(
                debug_frame,
                info_line_1,
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                debug_frame,
                info_line_2,
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                debug_frame,
                info_line_3,
                (10, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                debug_frame,
                info_line_4,
                (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("Camera Person Extraction Test", debug_frame)

            if saved_now > 0:
                print(
                    f"[{timestamp}] raw={len(detections)} kept={len(filtered_detections)} "
                    f"saved_now={saved_now} skip_small={skipped_small} "
                    f"skip_wait={skipped_wait} skip_seen={skipped_seen}"
                )
                for record in records:
                    print(
                        f"- tracking_id={record['tracking_id']} "
                        f"bbox={record['bbox']} "
                        f"path={record['sample_path']}"
                    )

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("Webcam test gestopt.")
    print(f"Totaal opgeslagen crops: {saved_total}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run YOLO person extraction using config.yaml (and optional CLI overrides)."
    )
    parser.add_argument(
        "image",
        nargs="?",
        default=None,
        help="Optional image path override. If omitted, value is read from config.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=(
            "Path to YAML config file "
            f"(default: {DEFAULT_CONFIG_PATH.as_posix()})"
        ),
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional override for YOLO model name/path.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Optional override for detection confidence threshold.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional override for device, for example cpu or cuda:0.",
    )
    parser.add_argument(
        "--use-tracking",
        dest="use_tracking",
        action="store_true",
        default=None,
        help="Enable YOLO tracking mode to request tracking ids.",
    )
    parser.add_argument(
        "--no-use-tracking",
        dest="use_tracking",
        action="store_false",
        help="Disable YOLO tracking mode and use plain detection.",
    )
    parser.add_argument(
        "--tracker-config",
        default=None,
        help="Optional override for YOLO tracker config (for example bytetrack.yaml).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional override for output crop directory.",
    )
    parser.add_argument(
        "--video-sample-step-seconds",
        type=float,
        default=None,
        help="Optional override for video frame sampling interval in seconds.",
    )
    parser.add_argument(
        "--video-start-second",
        type=float,
        default=None,
        help="Optional override for video start offset in seconds.",
    )
    parser.add_argument(
        "--video-max-seconds",
        type=float,
        default=None,
        help="Optional override for max processed video duration in seconds.",
    )
    parser.add_argument(
        "--overlap-iou-threshold",
        type=float,
        default=None,
        help="Optional override for max IoU overlap before crop rejection.",
    )
    parser.add_argument(
        "--metadata-file",
        type=Path,
        default=None,
        help="Optional override for metadata JSONL path.",
    )
    parser.add_argument(
        "--sample-cooldown-seconds",
        type=float,
        default=None,
        help="Optional override for per-tracking-id sample cooldown in seconds.",
    )
    parser.add_argument(
        "--standing-only",
        dest="standing_only",
        action="store_true",
        default=None,
        help="Save only detections classified as standing using pose keypoints.",
    )
    parser.add_argument(
        "--no-standing-only",
        dest="standing_only",
        action="store_false",
        help="Disable standing-only filtering.",
    )
    parser.add_argument(
        "--standing-eval-interval-frames",
        type=int,
        default=None,
        help="Re-evaluate standing posture every N sampled frames in video/camera mode.",
    )
    parser.add_argument(
        "--standing-keypoint-confidence",
        type=float,
        default=None,
        help="Minimum keypoint confidence used for standing classification.",
    )
    parser.add_argument(
        "--standing-min-leg-angle-deg",
        type=float,
        default=None,
        help="Minimum knee angle in degrees used to classify standing posture.",
    )
    parser.add_argument(
        "--standing-min-body-height-ratio",
        type=float,
        default=None,
        help="Minimum body-height-to-shoulder-width ratio for standing posture.",
    )
    parser.add_argument(
        "--debug-image-path",
        type=Path,
        default=None,
        help="Optional override for annotated debug image path.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        config = _load_config(args.config)
        settings = _resolve_settings(args, config)
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc))
        return 1

    timestamp = datetime.now(timezone.utc).isoformat()

    image_path: Path = settings["image"]
    model_name: str = settings["model"]
    confidence: float = settings["conf"]
    device: str | None = settings["device"]
    use_tracking: bool = settings["use_tracking"]
    tracker_config: str = settings["tracker_config"]
    output_dir: Path = settings["output_dir"]
    video_sample_step_seconds: float = settings["video_sample_step_seconds"]
    video_start_second: float = settings["video_start_second"]
    video_max_seconds: float | None = settings["video_max_seconds"]
    overlap_iou_threshold: float = settings["overlap_iou_threshold"]
    sample_cooldown_seconds: float = settings["sample_cooldown_seconds"]
    standing_only: bool = settings["standing_only"]
    standing_eval_interval_frames: int = max(1, settings["standing_eval_interval_frames"])
    standing_keypoint_confidence: float = settings["standing_keypoint_confidence"]
    standing_min_leg_angle_deg: float = settings["standing_min_leg_angle_deg"]
    standing_min_body_height_ratio: float = settings["standing_min_body_height_ratio"]
    metadata_file: Path | None = settings["metadata_file"]
    debug_image_path: Path | None = settings["debug_image_path"]
    source: str = settings["source"]

    print(f"Config file: {args.config}")
    print(f"Input path: {image_path}")
    print(f"Use tracking: {use_tracking}")
    if use_tracking:
        print(f"Tracker config: {tracker_config}")
    print(
        f"Standing-only filter: {standing_only} (eval interval frames={standing_eval_interval_frames})"
    )
    print(f"Overlap IoU threshold: {overlap_iou_threshold:.2f}")
    print(f"Per-person cooldown (seconds): {sample_cooldown_seconds:.2f}")

    total_saved_records = 0

    if _is_image_file(image_path):
        image = Image.open(image_path).convert("RGB")
        frame = np.asarray(image)

        detections = detect_people_with_yolo(
            frame=frame,
            model_name=model_name,
            confidence=confidence,
            device=device,
            use_tracking=use_tracking,
            tracker_config=tracker_config,
            include_keypoints=standing_only,
        )

        filtered_detections, overlap_reports = filter_detections_by_overlap(
            detections=detections,
            frame_shape=frame.shape,
            iou_threshold=overlap_iou_threshold,
        )

        if standing_only:
            filtered_detections = [
                detection
                for detection in filtered_detections
                if _detection_is_standing_pose(
                    detection,
                    keypoint_confidence=standing_keypoint_confidence,
                    min_leg_angle_deg=standing_min_leg_angle_deg,
                    min_body_height_ratio=standing_min_body_height_ratio,
                )
            ]

        if debug_image_path is None:
            debug_image_path = output_dir / f"{image_path.stem}_bboxes.png"

        _save_debug_image(
            image=image.copy(),
            detections=detections,
            filtered_detections=filtered_detections,
            output_path=debug_image_path,
        )

        samples = extract_person_samples(
            frame=frame,
            detections=filtered_detections,
            metadata={
                "source": source,
                "image_path": str(image_path),
                "timestamp": timestamp,
            },
        )

        rejected_count = len(detections) - len(filtered_detections)
        print(f"Raw detections: {len(detections)}")
        print(f"Rejected due to overlap/crossing: {rejected_count}")
        if overlap_reports:
            print("Overlaps found (pair -> IoU, crossing):")
            for report in overlap_reports:
                pair = report["pair"]
                iou = report["iou"]
                crossing = report["crossing"]
                print(f"- {pair[0]}-{pair[1]} -> {iou:.3f}, crossing={crossing}")
        else:
            print("Overlaps found: none")

        print(f"Detected persons after overlap filter: {len(samples)}")
        for idx, sample in enumerate(samples, start=1):
            h, w = sample.cropped_image.shape[:2]
            print(
                f"[{idx}] bbox={sample.bounding_box} tracking_id={sample.tracking_id} crop_shape=({h}, {w})"
            )

        records, metadata_file = persist_person_samples(
            samples=samples,
            output_dir=output_dir,
            image_stem=image_path.stem,
            default_source=source,
            metadata_path=metadata_file,
            default_timestamp=timestamp,
            sample_cooldown_seconds=sample_cooldown_seconds,
        )
        total_saved_records = len(records)

        print(f"Saved crops: {len(records)} -> {output_dir}")
        print(f"Metadata file: {metadata_file}")
        print(f"Debug image: {debug_image_path}")
        for record in records:
            print(f"- {record['sample_id']} | {record['sample_path']}")

    elif _is_video_file(image_path):
        if video_sample_step_seconds <= 0:
            print("video_sample_step_seconds must be > 0")
            return 1
        if video_start_second < 0:
            print("video_start_second must be >= 0")
            return 1

        video = cv2.VideoCapture(str(image_path))
        if not video.isOpened():
            print(f"Could not open video: {image_path}")
            return 1

        fps = video.get(cv2.CAP_PROP_FPS)
        frame_count = video.get(cv2.CAP_PROP_FRAME_COUNT)
        duration_seconds = (frame_count / fps) if fps and fps > 0 else None

        debug_dir = (
            debug_image_path
            if debug_image_path is not None
            else output_dir / "debug" / image_path.stem
        )

        run_start_timestamp = datetime.now(timezone.utc)
        second = video_start_second
        processed_frames = 0
        standing_state_per_track_id: dict[int, bool] = {}

        print(f"Video mode: sample step {video_sample_step_seconds:.2f}s")
        if duration_seconds is not None:
            print(f"Video duration (s): {duration_seconds:.2f}")

        while True:
            if duration_seconds is not None and second > duration_seconds:
                break
            if video_max_seconds is not None and second > (video_start_second + video_max_seconds):
                break

            video.set(cv2.CAP_PROP_POS_MSEC, second * 1000.0)
            success, frame_bgr = video.read()
            if not success:
                break

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frame_timestamp = (run_start_timestamp + timedelta(seconds=second)).isoformat()

            detections = detect_people_with_yolo(
                frame=frame_rgb,
                model_name=model_name,
                confidence=confidence,
                device=device,
                use_tracking=use_tracking,
                tracker_config=tracker_config,
                include_keypoints=standing_only,
            )

            filtered_detections, overlap_reports = filter_detections_by_overlap(
                detections=detections,
                frame_shape=frame_rgb.shape,
                iou_threshold=overlap_iou_threshold,
            )

            if standing_only:
                should_refresh_standing_state = ((processed_frames + 1) % standing_eval_interval_frames) == 0
                standing_filtered: list[dict[str, Any]] = []
                for detection in filtered_detections:
                    _, tracking_id = _normalize_detection(detection)
                    if tracking_id is not None and not should_refresh_standing_state:
                        cached_state = standing_state_per_track_id.get(tracking_id)
                        if cached_state is None:
                            cached_state = _detection_is_standing_pose(
                                detection,
                                keypoint_confidence=standing_keypoint_confidence,
                                min_leg_angle_deg=standing_min_leg_angle_deg,
                                min_body_height_ratio=standing_min_body_height_ratio,
                            )
                            standing_state_per_track_id[tracking_id] = cached_state
                        is_standing = cached_state
                    else:
                        is_standing = _detection_is_standing_pose(
                            detection,
                            keypoint_confidence=standing_keypoint_confidence,
                            min_leg_angle_deg=standing_min_leg_angle_deg,
                            min_body_height_ratio=standing_min_body_height_ratio,
                        )
                        if tracking_id is not None:
                            standing_state_per_track_id[tracking_id] = is_standing

                    if is_standing:
                        standing_filtered.append(detection)

                filtered_detections = standing_filtered

            samples = extract_person_samples(
                frame=frame_rgb,
                detections=filtered_detections,
                metadata={
                    "source": source,
                    "image_path": str(image_path),
                    "frame_second": second,
                    "timestamp": frame_timestamp,
                },
            )

            frame_index = int(round(second * 1000.0))
            image_stem = f"{image_path.stem}_t{frame_index:010d}ms"
            records, metadata_file = persist_person_samples(
                samples=samples,
                output_dir=output_dir,
                image_stem=image_stem,
                default_source=source,
                metadata_path=metadata_file,
                default_timestamp=frame_timestamp,
                sample_cooldown_seconds=sample_cooldown_seconds,
            )
            total_saved_records += len(records)

            debug_frame_path = debug_dir / f"{image_path.stem}_t{frame_index:010d}ms_bboxes.png"
            _save_debug_image(
                image=Image.fromarray(frame_rgb),
                detections=detections,
                filtered_detections=filtered_detections,
                output_path=debug_frame_path,
            )

            rejected_count = len(detections) - len(filtered_detections)
            print(
                f"[t={second:.2f}s] raw={len(detections)} kept={len(filtered_detections)} "
                f"saved={len(records)} rejected={rejected_count} overlaps={len(overlap_reports)}"
            )

            processed_frames += 1
            second += video_sample_step_seconds

        video.release()
        print(f"Processed sampled frames: {processed_frames}")
        print(f"Saved crops: {total_saved_records} -> {output_dir}")
        print(f"Metadata file: {metadata_file}")
        print(f"Debug frames dir: {debug_dir}")

    else:
        print(
            "Unsupported input type. Use an image (.png/.jpg/.jpeg/.bmp/.webp) "
            "or video (.mp4/.mov/.avi/.mkv/.webm)."
        )
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
