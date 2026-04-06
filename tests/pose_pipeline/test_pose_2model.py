import os
import cv2
import json
import time
import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model.face_blur.standing_filter import is_standing_pose_landmarks
from src.model.utils.person_extraction import detect_people_with_yolo

try:
    import mediapipe as mp
except ImportError as exc:  # pragma: no cover - runtime dependency
    raise ImportError(
        "This script requires mediapipe. Install it with: pip install mediapipe"
    ) from exc


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def resolve_inference_device(device_arg: str) -> str:
    """
    Resolve requested inference device.

    Returns:
        "cpu" or "cuda:0"
    """
    requested = (device_arg or "auto").strip().lower()

    if requested == "cpu":
        return "cpu"

    cuda_ok, reason = cuda_is_usable()

    if requested == "cuda":
        if not cuda_ok:
            raise RuntimeError(
                "--device cuda requested, but CUDA is not usable on this machine. "
                f"Reason: {reason}"
            )
        return "cuda:0"

    if cuda_ok:
        return "cuda:0"

    print(f"[INFO] Falling back to CPU inference. Reason: {reason}")
    return "cpu"


def cuda_is_usable() -> tuple[bool, str]:
    if not torch.cuda.is_available():
        return False, "torch.cuda.is_available() is False"

    try:
        major, minor = torch.cuda.get_device_capability(0)
        arch = f"sm_{major}{minor}"
        supported_arches = torch.cuda.get_arch_list()

        if supported_arches and arch not in supported_arches:
            return (
                False,
                f"GPU arch {arch} is not supported by this PyTorch build ({', '.join(supported_arches)})"
            )

        x = torch.randn(1, 3, 16, 16, device="cuda:0")
        w = torch.randn(4, 3, 3, 3, device="cuda:0")
        _ = torch.nn.functional.conv2d(x, w)
        torch.cuda.synchronize()
        return True, "ok"
    except Exception as exc:  # pragma: no cover - hardware dependent
        return False, f"CUDA self-test failed: {exc}"


def to_json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): to_json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [to_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_json_safe(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        if value.ndim == 0:
            return value.item()
        return to_json_safe(value.detach().cpu().tolist())
    return value


def save_jsonl_record(jsonl_path: str, record: dict[str, Any]) -> None:
    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(to_json_safe(record), ensure_ascii=False) + "\n")


def get_pose_estimator():
    return mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=0,
        min_detection_confidence=0.45,
        min_tracking_confidence=0.45,
    )


def clip_xyxy(box: np.ndarray, frame_shape: tuple[int, ...]) -> tuple[int, int, int, int] | None:
    h, w = frame_shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]

    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w))
    y2 = max(0, min(y2, h))

    if x2 <= x1 or y2 <= y1:
        return None

    return x1, y1, x2, y2


def draw_person_overlay(
    frame: np.ndarray,
    box_xyxy: tuple[int, int, int, int],
    person_conf: float,
    is_standing: bool,
    pose_time_ms: float,
) -> np.ndarray:
    x1, y1, x2, y2 = box_xyxy

    color = (0, 255, 0) if is_standing else (0, 0, 255)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    label = f"person {person_conf:.2f} | standing={is_standing} | mp={pose_time_ms:.1f}ms"
    cv2.putText(
        frame,
        label,
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        color,
        2,
        cv2.LINE_AA,
    )
    return frame


def process_frame_two_model(
    frame: np.ndarray,
    yolo_model_name: str,
    pose_estimator,
    conf_threshold: float,
    yolo_device: str,
    output_crop_dir: str,
    records_jsonl_path: str,
    frame_metrics_jsonl_path: str,
    frame_index: int,
    source_name: str,
    debug: bool,
) -> tuple[np.ndarray, dict[str, Any]]:
    frame_start = time.time()

    yolo_start = time.time()
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    detections = detect_people_with_yolo(
        frame=frame_rgb,
        model_name=yolo_model_name,
        confidence=conf_threshold,
        device=yolo_device,
        use_tracking=False,
    )
    yolo_elapsed_s = time.time() - yolo_start

    annotated = frame.copy()

    persons_detected = 0
    pose_runs = 0
    persons_standing = 0
    mediapipe_elapsed_total_s = 0.0

    for i, detection in enumerate(detections):
        bbox = detection.get("bbox")
        if not bbox or len(bbox) != 4:
            continue

        x1, y1, x2, y2 = [int(v) for v in bbox]
        clipped = clip_xyxy(np.array([x1, y1, x2, y2]), frame.shape)
        if clipped is None:
            continue

        persons_detected += 1
        x1, y1, x2, y2 = clipped
        person_conf = 1.0

        person_crop = frame[y1:y2, x1:x2]
        if person_crop.size == 0:
            continue

        pose_start = time.time()
        crop_rgb = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)
        pose_result = pose_estimator.process(crop_rgb)
        pose_elapsed_s = time.time() - pose_start

        pose_runs += 1
        mediapipe_elapsed_total_s += pose_elapsed_s

        is_standing = False
        debug_info: dict[str, Any] = {}

        if pose_result.pose_landmarks:
            is_standing = bool(
                is_standing_pose_landmarks(
                    pose_result.pose_landmarks.landmark,
                    strict=False,
                )
            )
            debug_info = {"reason": [], "checks": {"used_src_standing_logic": True}}
        else:
            debug_info = {"reason": ["no_pose_landmarks"], "checks": {"used_src_standing_logic": True}}

        if debug and not is_standing:
            print(
                f"[DEBUG] frame={frame_index} person={i} "
                f"standing=False reasons={debug_info.get('reason', [])}"
            )

        if is_standing:
            persons_standing += 1
            crop_filename = f"{source_name}_frame{frame_index:06d}_person{i:02d}_standing1.jpg"
            crop_path = os.path.join(output_crop_dir, crop_filename)
            cv2.imwrite(crop_path, person_crop)
        else:
            crop_path = None

        annotated = draw_person_overlay(
            annotated,
            clipped,
            person_conf,
            is_standing,
            pose_elapsed_s * 1000.0,
        )

        person_record = {
            "source": source_name,
            "frame_index": frame_index,
            "person_index": i,
            "bbox_xyxy": [x1, y1, x2, y2],
            "person_conf": person_conf,
            "is_standing": bool(is_standing),
            "crop_path": crop_path,
            "yolo_time_ms_frame": yolo_elapsed_s * 1000.0,
            "mediapipe_time_ms_person": pose_elapsed_s * 1000.0,
            "debug_info": debug_info,
        }
        save_jsonl_record(records_jsonl_path, person_record)

    frame_elapsed_s = time.time() - frame_start

    frame_metrics = {
        "source": source_name,
        "frame_index": frame_index,
        "persons_detected": persons_detected,
        "pose_runs": pose_runs,
        "persons_standing": persons_standing,
        "yolo_time_ms": yolo_elapsed_s * 1000.0,
        "mediapipe_time_ms": mediapipe_elapsed_total_s * 1000.0,
        "frame_total_time_ms": frame_elapsed_s * 1000.0,
    }
    save_jsonl_record(frame_metrics_jsonl_path, frame_metrics)

    return annotated, frame_metrics


def print_summary(summary: dict[str, Any]) -> None:
    print("\n=== Two-model pipeline summary (YOLO + MediaPipe) ===")
    print(f"Processed frames: {summary['frames_processed']}")
    print(f"Detected persons: {summary['persons_detected_total']}")
    print(f"Standing persons: {summary['persons_standing_total']}")
    print(f"Avg YOLO time: {summary['avg_yolo_ms']:.2f} ms/frame")
    print(f"Avg MediaPipe time: {summary['avg_mediapipe_ms']:.2f} ms/frame")
    print(f"Avg total frame time: {summary['avg_frame_total_ms']:.2f} ms/frame")
    print(f"Avg pipeline FPS: {summary['avg_pipeline_fps']:.2f}")


def build_summary(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    if not metrics:
        return {
            "frames_processed": 0,
            "persons_detected_total": 0,
            "persons_standing_total": 0,
            "avg_yolo_ms": 0.0,
            "avg_mediapipe_ms": 0.0,
            "avg_frame_total_ms": 0.0,
            "avg_pipeline_fps": 0.0,
        }

    frames_processed = len(metrics)
    persons_detected_total = int(sum(m["persons_detected"] for m in metrics))
    persons_standing_total = int(sum(m["persons_standing"] for m in metrics))

    avg_yolo_ms = float(sum(m["yolo_time_ms"] for m in metrics) / frames_processed)
    avg_mediapipe_ms = float(sum(m["mediapipe_time_ms"] for m in metrics) / frames_processed)
    avg_frame_total_ms = float(sum(m["frame_total_time_ms"] for m in metrics) / frames_processed)

    avg_pipeline_fps = 1000.0 / avg_frame_total_ms if avg_frame_total_ms > 0 else 0.0

    return {
        "frames_processed": frames_processed,
        "persons_detected_total": persons_detected_total,
        "persons_standing_total": persons_standing_total,
        "avg_yolo_ms": avg_yolo_ms,
        "avg_mediapipe_ms": avg_mediapipe_ms,
        "avg_frame_total_ms": avg_frame_total_ms,
        "avg_pipeline_fps": avg_pipeline_fps,
    }


def run_on_video_or_webcam(
    yolo_model_name: str,
    pose_estimator,
    source,
    output_dir: str,
    conf_threshold: float,
    show: bool,
    debug: bool,
    max_frames: int,
    yolo_device: str,
) -> None:
    ensure_dir(output_dir)
    crop_dir = os.path.join(output_dir, "crops")
    ensure_dir(crop_dir)

    records_jsonl = os.path.join(output_dir, "records.jsonl")
    frame_metrics_jsonl = os.path.join(output_dir, "frame_metrics.jsonl")
    summary_json = os.path.join(output_dir, "summary_metrics.json")
    video_out_path = os.path.join(output_dir, "annotated_video.mp4")

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {source}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(video_out_path, fourcc, fps, (width, height))

    frame_index = 0
    source_name = "webcam" if source == 0 else os.path.splitext(os.path.basename(str(source)))[0]

    metrics: list[dict[str, Any]] = []

    if show:
        print("[INFO] Live preview enabled. Press 'q' in the preview window to stop.")
    else:
        print("[INFO] Live preview is disabled. Use --show to open a window.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            annotated, frame_metrics = process_frame_two_model(
                frame=frame,
                yolo_model_name=yolo_model_name,
                pose_estimator=pose_estimator,
                conf_threshold=conf_threshold,
                yolo_device=yolo_device,
                output_crop_dir=crop_dir,
                records_jsonl_path=records_jsonl,
                frame_metrics_jsonl_path=frame_metrics_jsonl,
                frame_index=frame_index,
                source_name=source_name,
                debug=debug,
            )
            metrics.append(frame_metrics)

            frame_total_ms = frame_metrics["frame_total_time_ms"]
            fps_text = f"Pipeline FPS: {1000.0 / frame_total_ms:.2f}" if frame_total_ms > 0 else "Pipeline FPS: inf"
            cv2.putText(
                annotated,
                fps_text,
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            writer.write(annotated)

            if show:
                cv2.imshow("Pose Pipeline 2-model (YOLO + MediaPipe)", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break

            frame_index += 1
            if max_frames > 0 and frame_index >= max_frames:
                break
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user (Ctrl+C). Stopping gracefully...")
    finally:
        cap.release()
        writer.release()
        if show:
            cv2.destroyAllWindows()

    summary = build_summary(metrics)
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Saved annotated video to: {video_out_path}")
    print(f"Saved standing crops to: {crop_dir}")
    print(f"Saved per-person records to: {records_jsonl}")
    print(f"Saved per-frame metrics to: {frame_metrics_jsonl}")
    print(f"Saved summary metrics to: {summary_json}")
    print_summary(summary)


def run_on_image(
    yolo_model_name: str,
    pose_estimator,
    image_path: str,
    output_dir: str,
    conf_threshold: float,
    yolo_device: str,
    debug: bool,
) -> None:
    ensure_dir(output_dir)
    crop_dir = os.path.join(output_dir, "crops")
    ensure_dir(crop_dir)

    records_jsonl = os.path.join(output_dir, "records.jsonl")
    frame_metrics_jsonl = os.path.join(output_dir, "frame_metrics.jsonl")
    summary_json = os.path.join(output_dir, "summary_metrics.json")

    frame = cv2.imread(image_path)
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    annotated, frame_metrics = process_frame_two_model(
        frame=frame,
        yolo_model_name=yolo_model_name,
        pose_estimator=pose_estimator,
        conf_threshold=conf_threshold,
        yolo_device=yolo_device,
        output_crop_dir=crop_dir,
        records_jsonl_path=records_jsonl,
        frame_metrics_jsonl_path=frame_metrics_jsonl,
        frame_index=0,
        source_name=os.path.splitext(os.path.basename(image_path))[0],
        debug=debug,
    )

    out_path = os.path.join(output_dir, "annotated_image.jpg")
    cv2.imwrite(out_path, annotated)

    summary = build_summary([frame_metrics])
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Saved annotated image to: {out_path}")
    print(f"Saved standing crops to: {crop_dir}")
    print(f"Saved per-person records to: {records_jsonl}")
    print(f"Saved per-frame metrics to: {frame_metrics_jsonl}")
    print(f"Saved summary metrics to: {summary_json}")
    print_summary(summary)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Two-model pose pipeline benchmark: YOLO person bboxes + MediaPipe standing classification."
    )
    parser.add_argument(
        "--yolo_model",
        type=str,
        default="yolo11n.pt",
        help="YOLO detection model path/name (for example: yolo11n.pt)",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Input source: image path, video path, or webcam index as string '0'",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="pose_test_output_2model",
        help="Directory where results and metrics will be saved",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for YOLO person detection",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show live preview window",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print extra debug output for standing classification",
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=0,
        help="Maximum number of frames for video/webcam. 0 means unlimited.",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="YOLO inference device: auto (default), cpu, or cuda",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    pose_estimator = get_pose_estimator()

    yolo_device = resolve_inference_device(args.device)
    print(f"[INFO] Using YOLO device: {yolo_device}")
    print("[INFO] MediaPipe Pose runs on CPU.")

    source = args.source
    if source.isdigit():
        source = int(source)

    show = args.show
    if source == 0 and not show:
        show = True
        print("[INFO] Webcam source detected. Enabling live preview automatically.")

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if isinstance(source, str) and os.path.splitext(source)[1].lower() in image_extensions:
        run_on_image(
            yolo_model_name=args.yolo_model,
            pose_estimator=pose_estimator,
            image_path=source,
            output_dir=args.output_dir,
            conf_threshold=args.conf,
            yolo_device=yolo_device,
            debug=args.debug,
        )
    else:
        run_on_video_or_webcam(
            yolo_model_name=args.yolo_model,
            pose_estimator=pose_estimator,
            source=source,
            output_dir=args.output_dir,
            conf_threshold=args.conf,
            show=show,
            debug=args.debug,
            max_frames=args.max_frames,
            yolo_device=yolo_device,
        )

    pose_estimator.close()


if __name__ == "__main__":
    main()
