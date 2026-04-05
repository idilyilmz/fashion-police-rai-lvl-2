import os
import cv2
import json
import time
import argparse
import numpy as np
import torch
from ultralytics import YOLO


# COCO pose keypoint indices used by Ultralytics pose models
NOSE = 0
LEFT_EYE = 1
RIGHT_EYE = 2
LEFT_EAR = 3
RIGHT_EAR = 4
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_ELBOW = 7
RIGHT_ELBOW = 8
LEFT_WRIST = 9
RIGHT_WRIST = 10
LEFT_HIP = 11
RIGHT_HIP = 12
LEFT_KNEE = 13
RIGHT_KNEE = 14
LEFT_ANKLE = 15
RIGHT_ANKLE = 16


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

    # auto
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

        # Run a tiny CUDA op to catch runtime kernel incompatibilities early.
        x = torch.randn(1, 3, 16, 16, device="cuda:0")
        w = torch.randn(4, 3, 3, 3, device="cuda:0")
        _ = torch.nn.functional.conv2d(x, w)
        torch.cuda.synchronize()
        return True, "ok"
    except Exception as exc:
        return False, f"CUDA self-test failed: {exc}"


def midpoint(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    return (p1 + p2) / 2.0


def point_valid(conf: float, threshold: float) -> bool:
    return conf >= threshold


def extract_keypoint_xy_conf(keypoints_xy: np.ndarray, keypoints_conf: np.ndarray, idx: int):
    x, y = keypoints_xy[idx]
    conf = keypoints_conf[idx]
    return np.array([float(x), float(y)], dtype=np.float32), float(conf)


def angle_degrees(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """
    Returns the angle ABC in degrees.
    """
    ba = a - b
    bc = c - b

    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)

    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return 0.0

    cosine = np.dot(ba, bc) / (norm_ba * norm_bc)
    cosine = np.clip(cosine, -1.0, 1.0)
    angle = np.degrees(np.arccos(cosine))
    return float(angle)


def is_standing_pose(
    keypoints_xy: np.ndarray,
    keypoints_conf: np.ndarray,
    kp_conf_threshold: float = 0.40,
    min_leg_angle_deg: float = 145.0,
    min_body_height_ratio: float = 0.45,
    debug: bool = False
):
    """
    Simple heuristic standing detector using pose keypoints.

    Returns:
        (is_standing: bool, debug_info: dict)
    """

    debug_info = {
        "reason": [],
        "checks": {}
    }

    # Required keypoints
    required = [
        LEFT_SHOULDER, RIGHT_SHOULDER,
        LEFT_HIP, RIGHT_HIP,
        LEFT_KNEE, RIGHT_KNEE,
        LEFT_ANKLE, RIGHT_ANKLE
    ]

    for idx in required:
        _, conf = extract_keypoint_xy_conf(keypoints_xy, keypoints_conf, idx)
        if not point_valid(conf, kp_conf_threshold):
            debug_info["reason"].append(f"missing_keypoint_{idx}")
            return False, debug_info

    l_shoulder, _ = extract_keypoint_xy_conf(keypoints_xy, keypoints_conf, LEFT_SHOULDER)
    r_shoulder, _ = extract_keypoint_xy_conf(keypoints_xy, keypoints_conf, RIGHT_SHOULDER)
    l_hip, _ = extract_keypoint_xy_conf(keypoints_xy, keypoints_conf, LEFT_HIP)
    r_hip, _ = extract_keypoint_xy_conf(keypoints_xy, keypoints_conf, RIGHT_HIP)
    l_knee, _ = extract_keypoint_xy_conf(keypoints_xy, keypoints_conf, LEFT_KNEE)
    r_knee, _ = extract_keypoint_xy_conf(keypoints_xy, keypoints_conf, RIGHT_KNEE)
    l_ankle, _ = extract_keypoint_xy_conf(keypoints_xy, keypoints_conf, LEFT_ANKLE)
    r_ankle, _ = extract_keypoint_xy_conf(keypoints_xy, keypoints_conf, RIGHT_ANKLE)

    shoulder_mid = midpoint(l_shoulder, r_shoulder)
    hip_mid = midpoint(l_hip, r_hip)
    knee_mid = midpoint(l_knee, r_knee)
    ankle_mid = midpoint(l_ankle, r_ankle)

    # In image coordinates, smaller y = higher in image
    vertical_order_ok = (
        shoulder_mid[1] < hip_mid[1] < knee_mid[1] < ankle_mid[1]
    )

    debug_info["checks"]["vertical_order_ok"] = vertical_order_ok
    if not vertical_order_ok:
        debug_info["reason"].append("bad_vertical_order")

    # Legs should be fairly straight for standing
    left_leg_angle = angle_degrees(l_hip, l_knee, l_ankle)
    right_leg_angle = angle_degrees(r_hip, r_knee, r_ankle)

    left_leg_ok = left_leg_angle >= min_leg_angle_deg
    right_leg_ok = right_leg_angle >= min_leg_angle_deg
    leg_ok = left_leg_ok or right_leg_ok

    debug_info["checks"]["left_leg_angle"] = left_leg_angle
    debug_info["checks"]["right_leg_angle"] = right_leg_angle
    debug_info["checks"]["leg_ok"] = leg_ok

    if not leg_ok:
        debug_info["reason"].append("legs_not_straight_enough")

    # Full body should have enough vertical spread
    body_height = float(ankle_mid[1] - shoulder_mid[1])
    shoulder_width = float(np.linalg.norm(r_shoulder - l_shoulder))
    if shoulder_width < 1e-6:
        shoulder_width = 1.0

    body_height_ratio = body_height / shoulder_width
    height_ok = body_height_ratio >= min_body_height_ratio

    debug_info["checks"]["body_height"] = body_height
    debug_info["checks"]["shoulder_width"] = shoulder_width
    debug_info["checks"]["body_height_ratio"] = body_height_ratio
    debug_info["checks"]["height_ok"] = height_ok

    if not height_ok:
        debug_info["reason"].append("body_not_tall_enough")

    is_standing = vertical_order_ok and leg_ok and height_ok

    if debug and not is_standing:
        print(f"[DEBUG] standing=False reasons={debug_info['reason']} checks={debug_info['checks']}")

    return is_standing, debug_info


def draw_pose_info(
    frame: np.ndarray,
    box: np.ndarray,
    is_standing: bool,
    person_conf: float,
    debug_info: dict = None
) -> np.ndarray:
    x1, y1, x2, y2 = [int(v) for v in box]
    label = f"person {person_conf:.2f} | standing={is_standing}"

    color = (0, 255, 0) if is_standing else (0, 0, 255)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    text_y = max(20, y1 - 10)
    cv2.putText(
        frame,
        label,
        (x1, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA
    )

    if debug_info is not None:
        if "checks" in debug_info:
            checks = debug_info["checks"]
            if "left_leg_angle" in checks and "right_leg_angle" in checks:
                leg_text = f"L:{checks['left_leg_angle']:.1f} R:{checks['right_leg_angle']:.1f}"
                cv2.putText(
                    frame,
                    leg_text,
                    (x1, text_y + 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                    cv2.LINE_AA
                )

    return frame


def crop_from_box(frame: np.ndarray, box: np.ndarray) -> np.ndarray:
    x1, y1, x2, y2 = [int(v) for v in box]
    h, w = frame.shape[:2]

    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w))
    y2 = max(0, min(y2, h))

    if x2 <= x1 or y2 <= y1:
        return None

    return frame[y1:y2, x1:x2].copy()


def save_jsonl_record(jsonl_path: str, record: dict) -> None:
    def to_json_safe(value):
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

    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(to_json_safe(record), ensure_ascii=False) + "\n")


def process_frame(
    frame: np.ndarray,
    result,
    output_crop_dir: str,
    jsonl_path: str,
    save_standing_only: bool,
    frame_index: int,
    source_name: str,
    debug: bool
) -> np.ndarray:
    annotated = frame.copy()

    boxes = result.boxes
    keypoints = result.keypoints

    if boxes is None or keypoints is None:
        return annotated

    if boxes.xyxy is None or len(boxes.xyxy) == 0:
        return annotated

    boxes_xyxy = boxes.xyxy.cpu().numpy()
    boxes_conf = boxes.conf.cpu().numpy() if boxes.conf is not None else np.zeros(len(boxes_xyxy), dtype=np.float32)
    classes = boxes.cls.cpu().numpy() if boxes.cls is not None else np.zeros(len(boxes_xyxy), dtype=np.float32)

    kpts_xy = keypoints.xy.cpu().numpy()
    kpts_conf = keypoints.conf.cpu().numpy() if keypoints.conf is not None else np.ones((len(boxes_xyxy), 17), dtype=np.float32)

    for i in range(len(boxes_xyxy)):
        cls_id = int(classes[i])

        # Only class 0 = person
        if cls_id != 0:
            continue

        box = boxes_xyxy[i]
        person_conf = float(boxes_conf[i])
        person_kpts_xy = kpts_xy[i]
        person_kpts_conf = kpts_conf[i]

        is_standing, debug_info = is_standing_pose(
            person_kpts_xy,
            person_kpts_conf,
            debug=debug
        )

        annotated = draw_pose_info(
            annotated,
            box,
            is_standing,
            person_conf,
            debug_info
        )

        should_save = is_standing if save_standing_only else True

        crop_path = None
        if should_save:
            crop = crop_from_box(frame, box)
            if crop is not None and crop.size > 0:
                filename = f"{source_name}_frame{frame_index:06d}_person{i:02d}_standing{int(is_standing)}.jpg"
                crop_path = os.path.join(output_crop_dir, filename)
                cv2.imwrite(crop_path, crop)

        record = {
            "source": source_name,
            "frame_index": frame_index,
            "person_index": i,
            "bbox_xyxy": [float(v) for v in box.tolist()],
            "person_conf": person_conf,
            "is_standing": bool(is_standing),
            "crop_path": crop_path,
            "keypoints_xy": person_kpts_xy.tolist(),
            "keypoints_conf": person_kpts_conf.tolist(),
            "debug_info": debug_info
        }
        save_jsonl_record(jsonl_path, record)

    return annotated


def run_on_image(
    model,
    image_path: str,
    output_dir: str,
    save_standing_only: bool,
    conf_threshold: float,
    debug: bool,
    device: str
) -> None:
    ensure_dir(output_dir)
    crop_dir = os.path.join(output_dir, "crops")
    ensure_dir(crop_dir)

    jsonl_path = os.path.join(output_dir, "results.jsonl")

    frame = cv2.imread(image_path)
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    results = model.predict(
        source=frame,
        conf=conf_threshold,
        device=device,
        verbose=False
    )

    result = results[0]
    annotated = process_frame(
        frame=frame,
        result=result,
        output_crop_dir=crop_dir,
        jsonl_path=jsonl_path,
        save_standing_only=save_standing_only,
        frame_index=0,
        source_name=os.path.splitext(os.path.basename(image_path))[0],
        debug=debug
    )

    out_path = os.path.join(output_dir, "annotated_image.jpg")
    cv2.imwrite(out_path, annotated)
    print(f"Saved annotated image to: {out_path}")
    print(f"Saved crops to: {crop_dir}")
    print(f"Saved metadata to: {jsonl_path}")


def run_on_video_or_webcam(
    model,
    source,
    output_dir: str,
    save_standing_only: bool,
    conf_threshold: float,
    show: bool,
    debug: bool,
    max_frames: int,
    device: str
) -> None:
    ensure_dir(output_dir)
    crop_dir = os.path.join(output_dir, "crops")
    ensure_dir(crop_dir)

    jsonl_path = os.path.join(output_dir, "results.jsonl")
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

    inference_times = []
    if show:
        print("[INFO] Live preview enabled. Press 'q' in the preview window to stop.")
    else:
        print("[INFO] Live preview is disabled. Use --show to open a window.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            start = time.time()
            results = model.predict(
                source=frame,
                conf=conf_threshold,
                device=device,
                verbose=False
            )
            elapsed = time.time() - start
            inference_times.append(elapsed)

            result = results[0]
            annotated = process_frame(
                frame=frame,
                result=result,
                output_crop_dir=crop_dir,
                jsonl_path=jsonl_path,
                save_standing_only=save_standing_only,
                frame_index=frame_index,
                source_name=source_name,
                debug=debug
            )

            fps_text = f"Inference FPS: {1.0 / elapsed:.2f}" if elapsed > 0 else "Inference FPS: inf"
            cv2.putText(
                annotated,
                fps_text,
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )

            writer.write(annotated)

            if show:
                cv2.imshow("Pose Pipeline Test", annotated)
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

    avg_ms = (sum(inference_times) / len(inference_times)) * 1000.0 if inference_times else 0.0
    avg_fps = 1.0 / (sum(inference_times) / len(inference_times)) if inference_times and sum(inference_times) > 0 else 0.0

    print(f"Saved annotated video to: {video_out_path}")
    print(f"Saved crops to: {crop_dir}")
    print(f"Saved metadata to: {jsonl_path}")
    print(f"Processed frames: {frame_index}")
    print(f"Average inference time: {avg_ms:.2f} ms/frame")
    print(f"Average inference FPS: {avg_fps:.2f}")


def parse_args():
    parser = argparse.ArgumentParser(description="Test whether a pose model can do both person extraction and standing detection.")
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11n-pose.pt",
        help="Path or model name, for example: yolo11n-pose.pt"
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Input source: image path, video path, or webcam index as string '0'"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="pose_test_output",
        help="Directory where results will be saved"
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for detection"
    )
    parser.add_argument(
        "--save_standing_only",
        action="store_true",
        help="If set, only save crops of standing persons"
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show live preview window"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print extra debug output for standing detection"
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=0,
        help="Maximum number of frames to process for video/webcam. 0 means unlimited."
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Inference device: auto (default), cpu, or cuda"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    model = YOLO(args.model)
    device = resolve_inference_device(args.device)
    print(f"[INFO] Using inference device: {device}")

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
            model=model,
            image_path=source,
            output_dir=args.output_dir,
            save_standing_only=args.save_standing_only,
            conf_threshold=args.conf,
            debug=args.debug,
            device=device
        )
    else:
        run_on_video_or_webcam(
            model=model,
            source=source,
            output_dir=args.output_dir,
            save_standing_only=args.save_standing_only,
            conf_threshold=args.conf,
            show=show,
            debug=args.debug,
            max_frames=args.max_frames,
            device=device
        )


if __name__ == "__main__":
    main()