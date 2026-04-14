from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import cv2
import yaml
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "pretrained_model.yaml"

DEEPFASHION2_CLASS_NAMES = {
    1: "short_sleeved_shirt",
    2: "long_sleeved_shirt",
    3: "short_sleeved_outwear",
    4: "long_sleeved_outwear",
    5: "vest",
    6: "sling",
    7: "shorts",
    8: "trousers",
    9: "skirt",
    10: "short_sleeved_dress",
    11: "long_sleeved_dress",
    12: "vest_dress",
    13: "sling_dress",
}


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML object at root in {path}")
    return data


def resolve_path(project_root: Path, value: str) -> Path:
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate
    return (project_root / candidate).resolve()


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Open camera and run live inference with the downloaded YOLO model."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to pretrained model YAML config.",
    )
    parser.add_argument(
        "--camera-id",
        type=int,
        default=0,
        help="OpenCV camera index (default: 0).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=960,
        help="Inference image size for YOLO (default: 960).",
    )
    parser.add_argument(
        "--show-masks",
        action="store_true",
        help="Render segmentation masks in the output view.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Inference device for Ultralytics (default: cpu, e.g. 'cpu', '0').",
    )
    return parser.parse_args(argv)


def read_runtime_config(config_path: Path) -> tuple[Path, float, float, int]:
    cfg = load_yaml(config_path)
    project_root = Path(cfg.get("project_root", ".")).resolve()

    model_cfg = cfg.get("model", {})
    inf_cfg = cfg.get("inference", {})

    local_model_path = resolve_path(project_root, str(model_cfg.get("local_model_path", "")))
    if not local_model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {local_model_path}. Run src/demo/download_model.py first."
        )

    conf = float(inf_cfg.get("conf_threshold", 0.25))
    iou = float(inf_cfg.get("iou_threshold", 0.45))
    class_id_offset = int(inf_cfg.get("class_id_offset", 1))
    return local_model_path, conf, iou, class_id_offset


def draw_label(frame: Any, x1: int, y1: int, label: str) -> None:
    cv2.putText(
        frame,
        label,
        (x1, max(20, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )


def run_camera(
    model_path: Path,
    camera_id: int,
    conf: float,
    iou: float,
    class_id_offset: int,
    imgsz: int,
    show_masks: bool,
    device: str,
) -> int:
    model = YOLO(str(model_path))
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {camera_id}")

    window_name = "DeepFashion2 Live Inference (press q to quit)"
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[WARN] Failed to read frame from camera.")
                break

            results = model.predict(
                source=frame,
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                device=device,
                verbose=False,
            )

            if not results:
                cv2.imshow(window_name, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            result = results[0]
            if show_masks:
                rendered = result.plot(conf=False)
            else:
                rendered = frame.copy()

            boxes = result.boxes
            if boxes is not None and boxes.xyxy is not None and boxes.cls is not None:
                xyxy = boxes.xyxy.cpu().numpy().astype(int)
                classes = boxes.cls.cpu().numpy().astype(int)
                for box, cls_id in zip(xyxy, classes):
                    x1, y1, x2, y2 = box.tolist()
                    class_id = cls_id + class_id_offset
                    class_name = DEEPFASHION2_CLASS_NAMES.get(class_id, f"class_{class_id}")
                    cv2.rectangle(rendered, (x1, y1), (x2, y2), (0, 220, 0), 2)
                    draw_label(rendered, x1, y1, class_name)

            cv2.imshow(window_name, rendered)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])
    model_path, conf, iou, class_id_offset = read_runtime_config(args.config.resolve())
    return run_camera(
        model_path=model_path,
        camera_id=args.camera_id,
        conf=conf,
        iou=iou,
        class_id_offset=class_id_offset,
        imgsz=args.imgsz,
        show_masks=args.show_masks,
        device=args.device,
    )


if __name__ == "__main__":
    raise SystemExit(main())
