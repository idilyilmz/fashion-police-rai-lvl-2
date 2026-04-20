from __future__ import annotations

import base64
import io
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image
from ultralytics import YOLO

try:
    import mediapipe as mp
except ImportError:  # pragma: no cover - optional runtime dependency
    mp = None

DEFAULT_DEEPFASHION2_CLASS_NAMES = {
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

DEFAULT_PEOPLE_CLOTHING_CLASS_NAMES = {
    1: "upper_body",
    2: "lower_body",
    3: "full_body",
    4: "shoes",
    5: "accessories",
    6: "skin",
    7: "hair",
    8: "other",
}

SCORE_FEATURES = [
    "formality",
    "expression",
    "practicality",
    "casualness",
    "layering",
    "coverage_score",
    "palette_neutrality",
    "upper_lower_contrast_score",
]

SCORE_WEIGHTS = {
    "formality": 1.4,
    "expression": 1.4,
    "practicality": 1.1,
    "casualness": 1.2,
    "layering": 0.8,
    "coverage_score": 0.8,
    "palette_neutrality": 1.1,
    "upper_lower_contrast_score": 1.0,
}

DIRECTION_PROTOTYPES = {
    "Finance": {
        "formality": 0.95,
        "expression": 0.10,
        "practicality": 0.35,
        "casualness": 0.10,
        "layering": 0.45,
        "coverage_score": 0.85,
        "palette_neutrality": 0.90,
        "upper_lower_contrast_score": 0.20,
    },
    "Corporate": {
        "formality": 0.80,
        "expression": 0.20,
        "practicality": 0.45,
        "casualness": 0.25,
        "layering": 0.60,
        "coverage_score": 0.80,
        "palette_neutrality": 0.80,
        "upper_lower_contrast_score": 0.25,
    },
    "Research": {
        "formality": 0.35,
        "expression": 0.15,
        "practicality": 0.70,
        "casualness": 0.40,
        "layering": 0.45,
        "coverage_score": 0.75,
        "palette_neutrality": 0.75,
        "upper_lower_contrast_score": 0.20,
    },
    "Startup": {
        "formality": 0.45,
        "expression": 0.40,
        "practicality": 0.45,
        "casualness": 0.65,
        "layering": 0.35,
        "coverage_score": 0.60,
        "palette_neutrality": 0.55,
        "upper_lower_contrast_score": 0.45,
    },
    "Creative": {
        "formality": 0.30,
        "expression": 0.90,
        "practicality": 0.25,
        "casualness": 0.60,
        "layering": 0.40,
        "coverage_score": 0.50,
        "palette_neutrality": 0.20,
        "upper_lower_contrast_score": 0.80,
    },
}

# Direction priors are intentionally neutral to avoid persistent label bias.
DIRECTION_PRIORS = {
    "Finance": 1.00,
    "Corporate": 1.00,
    "Research": 1.00,
    "Startup": 1.00,
    "Creative": 1.00,
}

# Global balancing controls for direction probabilities.
# Higher temperature flattens peaks; uniform blend reduces overconfident collapse.
DIRECTION_SCORE_TEMPERATURE = 1.15
DIRECTION_UNIFORM_BLEND = 0.10

DEFAULT_CLASS_GROUPS_BY_TAXONOMY: dict[str, dict[str, set[int]]] = {
    "deepfashion2": {
        "long_sleeve_upper": {2, 4, 11},
        "short_sleeve_upper": {1, 3, 10},
        "outerwear": {3, 4},
        "vest": {5, 12},
        "sling": {6, 13},
        "trousers": {8},
        "shorts": {7},
        "skirt": {9},
        "dress": {10, 11, 12, 13},
        "upper_color": {1, 2, 3, 4, 5, 6, 10, 11, 12, 13},
        "lower_color": {7, 8, 9, 10, 11, 12, 13},
        "accessory": {6, 13},
        "skin": set(),
        "hair": set(),
    },
    "peopleclothing": {
        "long_sleeve_upper": {1},
        "short_sleeve_upper": {1},
        "outerwear": {3},
        "vest": set(),
        "sling": set(),
        "trousers": {2},
        "shorts": set(),
        "skirt": set(),
        "dress": {3},
        "upper_color": {1, 3},
        "lower_color": {2, 3, 4},
        "accessory": {5},
        "skin": {6},
        "hair": {7},
    },
}

_MODEL: YOLO | None = None
_RUNTIME: dict[str, Any] | None = None

NOSE_IDX = 0
LEFT_SHOULDER_IDX = 11
RIGHT_SHOULDER_IDX = 12
LEFT_ELBOW_IDX = 13
RIGHT_ELBOW_IDX = 14
LEFT_WRIST_IDX = 15
RIGHT_WRIST_IDX = 16
LEFT_HIP_IDX = 23
RIGHT_HIP_IDX = 24


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def _resolve_work_direction_model_path(project_root: Path, configured_path: str) -> Path:
    # Prefer the model downloaded via src/model/segmentation/download_model.py for the 4th button flow.
    preferred_candidates = [
        project_root / "checkpoints/segmentation_model/segmentation_model/yolo26l-seg/run 1 14 april/weights/best.pt",
        project_root / "checkpoints/segmentation_model/best.pt",
    ]
    for candidate in preferred_candidates:
        if candidate.exists():
            return candidate.resolve()

    configured = Path(configured_path)
    if not configured.is_absolute():
        configured = (project_root / configured).resolve()
    return configured


def _load_runtime_config() -> dict[str, Any]:
    config_path = Path("src/demo/configs/pretrained_model.yaml")
    with config_path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}

    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid runtime config in {config_path}")

    project_root = Path(cfg.get("project_root", ".")).resolve()
    model_cfg = cfg.get("model", {})
    inf_cfg = cfg.get("inference", {})

    local_model_path_raw = str(model_cfg.get("local_model_path", "")).strip()
    if not local_model_path_raw:
        local_model_path_raw = "src/demo/artifacts/deepfashion2_yolov8s-seg.pt"

    local_model_path = _resolve_work_direction_model_path(project_root, local_model_path_raw)

    return {
        "model_path": local_model_path,
        "conf": float(inf_cfg.get("conf_threshold", 0.25)),
        "min_item_confidence": float(inf_cfg.get("min_item_confidence", 0.30)),
        "iou": float(inf_cfg.get("iou_threshold", 0.45)),
        "class_id_offset": int(inf_cfg.get("class_id_offset", 1)),
        "imgsz": int(inf_cfg.get("imgsz", 960)),
        "device": str(inf_cfg.get("device", "cpu")),
        "class_names": inf_cfg.get("class_names", {}),
        "class_groups": inf_cfg.get("class_groups", {}),
        "taxonomy": str(inf_cfg.get("taxonomy", "auto")).strip().lower(),
    }


def _normalize_class_name_map(raw_class_names: Any) -> dict[int, str]:
    if not isinstance(raw_class_names, dict):
        return {}

    parsed: dict[int, str] = {}
    for key, value in raw_class_names.items():
        try:
            cid = int(key)
        except (TypeError, ValueError):
            continue
        label = str(value).strip()
        if label:
            parsed[cid] = label
    return parsed


def _extract_model_class_name_map(model: YOLO, class_id_offset: int) -> dict[int, str]:
    names = getattr(model, "names", None)
    if isinstance(names, list):
        return {
            int(raw_id + class_id_offset): str(label)
            for raw_id, label in enumerate(names)
        }
    if isinstance(names, dict):
        parsed: dict[int, str] = {}
        for raw_id, label in names.items():
            try:
                final_id = int(raw_id) + class_id_offset
            except (TypeError, ValueError):
                continue
            parsed[final_id] = str(label)
        return parsed
    return {}


def _resolve_class_name_map(runtime: dict[str, Any], model: YOLO) -> dict[int, str]:
    configured = _normalize_class_name_map(runtime.get("class_names", {}))
    from_model = _extract_model_class_name_map(model, int(runtime.get("class_id_offset", 1)))

    if configured and from_model:
        return {**from_model, **configured}
    if configured:
        return configured
    if from_model:
        return from_model

    class_offset = int(runtime.get("class_id_offset", 1))
    if class_offset == 1:
        return dict(DEFAULT_DEEPFASHION2_CLASS_NAMES)
    return {
        int(raw_id): name
        for raw_id, name in DEFAULT_DEEPFASHION2_CLASS_NAMES.items()
    }


def _infer_taxonomy(runtime: dict[str, Any], class_name_map: dict[int, str]) -> str:
    forced = str(runtime.get("taxonomy", "auto")).strip().lower()
    if forced in DEFAULT_CLASS_GROUPS_BY_TAXONOMY:
        return forced

    normalized_names = {name.strip().lower() for name in class_name_map.values()}
    if {"upper_body", "lower_body", "full_body"}.issubset(normalized_names):
        return "peopleclothing"
    return "deepfashion2"


def _resolve_class_groups(runtime: dict[str, Any], taxonomy: str) -> dict[str, set[int]]:
    base = {
        key: set(value)
        for key, value in DEFAULT_CLASS_GROUPS_BY_TAXONOMY[taxonomy].items()
    }

    overrides = runtime.get("class_groups", {})
    if not isinstance(overrides, dict):
        return base

    for key, value in overrides.items():
        if key not in base:
            continue
        if isinstance(value, (list, tuple, set)):
            ids: set[int] = set()
            for item in value:
                try:
                    ids.add(int(item))
                except (TypeError, ValueError):
                    continue
            base[key] = ids
    return base


def _get_runtime() -> dict[str, Any]:
    global _RUNTIME
    if _RUNTIME is None:
        _RUNTIME = _load_runtime_config()
    return _RUNTIME


def _get_model() -> YOLO:
    global _MODEL
    runtime = _get_runtime()
    model_path = Path(runtime["model_path"])
    if not model_path.exists():
        raise FileNotFoundError(
            f"Work-direction model not found at {model_path}. "
            "Run src/model/segmentation/download_model.py or src/demo/download_model.py first."
        )

    if _MODEL is None:
        _MODEL = YOLO(str(model_path))
    return _MODEL


@lru_cache(maxsize=1)
def _get_mediapipe_pose_estimator():
    if mp is None:
        raise ImportError(
            "Pose detection requires mediapipe. Install it with: pip install mediapipe"
        )

    return mp.solutions.pose.Pose(
        static_image_mode=True,
        model_complexity=1,
        min_detection_confidence=0.45,
        min_tracking_confidence=0.45,
    )


def _image_to_base64(pil_image: Image.Image) -> str:
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def check_pose_from_bytes(
    image_bytes: bytes,
    conf: float = 0.25,
    imgsz: int = 640,
) -> dict[str, Any]:
    _ = (conf, imgsz)

    pose_estimator = _get_mediapipe_pose_estimator()

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    rgb_image = np.array(image)

    result = pose_estimator.process(rgb_image)
    if result is None or result.pose_landmarks is None:
        return {
            "has_pose": False,
            "person_count": 0,
            "max_confidence": 0.0,
        }

    landmarks = result.pose_landmarks.landmark
    max_confidence = max(float(getattr(lm, "visibility", 0.0)) for lm in landmarks)

    return {
        "has_pose": True,
        "person_count": 1,
        "max_confidence": max_confidence,
    }


def check_surrender_pose_from_bytes(
    image_bytes: bytes,
    conf: float = 0.25,
    imgsz: int = 640,
    keypoint_confidence: float = 0.20,
) -> dict[str, Any]:
    _ = (conf, imgsz)

    pose_estimator = _get_mediapipe_pose_estimator()

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    rgb_image = np.array(image)

    result = pose_estimator.process(rgb_image)
    if result is None or result.pose_landmarks is None:
        return {
            "has_pose": False,
            "has_surrender_pose": False,
            "has_photo_pose": False,
            "capture_pose_detected": False,
            "pose_type": "none",
            "person_count": 0,
            "max_confidence": 0.0,
        }

    landmarks = result.pose_landmarks.landmark

    def valid(idx: int) -> bool:
        if idx >= len(landmarks):
            return False
        visibility = float(getattr(landmarks[idx], "visibility", 0.0))
        return visibility >= float(keypoint_confidence)

    left_shoulder = landmarks[LEFT_SHOULDER_IDX]
    right_shoulder = landmarks[RIGHT_SHOULDER_IDX]
    left_wrist = landmarks[LEFT_WRIST_IDX]
    right_wrist = landmarks[RIGHT_WRIST_IDX]
    left_elbow = landmarks[LEFT_ELBOW_IDX]
    right_elbow = landmarks[RIGHT_ELBOW_IDX]
    left_hip = landmarks[LEFT_HIP_IDX]
    right_hip = landmarks[RIGHT_HIP_IDX]
    head = landmarks[NOSE_IDX]

    required_photo = [
        LEFT_SHOULDER_IDX,
        RIGHT_SHOULDER_IDX,
        LEFT_ELBOW_IDX,
        RIGHT_ELBOW_IDX,
        LEFT_HIP_IDX,
        RIGHT_HIP_IDX,
    ]
    required_surrender = [
        LEFT_SHOULDER_IDX,
        RIGHT_SHOULDER_IDX,
        LEFT_WRIST_IDX,
        RIGHT_WRIST_IDX,
        NOSE_IDX,
    ]

    has_required_photo = all(valid(idx) for idx in required_photo)
    has_required_surrender = all(valid(idx) for idx in required_surrender)
    left_wrist_valid = valid(LEFT_WRIST_IDX)
    right_wrist_valid = valid(RIGHT_WRIST_IDX)

    shoulder_width = abs(float(right_shoulder.x) - float(left_shoulder.x))
    shoulder_width = max(0.08, shoulder_width)

    left_hand_up = left_wrist_valid and float(left_wrist.y) <= float(left_shoulder.y) + 0.04
    right_hand_up = right_wrist_valid and float(right_wrist.y) <= float(right_shoulder.y) + 0.04

    left_near_head = left_wrist_valid and abs(float(left_wrist.x) - float(head.x)) <= 1.3 * shoulder_width
    right_near_head = right_wrist_valid and abs(float(right_wrist.x) - float(head.x)) <= 1.3 * shoulder_width

    has_surrender_pose = bool(
        has_required_surrender
        and left_hand_up
        and right_hand_up
        and left_near_head
        and right_near_head
    )

    # "Photo pose": standing upright with both hands lowered near the hips.
    shoulders_level = abs(float(left_shoulder.y) - float(right_shoulder.y)) <= 0.08
    hips_level = abs(float(left_hip.y) - float(right_hip.y)) <= 0.10
    torso_upright = (
        float(left_shoulder.y) < float(left_hip.y)
        and float(right_shoulder.y) < float(right_hip.y)
    )
    left_hand_lowered = (
        float(left_wrist.y) >= float(left_shoulder.y) + 0.08
        if left_wrist_valid
        else float(left_elbow.y) >= float(left_shoulder.y) + 0.06
    )
    right_hand_lowered = (
        float(right_wrist.y) >= float(right_shoulder.y) + 0.08
        if right_wrist_valid
        else float(right_elbow.y) >= float(right_shoulder.y) + 0.06
    )
    hands_lowered = left_hand_lowered and right_hand_lowered
    elbows_lowered = (
        float(left_elbow.y) >= float(left_shoulder.y)
        and float(right_elbow.y) >= float(right_shoulder.y)
    )
    left_hand_near_hip = (
        abs(float(left_wrist.x) - float(left_hip.x)) <= 1.45 * shoulder_width
        if left_wrist_valid
        else abs(float(left_elbow.x) - float(left_hip.x)) <= 1.20 * shoulder_width
    )
    right_hand_near_hip = (
        abs(float(right_wrist.x) - float(right_hip.x)) <= 1.45 * shoulder_width
        if right_wrist_valid
        else abs(float(right_elbow.x) - float(right_hip.x)) <= 1.20 * shoulder_width
    )
    has_photo_pose = bool(
        has_required_photo
        and shoulders_level
        and hips_level
        and torso_upright
        and hands_lowered
        and elbows_lowered
        and (left_hand_near_hip or not left_wrist_valid)
        and (right_hand_near_hip or not right_wrist_valid)
    )

    capture_pose_detected = bool(has_surrender_pose or has_photo_pose)
    pose_type = "surrender" if has_surrender_pose else ("photo" if has_photo_pose else "none")
    max_confidence = max(float(getattr(lm, "visibility", 0.0)) for lm in landmarks)

    return {
        "has_pose": True,
        "has_surrender_pose": has_surrender_pose,
        "has_photo_pose": has_photo_pose,
        "capture_pose_detected": capture_pose_detected,
        "pose_type": pose_type,
        "person_count": 1,
        "max_confidence": max_confidence,
    }


def detect_clothing_items_live(
    frame_bgr: np.ndarray,
    live_imgsz: int | None = None,
    max_det: int = 10,
) -> list[dict[str, Any]]:
    runtime = _get_runtime()
    model = _get_model()
    class_name_map = _resolve_class_name_map(runtime, model)

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    inference_size = int(live_imgsz) if live_imgsz is not None else min(int(runtime["imgsz"]), 640)
    detections_limit = max(1, int(max_det))

    results = model.predict(
        source=frame_rgb,
        conf=runtime["conf"],
        iou=runtime["iou"],
        imgsz=inference_size,
        max_det=detections_limit,
        device=runtime["device"],
        verbose=False,
    )

    if not results:
        return []

    result = results[0]
    boxes = result.boxes
    if boxes is None or boxes.xyxy is None or boxes.cls is None:
        return []

    class_offset = int(runtime["class_id_offset"])
    min_item_confidence = float(runtime.get("min_item_confidence", 0.30))
    xyxy = boxes.xyxy.cpu().numpy().astype(int)
    classes = boxes.cls.cpu().numpy().astype(int)
    confs = boxes.conf.cpu().numpy() if boxes.conf is not None else np.ones(len(classes))

    detections: list[dict[str, Any]] = []
    for box, raw_cls, conf in zip(xyxy, classes, confs):
        if float(conf) < min_item_confidence:
            continue
        x1, y1, x2, y2 = [int(v) for v in box.tolist()]
        class_id = int(raw_cls + class_offset)
        detections.append(
            {
                "bbox": [x1, y1, x2, y2],
                "class_id": class_id,
                "class_name": class_name_map.get(class_id, f"class_{class_id}"),
                "confidence": float(conf),
            }
        )

    return detections


def draw_clothing_detections(frame_bgr: np.ndarray, detections: list[dict[str, Any]]) -> np.ndarray:
    rendered = frame_bgr.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det.get("bbox", [0, 0, 0, 0])]
        label = str(det.get("class_name", "item"))

        cv2.rectangle(rendered, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(
            rendered,
            label,
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 220, 0),
            2,
            cv2.LINE_AA,
        )

    return rendered


def _result_has_detections(result: Any, min_confidence: float = 0.0) -> bool:
    boxes = getattr(result, "boxes", None)
    if boxes is None or getattr(boxes, "cls", None) is None:
        return False
    if int(boxes.cls.numel()) <= 0:
        return False

    confs = getattr(boxes, "conf", None)
    if confs is None:
        return True

    return bool((confs >= float(min_confidence)).any().item())


def _compute_color_ratios(rgb_image: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    if mask.sum() == 0:
        return {"neutral": 0.0, "dark": 0.0, "vivid": 0.0}

    hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)
    pixels = hsv[mask]

    sat = pixels[:, 1].astype(np.float32)
    val = pixels[:, 2].astype(np.float32)

    dark = val < 70
    neutral = sat < 55
    vivid = (sat > 120) & (val > 80)

    total = max(1, len(pixels))
    return {
        "neutral": float(neutral.sum() / total),
        "dark": float(dark.sum() / total),
        "vivid": float(vivid.sum() / total),
    }


def _compute_contrast(rgb_image: np.ndarray, upper_mask: np.ndarray, lower_mask: np.ndarray) -> float:
    if upper_mask.sum() == 0 or lower_mask.sum() == 0:
        return 0.0

    upper_mean = rgb_image[upper_mask].mean(axis=0)
    lower_mean = rgb_image[lower_mask].mean(axis=0)
    dist = np.linalg.norm(upper_mean - lower_mean)
    max_dist = np.sqrt(3 * (255.0 ** 2))
    return _clamp(float(dist / max_dist))


def _bool_feature(class_area: dict[int, int], class_ids: set[int]) -> float:
    return 1.0 if any(class_area.get(cid, 0) > 0 for cid in class_ids) else 0.0


def _union_ratio(class_masks: dict[int, np.ndarray], class_ids: set[int], denom: int) -> float:
    if denom <= 0:
        return 0.0

    masks = [class_masks[cid] for cid in class_ids if cid in class_masks]
    if not masks:
        return 0.0

    merged = np.any(np.stack(masks, axis=0), axis=0)
    return float(merged.sum() / denom)


def _extract_features(
    rgb_image: np.ndarray,
    class_masks: dict[int, np.ndarray],
    class_area: dict[int, int],
    class_groups: dict[str, set[int]],
) -> tuple[dict[str, float], dict[str, float], dict[str, float], float]:
    image_h, image_w = rgb_image.shape[:2]
    image_area = max(1, image_h * image_w)

    if not class_masks:
        empty_presence = {
            "has_long_sleeve_upper": 0.0,
            "has_short_sleeve_upper": 0.0,
            "has_outerwear": 0.0,
            "has_vest": 0.0,
            "has_sling": 0.0,
            "has_trousers": 0.0,
            "has_shorts": 0.0,
            "has_skirt": 0.0,
            "has_dress": 0.0,
        }
        empty_area = {
            "upper_area_ratio": 0.0,
            "lower_area_ratio": 0.0,
            "outerwear_area_ratio": 0.0,
            "dress_area_ratio": 0.0,
            "accessory_area_ratio": 0.0,
            "coverage": 0.0,
        }
        empty_color = {
            "upper_neutral_ratio": 0.0,
            "lower_neutral_ratio": 0.0,
            "upper_dark_ratio": 0.0,
            "lower_dark_ratio": 0.0,
            "upper_vivid_ratio": 0.0,
            "lower_vivid_ratio": 0.0,
            "upper_lower_contrast": 0.0,
        }
        return empty_presence, empty_area, empty_color, 0.0

    all_masks = np.stack(list(class_masks.values()), axis=0)
    clothing_union = np.any(all_masks, axis=0)
    total_clothing_area = int(clothing_union.sum())
    total_clothing_area = max(1, total_clothing_area)
    clothing_area_ratio_image = total_clothing_area / image_area

    long_sleeve_ids = class_groups["long_sleeve_upper"]
    short_sleeve_ids = class_groups["short_sleeve_upper"]
    outerwear_ids = class_groups["outerwear"]
    vest_ids = class_groups["vest"]
    sling_ids = class_groups["sling"]
    trousers_ids = class_groups["trousers"]
    shorts_ids = class_groups["shorts"]
    skirt_ids = class_groups["skirt"]
    dress_ids = class_groups["dress"]
    upper_color_ids = class_groups["upper_color"]
    lower_color_ids = class_groups["lower_color"]
    accessory_ids = class_groups["accessory"]
    skin_ids = class_groups["skin"]

    skin_area_ratio_image = _union_ratio(class_masks, skin_ids, image_area)

    long_sleeve_presence = _bool_feature(class_area, long_sleeve_ids)
    short_sleeve_presence = _bool_feature(class_area, short_sleeve_ids)

    if long_sleeve_ids == short_sleeve_ids and long_sleeve_ids:
        upper_present = _bool_feature(class_area, long_sleeve_ids)
        long_sleeve_presence = upper_present * (1.0 if skin_area_ratio_image <= 0.11 else 0.0)
        short_sleeve_presence = upper_present * (1.0 if skin_area_ratio_image >= 0.08 else 0.0)

    presence_features = {
        "has_long_sleeve_upper": long_sleeve_presence,
        "has_short_sleeve_upper": short_sleeve_presence,
        "has_outerwear": _bool_feature(class_area, outerwear_ids),
        "has_vest": _bool_feature(class_area, vest_ids),
        "has_sling": _bool_feature(class_area, sling_ids),
        "has_trousers": _bool_feature(class_area, trousers_ids),
        "has_shorts": _bool_feature(class_area, shorts_ids),
        "has_skirt": _bool_feature(class_area, skirt_ids),
        "has_dress": _bool_feature(class_area, dress_ids),
    }

    upper_area_ratio = _union_ratio(class_masks, upper_color_ids, total_clothing_area)
    lower_area_ratio = _union_ratio(class_masks, lower_color_ids, total_clothing_area)
    outerwear_area_ratio = _union_ratio(class_masks, outerwear_ids, total_clothing_area)
    dress_area_ratio = _union_ratio(class_masks, dress_ids, total_clothing_area)
    accessory_area_ratio = _union_ratio(class_masks, accessory_ids, total_clothing_area)

    coverage = _clamp(
        0.22
        + 0.28 * upper_area_ratio
        + 0.24 * lower_area_ratio
        + 0.28 * dress_area_ratio
        + 0.18 * outerwear_area_ratio
        + 0.10 * presence_features["has_long_sleeve_upper"]
        - 0.18 * presence_features["has_shorts"]
        - 0.08 * presence_features["has_sling"]
    )

    upper_mask = np.any(
        np.stack([class_masks[cid] for cid in upper_color_ids if cid in class_masks], axis=0),
        axis=0,
    ) if any(cid in class_masks for cid in upper_color_ids) else np.zeros_like(clothing_union)
    lower_mask = np.any(
        np.stack([class_masks[cid] for cid in lower_color_ids if cid in class_masks], axis=0),
        axis=0,
    ) if any(cid in class_masks for cid in lower_color_ids) else np.zeros_like(clothing_union)

    upper_colors = _compute_color_ratios(rgb_image, upper_mask)
    lower_colors = _compute_color_ratios(rgb_image, lower_mask)
    contrast = _compute_contrast(rgb_image, upper_mask, lower_mask)

    color_features = {
        "upper_neutral_ratio": upper_colors["neutral"],
        "lower_neutral_ratio": lower_colors["neutral"],
        "upper_dark_ratio": upper_colors["dark"],
        "lower_dark_ratio": lower_colors["dark"],
        "upper_vivid_ratio": upper_colors["vivid"],
        "lower_vivid_ratio": lower_colors["vivid"],
        "upper_lower_contrast": contrast,
    }

    area_features = {
        "upper_area_ratio": upper_area_ratio,
        "lower_area_ratio": lower_area_ratio,
        "outerwear_area_ratio": outerwear_area_ratio,
        "dress_area_ratio": dress_area_ratio,
        "accessory_area_ratio": accessory_area_ratio,
        "coverage": coverage,
        "skin_area_ratio_image": skin_area_ratio_image,
    }

    return presence_features, area_features, color_features, float(clothing_area_ratio_image)


def _compute_style_scores(
    presence: dict[str, float],
    area: dict[str, float],
    color: dict[str, float],
) -> dict[str, float]:
    palette_neutrality = _clamp(
        (0.55 * color["upper_neutral_ratio"]) + (0.45 * color["lower_neutral_ratio"])
    )

    avg_vivid = 0.5 * (color["upper_vivid_ratio"] + color["lower_vivid_ratio"])

    layering = _clamp(
        0.50 * presence["has_outerwear"]
        + 0.35 * presence["has_vest"]
        + 0.15 * max(presence["has_short_sleeve_upper"], presence["has_long_sleeve_upper"])
    )

    formality = _clamp(
        0.25
        + 0.23 * presence["has_long_sleeve_upper"]
        + 0.20 * presence["has_trousers"]
        + 0.14 * area["outerwear_area_ratio"]
        + 0.18 * area["coverage"]
        + 0.14 * palette_neutrality
        - 0.17 * presence["has_shorts"]
        - 0.13 * presence["has_sling"]
        - 0.10 * avg_vivid
    )

    expression = _clamp(
        0.08
        + 0.42 * avg_vivid
        + 0.24 * color["upper_lower_contrast"]
        + 0.12 * presence["has_sling"]
        + 0.09 * presence["has_skirt"]
        + 0.09 * presence["has_dress"]
    )

    practicality = _clamp(
        0.20
        + 0.24 * presence["has_outerwear"]
        + 0.17 * presence["has_vest"]
        + 0.20 * presence["has_trousers"]
        + 0.20 * area["coverage"]
        + 0.19 * layering
    )

    casualness = _clamp(
        0.20
        + 0.32 * presence["has_shorts"]
        + 0.18 * presence["has_short_sleeve_upper"]
        + 0.12 * presence["has_sling"]
        + 0.22 * (1.0 - formality)
        + 0.15 * (1.0 - area["coverage"])
    )

    return {
        "formality": formality,
        "expression": expression,
        "practicality": practicality,
        "casualness": casualness,
        "layering": layering,
        "coverage_score": area["coverage"],
        "palette_neutrality": palette_neutrality,
        "upper_lower_contrast_score": color["upper_lower_contrast"],
    }


def _score_directions(style_scores: dict[str, float]) -> tuple[list[dict[str, float | str]], float, float]:
    raw_scores: list[tuple[str, float]] = []
    weight_total = sum(SCORE_WEIGHTS.values())

    for direction, prototype in DIRECTION_PROTOTYPES.items():
        contribution_sum = 0.0
        for feature in SCORE_FEATURES:
            weight = SCORE_WEIGHTS[feature]
            distance = abs(style_scores[feature] - prototype[feature])
            similarity = (1.0 - distance) ** 1.35
            contribution_sum += weight * similarity
        raw_score = _clamp(contribution_sum / weight_total)
        raw_score = _clamp(raw_score * float(DIRECTION_PRIORS.get(direction, 1.0)))
        raw_scores.append((direction, raw_score))

    raw_scores.sort(key=lambda item: item[1], reverse=True)
    stabilized_scores = [max(score, 1e-6) for _, score in raw_scores]
    temperature = max(float(DIRECTION_SCORE_TEMPERATURE), 1e-6)
    power = 1.0 / temperature
    softened = [score ** power for score in stabilized_scores]

    total_soft = max(sum(softened), 1e-6)
    soft_probs = [value / total_soft for value in softened]

    uniform = 1.0 / max(1, len(raw_scores))
    blend = _clamp(float(DIRECTION_UNIFORM_BLEND))
    balanced_probs = [((1.0 - blend) * p) + (blend * uniform) for p in soft_probs]

    ranked = [
        {
            "direction": direction,
            "score": float(prob),
            "raw_score": float(score),
        }
        for (direction, score), prob in zip(raw_scores, balanced_probs)
    ]

    top_score = raw_scores[0][1]
    second_score = raw_scores[1][1] if len(raw_scores) > 1 else 0.0
    score_gap = max(0.0, top_score - second_score)
    return ranked, float(top_score), float(score_gap)


def _build_explanation(
    predicted_direction: str,
    style_scores: dict[str, float],
    presence: dict[str, float],
    area: dict[str, float],
    color: dict[str, float],
    uncertain: bool,
) -> str:
    reasons: list[str] = []

    if style_scores["formality"] >= 0.62:
        if presence["has_long_sleeve_upper"] and presence["has_trousers"]:
            reasons.append("high formality from long sleeves with trousers")
        else:
            reasons.append("a relatively formal silhouette")

    if style_scores["palette_neutrality"] >= 0.60:
        reasons.append("mostly neutral color palette")

    if style_scores["expression"] >= 0.58:
        reasons.append("higher visual expression from vivid colors or contrast")

    if style_scores["practicality"] >= 0.58:
        if presence["has_outerwear"] or presence["has_vest"]:
            reasons.append("practical look supported by layering pieces")
        else:
            reasons.append("practical appearance with balanced coverage")

    if not reasons:
        reasons.append("the detected outfit profile is closest to this direction prototype")

    explanation = (
        f"Style-based estimate for {predicted_direction}: "
        + "; ".join(reasons[:3])
        + "."
    )

    if uncertain:
        explanation += " Confidence is reduced because visible clothing evidence is limited or ambiguous."

    if area["coverage"] >= 0.7 and "coverage" not in explanation.lower():
        explanation += " Coverage appears relatively high."

    if color["upper_lower_contrast"] >= 0.55 and "contrast" not in explanation.lower():
        explanation += " Upper-lower color contrast is noticeable."

    return explanation


def predict_work_direction_from_bytes(image_bytes: bytes) -> dict[str, Any]:
    runtime = _get_runtime()
    model = _get_model()
    min_item_confidence = float(runtime.get("min_item_confidence", 0.30))
    class_name_map = _resolve_class_name_map(runtime, model)
    taxonomy = _infer_taxonomy(runtime, class_name_map)
    class_groups = _resolve_class_groups(runtime, taxonomy)

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    rgb_image = np.array(image)

    results = model.predict(
        source=rgb_image,
        conf=runtime["conf"],
        iou=runtime["iou"],
        imgsz=runtime["imgsz"],
        device=runtime["device"],
        max_det=24,
        verbose=False,
    )

    if not results:
        raise RuntimeError("Model did not return prediction results")

    result = results[0]

    # Second-chance pass for snapshot predictions: if no garments are found,
    # rerun once with a more permissive threshold on the same captured photo.
    if not _result_has_detections(result, min_item_confidence):
        retry_conf = max(0.08, float(runtime["conf"]) * 0.5)
        retry_imgsz = max(int(runtime["imgsz"]), 960)
        retry_results = model.predict(
            source=rgb_image,
            conf=retry_conf,
            iou=runtime["iou"],
            imgsz=retry_imgsz,
            device=runtime["device"],
            max_det=32,
            verbose=False,
        )
        if retry_results:
            result = retry_results[0]

    class_offset = int(runtime["class_id_offset"])

    class_masks: dict[int, np.ndarray] = {}
    class_area: dict[int, int] = {}

    detected_items: list[dict[str, Any]] = []

    if result.masks is not None and result.boxes is not None and result.boxes.cls is not None:
        mask_data = result.masks.data.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        confs = result.boxes.conf.cpu().numpy() if result.boxes.conf is not None else np.ones(len(classes))

        image_h, image_w = rgb_image.shape[:2]

        for i, raw_cls in enumerate(classes):
            if float(confs[i]) < min_item_confidence:
                continue
            class_id = int(raw_cls + class_offset)
            resized_mask = cv2.resize(mask_data[i], (image_w, image_h), interpolation=cv2.INTER_NEAREST) > 0.5

            if class_id in class_masks:
                class_masks[class_id] = np.logical_or(class_masks[class_id], resized_mask)
            else:
                class_masks[class_id] = resized_mask

            class_name = class_name_map.get(class_id, f"class_{class_id}")
            area_px = int(resized_mask.sum())
            detected_items.append(
                {
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": float(confs[i]),
                    "area_pixels": area_px,
                }
            )

    class_area = {class_id: int(mask.sum()) for class_id, mask in class_masks.items()}

    presence, area, color, clothing_area_ratio_image = _extract_features(
        rgb_image,
        class_masks,
        class_area,
        class_groups,
    )
    style_scores = _compute_style_scores(presence, area, color)

    ranked, top_raw, score_gap = _score_directions(style_scores)
    top3 = ranked[:3]
    predicted_direction = str(top3[0]["direction"]) if top3 else "Corporate"

    low_evidence = clothing_area_ratio_image < 0.025 or len(class_masks) <= 1
    ambiguous = score_gap < 0.045
    uncertain = low_evidence or ambiguous

    evidence_factor = _clamp(clothing_area_ratio_image / 0.12)
    ambiguity_factor = _clamp(score_gap / 0.12)
    confidence = _clamp(top_raw * (0.35 + 0.65 * evidence_factor) * (0.45 + 0.55 * ambiguity_factor))

    explanation = _build_explanation(
        predicted_direction,
        style_scores,
        presence,
        area,
        color,
        uncertain,
    )

    image_area = max(1, rgb_image.shape[0] * rgb_image.shape[1])
    for item in detected_items:
        item["area_ratio_image"] = float(item["area_pixels"] / image_area)

    # Keep best confidence per class for summary.
    by_class: dict[int, dict[str, Any]] = {}
    for item in detected_items:
        cid = int(item["class_id"])
        best = by_class.get(cid)
        if best is None or float(item["confidence"]) > float(best["confidence"]):
            by_class[cid] = item
    detected_items_summary = sorted(by_class.values(), key=lambda x: float(x["confidence"]), reverse=True)

    rendered_bgr = result.plot(conf=True, labels=True)
    rendered_rgb = cv2.cvtColor(rendered_bgr, cv2.COLOR_BGR2RGB)
    annotated_image = Image.fromarray(rendered_rgb)

    extracted_features = {
        "garment_presence": presence,
        "area_features": area,
        "color_features": color,
        "style_scores": style_scores,
        "clothing_area_ratio_image": clothing_area_ratio_image,
    }

    return {
        "predicted_direction": predicted_direction,
        "confidence": confidence,
        "ranked_directions": top3,
        "explanation": explanation,
        "uncertain": uncertain,
        "detected_items": detected_items_summary,
        "extracted_features": extracted_features,
        "taxonomy": taxonomy,
        "annotated_image": _image_to_base64(annotated_image),
        "note": "Style-based estimate based on segmented clothing features",
    }
