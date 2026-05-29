from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from datetime import datetime, UTC
from pathlib import Path
import asyncio
import base64
import io
import json
import cv2
from PIL import Image

from src.backend.api import camera_stream
from src.model.work_direction.predictor import check_surrender_pose_from_bytes, predict_work_direction_from_bytes

router = APIRouter(prefix="/work-direction", tags=["work-direction"])

ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
VALID_DIRECTIONS = {"Finance", "Corporate", "Research", "Startup", "Creative"}


class WorkDirectionFeedback(BaseModel):
    predicted_direction: str
    selected_direction: str
    ai_correct: bool


@router.post("/predict")
async def predict_work_direction(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Please upload a JPEG, PNG, WEBP, or BMP image.",
        )

    image_bytes = await file.read()
    if len(image_bytes) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File too large. Maximum size is 10 MB.")

    try:
        payload = predict_work_direction_from_bytes(image_bytes)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    return JSONResponse(payload)


@router.post("/predict-camera")
async def predict_work_direction_from_camera(require_surrender_pose: bool = True):
    stream = camera_stream.webcam_stream
    if stream is None or stream.stop_requested or stream.latest_frame is None:
        return JSONResponse(
            status_code=503,
            content={
                "type": "camera_unavailable",
                "status": 503,
                "detail": "No live camera frame available.",
                "user_message": "Camera niet beschikbaar. Controleer de aansluiting.",
            },
        )

    frame = stream.latest_frame.copy()

    ret, buffer = await asyncio.to_thread(
        cv2.imencode,
        ".jpg",
        frame,
        [int(cv2.IMWRITE_JPEG_QUALITY), 92],
    )
    if not ret:
        raise HTTPException(status_code=500, detail="Failed to encode camera frame.")

    image_bytes = buffer.tobytes()

    try:
        pose_check = check_surrender_pose_from_bytes(image_bytes)
        has_capture_pose = bool(
            pose_check.get("capture_pose_detected")
            or pose_check.get("has_surrender_pose")
        )
        if require_surrender_pose and not has_capture_pose:
            return JSONResponse(
                {
                    "status": "waiting_for_pose",
                    "waiting_for_pose": True,
                    "detail": "Capture pose not detected. Use surrender pose (hands up) or photo pose (standing straight with hands down).",
                    "pose_check": pose_check,
                }
            )

        payload = predict_work_direction_from_bytes(image_bytes)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    original_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    original_png = Image.fromarray(original_rgb)
    encoded_original = base64.b64encode(_to_png_bytes(original_png)).decode("utf-8")

    payload["captured_image"] = encoded_original
    payload["pose_check"] = pose_check
    return JSONResponse(payload)


@router.get("/pose-status")
async def work_direction_pose_status():
    stream = camera_stream.webcam_stream
    if stream is None or stream.stop_requested or stream.latest_frame is None:
        raise HTTPException(status_code=400, detail="No live camera frame available. Start the camera stream first.")

    frame = stream.latest_frame.copy()
    ret, buffer = await asyncio.to_thread(
        cv2.imencode,
        ".jpg",
        frame,
        [int(cv2.IMWRITE_JPEG_QUALITY), 90],
    )
    if not ret:
        raise HTTPException(status_code=500, detail="Failed to encode camera frame.")

    pose_check = check_surrender_pose_from_bytes(buffer.tobytes())
    has_surrender_pose = bool(pose_check.get("has_surrender_pose"))
    has_capture_pose = bool(
        pose_check.get("capture_pose_detected")
        or has_surrender_pose
    )

    return {
        "waiting_for_pose": not has_capture_pose,
        "has_capture_pose": has_capture_pose,
        "has_surrender_pose": has_surrender_pose,
        "pose_check": pose_check,
    }


def _to_png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@router.post("/feedback")
async def submit_work_direction_feedback(payload: WorkDirectionFeedback):
    predicted = payload.predicted_direction.strip()
    selected = payload.selected_direction.strip()

    if predicted not in VALID_DIRECTIONS or selected not in VALID_DIRECTIONS:
        raise HTTPException(status_code=400, detail="Invalid direction label in feedback payload.")

    feedback_dir = Path("reports")
    feedback_dir.mkdir(parents=True, exist_ok=True)
    feedback_path = feedback_dir / "work_direction_feedback.jsonl"

    record = {
        "timestamp": datetime.now(UTC).isoformat(),
        "predicted_direction": predicted,
        "selected_direction": selected,
        "ai_correct": bool(payload.ai_correct),
    }

    with feedback_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {"status": "ok", "saved_to": str(feedback_path)}
