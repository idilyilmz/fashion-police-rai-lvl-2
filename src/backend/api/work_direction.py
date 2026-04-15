from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from datetime import datetime, UTC
from pathlib import Path
import json

from src.model.work_direction.predictor import predict_work_direction_from_bytes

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
