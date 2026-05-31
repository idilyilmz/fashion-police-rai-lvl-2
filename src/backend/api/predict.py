import io
import base64
import logging
import yaml

from fastapi import APIRouter, UploadFile, File
from fastapi.responses import JSONResponse
from PIL import Image

from src.model.segmentation.predictor import pre_process, predict
from src.model.segmentation.visualizer import mask_to_image, overlay_mask

router = APIRouter()
logger = logging.getLogger(__name__)

ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

def load_config():
    with open("src/model/segmentation/inference_config.yaml") as f:
        return yaml.safe_load(f)

# load config once at module import, not per request
_config = load_config()

def image_to_base64(pil_image: Image.Image) -> str:
    """Converts a PIL image to a base64 encoded PNG string."""
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")

@router.post("/predict")
async def predict_mask(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_TYPES:
        logger.warning("invalid_image: content_type=%s filename=%s", file.content_type, file.filename)
        return JSONResponse(
            status_code=400,
            content={
                "type": "invalid_image",
                "status": 400,
                "detail": f"Unsupported content type: {file.content_type}",
                "user_message": "De afbeelding kon niet worden verwerkt.",
            },
        )

    image_bytes = await file.read()
    if len(image_bytes) > MAX_FILE_SIZE:
        logger.warning("file_too_large: size=%d filename=%s", len(image_bytes), file.filename)
        return JSONResponse(
            status_code=413,
            content={
                "type": "file_too_large",
                "status": 413,
                "detail": f"File size {len(image_bytes)} exceeds {MAX_FILE_SIZE} bytes",
                "user_message": "Het bestand is te groot. Upload een afbeelding kleiner dan 10 MB.",
            },
        )

    try:
        tensor, original_image = pre_process(image_bytes, _config)
    except Exception as exc:
        logger.warning("image_processing_error: %s", exc)
        return JSONResponse(
            status_code=422,
            content={
                "type": "image_processing_error",
                "status": 422,
                "detail": str(exc),
                "user_message": "De afbeelding kon niet worden gelezen. Probeer een andere afbeelding.",
            },
        )

    try:
        mask_array = predict(tensor)
    except RuntimeError as exc:
        logger.error("model_not_loaded: %s", exc)
        return JSONResponse(
            status_code=503,
            content={
                "type": "model_not_loaded",
                "status": 503,
                "detail": str(exc),
                "user_message": "Het model is niet beschikbaar. Herstart de server.",
            },
        )

    # visualize
    mask_image = mask_to_image(mask_array)
    overlay_image = overlay_mask(original_image, mask_image)

    return JSONResponse({
        "mask": image_to_base64(mask_image),
        "overlay": image_to_base64(overlay_image)
    })