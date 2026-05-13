import io
import base64
import yaml

from typing import Optional

from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse
from PIL import Image

from src.model.segmentation.predictor import pre_process, predict
from src.model.segmentation.visualizer import mask_to_image, overlay_mask
from src.model.mask_edit import manual_mask_image_path, normalize_sample_id

router = APIRouter()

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
async def predict_mask(file: UploadFile = File(...), sample_id: Optional[str] = Query(None)):
    # validate file type
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Please upload a JPEG, PNG, WEBP, or BMP image."
        )

    # read and validate file size
    image_bytes = await file.read()
    if len(image_bytes) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File too large. Maximum size is 10 MB."
        )

    try:
        # preprocess + predict (model already loaded at startup)
        tensor, original_image = pre_process(image_bytes, _config)
        mask_array = predict(tensor)

        # visualize
        mask_image = mask_to_image(mask_array)
        overlay_image = overlay_mask(original_image, mask_image)

        return JSONResponse({
            "mask": image_to_base64(mask_image),
            "overlay": image_to_base64(overlay_image)
        })
    except Image.UnidentifiedImageError as e:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file. The uploaded file is not a valid image or is corrupted."
        )
    except RuntimeError as e:
        raise HTTPException(
            status_code=503,
            detail=f"Model processing failed: {str(e)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Segmentation processing error: {str(e)}"
        )
