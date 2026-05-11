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

    # If a sample_id is provided and a manual mask exists, use it instead of running the model.
    if sample_id:
        try:
            norm = normalize_sample_id(sample_id)
        except ValueError:
            norm = sample_id

        manual_path = manual_mask_image_path(norm)
        if manual_path.exists():
            mask_image = Image.open(manual_path).convert("RGB")
            overlay_image = overlay_mask(Image.open(io.BytesIO(image_bytes)).convert("RGB"), mask_image)
            return JSONResponse({
                "mask": image_to_base64(mask_image),
                "overlay": image_to_base64(overlay_image),
                "used_manual": True,
            })

    # preprocess + predict (model already loaded at startup)
    tensor, original_image = pre_process(image_bytes, _config)
    mask_array, annotated_image = predict(tensor)

    # visualize
    if annotated_image is not None:
        overlay_image = Image.fromarray(annotated_image)
        mask_image = mask_to_image(mask_array)
    else:
        mask_image = mask_to_image(mask_array)
        overlay_image = overlay_mask(original_image, mask_image)

    return JSONResponse({
        "mask": image_to_base64(mask_image),
        "overlay": image_to_base64(overlay_image),
        "used_manual": False,
    })