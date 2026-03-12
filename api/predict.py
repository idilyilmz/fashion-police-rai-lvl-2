import io
import base64
import yaml

from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image

from src.segmentation.predictor import pre_process, load_model, predict
from src.segmentation.visualizer import mask_to_image, overlay_mask

router = APIRouter()

ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}

def load_config():
    with open("src/segmentation/inference_config.yaml") as f:
        return yaml.safe_load(f)

def image_to_base64(pil_image: Image.Image) -> str:
    """Converts a PIL image to a base64 encoded PNG string.""" 
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")
    
@router.post("/predict")
async def predict_mask(file: UploadFile = File(...)):
    # validate the file type
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400, 
            detail="Unsupported file type. Please upload a JPEG, PNG, WEBP, or BMP image."
        )
    
    # read image bytes
    image_bytes = await file.read()

    # load config
    config = load_config()

    # preprocess + predict
    tensor, original_image = pre_process(image_bytes, config)
    load_model(config)
    mask_array = predict(tensor)

    # visualize
    mask_image = mask_to_image(mask_array)
    overlay_image = overlay_mask(original_image, mask_image)

    # return both as base64
    return JSONResponse({
        "mask": image_to_base64(mask_image),
        "overlay": image_to_base64(overlay_image)
    })