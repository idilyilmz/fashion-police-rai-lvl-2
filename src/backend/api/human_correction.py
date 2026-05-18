import io
import time
from datetime import date
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import PlainTextResponse
from PIL import Image, ImageFilter

router = APIRouter()

ROOT = Path(".").resolve()
HUMAN_DIR = ROOT / "human_corrections"

STUDY_MAP = {
    "1": "Aviation",
    "2": "Toegepaste Psychologie",
    "3": "Social Work",
    "4": "HBO-ICT",
}

def ensure_directories():
    HUMAN_DIR.mkdir(exist_ok=True)
    for v in STUDY_MAP.values():
        (HUMAN_DIR / v).mkdir(exist_ok=True)

def image_is_blurred(pil_img: Image.Image) -> bool:
    # crude blur detection: compute variance of edge map; low variance -> blurred
    gray = pil_img.convert("L")
    edges = gray.filter(ImageFilter.FIND_EDGES)
    stat = edges.getdata()
    # compute variance
    vals = list(stat)
    if not vals:
        return True
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / len(vals)
    # threshold tuned roughly; if variance < 1000 consider blurred
    return var < 1000


@router.post("/human_correction", response_class=PlainTextResponse)
async def human_correction(file: UploadFile = File(...), study: str = Form(...)):
    if study not in STUDY_MAP:
        raise HTTPException(status_code=400, detail="Invalid study selection")

    ensure_directories()

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")

    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file")

    # If the image does not appear blurred, apply a safety blur to whole image
    if not image_is_blurred(img):
        img = img.filter(ImageFilter.GaussianBlur(radius=15))

    # Match dataset creation timestamp style: YYYY-MM-DD - HH-MM-SS
    timestamp = f"{format(date.today())} - {time.strftime('%H-%M-%S')}"
    fname = f"correction_{timestamp}.jpg"
    out_path = HUMAN_DIR / STUDY_MAP[study] / fname

    # Avoid overwriting if two corrections happen in the same second.
    if out_path.exists():
        fname = f"correction_{timestamp}_{int(time.time() * 1000) % 1000:03d}.jpg"
        out_path = HUMAN_DIR / STUDY_MAP[study] / fname
    img.save(out_path, format="JPEG", quality=90)

    return PlainTextResponse("OK")
