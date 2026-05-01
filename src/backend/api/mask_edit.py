from __future__ import annotations

from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from pathlib import Path
from typing import Optional

from src.model.mask_edit import MaskEditMetadata, manual_masks_dir

router = APIRouter()


@router.get("/masks/{sample_id}/status")
async def mask_status(sample_id: str):
    """Return whether a manual mask exists for the given sample_id."""
    target = manual_masks_dir() / f"{sample_id}.png"
    is_manual = target.exists()
    metadata = {"sample_id": sample_id, "is_manual": is_manual}
    if is_manual:
        metadata["mask_path"] = str(target)
    return metadata


@router.post("/masks/{sample_id}/edit")
async def save_mask(sample_id: str, file: UploadFile = File(...), edited_by: Optional[str] = Query(None)):
    """Save an uploaded manual mask for a sample.

    This is a minimal, safe stub: it saves the uploaded file under `outputs/manual_masks/{sample_id}.png`
    and returns a small metadata object. Integration with DB/versioning is left for next commits.
    """
    if file.content_type not in {"image/png", "image/jpeg", "image/bmp", "image/webp"}:
        raise HTTPException(status_code=400, detail="Unsupported file type for mask. Use PNG/JPEG/BMP/WEBP.")

    content = await file.read()
    target = manual_masks_dir() / f"{sample_id}.png"
    target.write_bytes(content)

    metadata = MaskEditMetadata(sample_id=sample_id, mask_path=str(target), edited_by=edited_by)
    return {"saved": True, "metadata": metadata.dict()}
