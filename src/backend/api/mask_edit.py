from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile

from src.model.mask_edit import (
    MaskEditMetadata,
    load_manual_mask_metadata,
    manual_mask_image_path,
    normalize_sample_id,
    save_manual_mask,
)

router = APIRouter(prefix="/masks", tags=["masks"])


@router.get("/{sample_id}/status", response_model=MaskEditMetadata | dict[str, str | bool])
async def mask_status(sample_id: str):
    """Return whether a manual mask exists for the given sample_id."""
    try:
        normalized = normalize_sample_id(sample_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    metadata = load_manual_mask_metadata(normalized)
    if metadata is not None:
        return metadata

    target = manual_mask_image_path(normalized)
    return {"sample_id": normalized, "is_manual": target.exists(), "mask_path": str(target)}


@router.post("/{sample_id}/edit", response_model=MaskEditMetadata)
async def save_mask(sample_id: str, file: UploadFile = File(...)):
    """Save an uploaded manual mask for a sample.
    """
    if file.content_type not in {"image/png", "image/jpeg", "image/bmp", "image/webp"}:
        raise HTTPException(status_code=400, detail="Unsupported file type for mask. Use PNG/JPEG/BMP/WEBP.")

    content = await file.read()
    try:
        metadata = save_manual_mask(sample_id, content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return metadata
