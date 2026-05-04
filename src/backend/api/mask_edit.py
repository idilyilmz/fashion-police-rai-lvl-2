from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile, Query

from src.model.mask_edit import (
    MaskEditMetadata,
    load_manual_mask_metadata,
    manual_mask_image_path,
    normalize_sample_id,
    review_manual_mask,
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


@router.get("/{sample_id}/manual", response_model=MaskEditMetadata)
async def get_manual_mask(sample_id: str):
    """Retrieve metadata for a manual mask (does not return the image itself)."""
    try:
        normalized = normalize_sample_id(sample_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    metadata = load_manual_mask_metadata(normalized)
    if metadata is None:
        raise HTTPException(status_code=404, detail=f"No manual mask found for {normalized}")

    return metadata


@router.post("/{sample_id}/review")
async def review_mask(sample_id: str, approved: bool = Query(True)):
    """Mark a manual mask as approved or rejected after human review."""
    try:
        metadata = review_manual_mask(sample_id, approved=approved)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return {"review_status": metadata.review_status, "reviewed_at": metadata.reviewed_at}
