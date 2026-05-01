from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field


_SAFE_SAMPLE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_MANUAL_MASK_DIR_NAME = "manual_masks"
_REVIEW_STATUS_APPROVED = "approved"
_REVIEW_STATUS_REJECTED = "rejected"
_REVIEW_STATUS_PENDING = "pending"


class MaskEditMetadata(BaseModel):
    sample_id: str
    mask_path: str
    edited_by: Optional[str] = None
    edited_at: datetime = Field(default_factory=datetime.utcnow)
    version: int = 1
    is_manual: bool = True
    review_status: str = _REVIEW_STATUS_PENDING
    reviewed_by: Optional[str] = None
    reviewed_at: Optional[datetime] = None


def normalize_sample_id(sample_id: str) -> str:
    value = sample_id.strip()
    if not value:
        raise ValueError("sample_id is required")
    if not _SAFE_SAMPLE_ID.match(value):
        raise ValueError("sample_id may only contain letters, numbers, dots, dashes, and underscores")
    return value


def manual_masks_dir() -> Path:
    """Return project-local directory for manual masks, creating it if needed."""
    project_root = Path(__file__).resolve().parents[2]
    path = project_root / "outputs" / _MANUAL_MASK_DIR_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def manual_mask_image_path(sample_id: str) -> Path:
    normalized = normalize_sample_id(sample_id)
    return manual_masks_dir() / f"{normalized}.png"


def manual_mask_metadata_path(sample_id: str) -> Path:
    normalized = normalize_sample_id(sample_id)
    return manual_masks_dir() / f"{normalized}.json"


def load_manual_mask_metadata(sample_id: str) -> MaskEditMetadata | None:
    metadata_path = manual_mask_metadata_path(sample_id)
    if not metadata_path.exists():
        return None

    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    return MaskEditMetadata.model_validate(payload)


def save_manual_mask(sample_id: str, content: bytes, edited_by: Optional[str] = None) -> MaskEditMetadata:
    normalized = normalize_sample_id(sample_id)
    image_path = manual_mask_image_path(normalized)
    metadata_path = manual_mask_metadata_path(normalized)

    previous = load_manual_mask_metadata(normalized)
    version = 1 if previous is None else previous.version + 1

    image_path.write_bytes(content)
    metadata = MaskEditMetadata(
        sample_id=normalized,
        mask_path=str(image_path),
        edited_by=edited_by,
        version=version,
    )
    metadata_path.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
    return metadata


def review_manual_mask(sample_id: str, approved: bool, reviewed_by: Optional[str] = None) -> MaskEditMetadata:
    """Update review status (approved/rejected) for a manual mask."""
    normalized = normalize_sample_id(sample_id)
    metadata = load_manual_mask_metadata(normalized)
    if metadata is None:
        raise ValueError(f"No manual mask found for {normalized}")

    metadata.review_status = _REVIEW_STATUS_APPROVED if approved else _REVIEW_STATUS_REJECTED
    metadata.reviewed_by = reviewed_by
    metadata.reviewed_at = datetime.utcnow()

    metadata_path = manual_mask_metadata_path(normalized)
    metadata_path.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
    return metadata

