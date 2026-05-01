from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

from pydantic import BaseModel


class MaskEditMetadata(BaseModel):
    sample_id: str
    mask_path: str
    edited_by: Optional[str] = None
    edited_at: datetime = datetime.utcnow()
    version: int = 1
    is_manual: bool = True


def manual_masks_dir() -> Path:
    """Return project-local directory for manual masks, creating it if needed."""
    project_root = Path(__file__).resolve().parents[2]
    path = project_root / "outputs" / "manual_masks"
    path.mkdir(parents=True, exist_ok=True)
    return path
