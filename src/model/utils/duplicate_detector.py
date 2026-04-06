"""Duplicate detection for dataset images using MD5 and perceptual hashing."""

import hashlib
import json
import logging
from pathlib import Path

import imagehash
from PIL import Image

logger = logging.getLogger(__name__)

PHASH_THRESHOLD = 5  # Hamming distance: 0 = identical, lower = stricter


def compute_md5(image_path: Path) -> str:
    """Compute MD5 hash of the raw file bytes."""
    hasher = hashlib.md5()
    with open(image_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_phash(image_path: Path) -> str:
    """Compute perceptual hash of the image content."""
    img = Image.open(image_path)
    return str(imagehash.phash(img))


def load_hash_index(index_path: Path) -> dict:
    """Load existing hash index from JSON file.

    Returns dict with structure:
        {"md5": {"<hash>": "<filename>", ...},
         "phash": {"<hash>": "<filename>", ...}}
    """
    if index_path.exists():
        with open(index_path) as f:
            return json.load(f)
    return {"md5": {}, "phash": {}}


def save_hash_index(index: dict, index_path: Path) -> None:
    """Save hash index to JSON file."""
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with open(index_path, "w") as f:
        json.dump(index, f, indent=2)


def log_summary(unique: list[Path], duplicates: list[dict]) -> None:
    """Log a summary of the integration results."""
    logger.info(
        "Integration complete: %d new, %d duplicates skipped",
        len(unique), len(duplicates),
    )
    for dup in duplicates:
        logger.info("  Skipped: %s (%s)", dup["file"], dup["reason"])


def find_duplicates(
    new_files: list[Path],
    index: dict,
    phash_threshold: int = PHASH_THRESHOLD,
) -> tuple[list[Path], list[dict]]:
    """Check new files against the hash index for duplicates.

    Returns:
        unique: list of file paths that are NOT duplicates.
        duplicates: list of dicts with keys 'file', 'reason', 'matched_with'.
    """
    unique = []
    duplicates = []

    for filepath in new_files:
        md5 = compute_md5(filepath)

        # Exact duplicate check
        if md5 in index["md5"]:
            duplicates.append({
                "file": str(filepath),
                "reason": "exact_md5",
                "matched_with": index["md5"][md5],
            })
            logger.info("Exact duplicate: %s matches %s", filepath.name, index["md5"][md5])
            continue

        # Perceptual duplicate check
        phash = compute_phash(filepath)
        is_perceptual_dup = False

        for existing_hash, existing_file in index["phash"].items():
            distance = imagehash.hex_to_hash(phash) - imagehash.hex_to_hash(existing_hash)
            if distance <= phash_threshold:
                duplicates.append({
                    "file": str(filepath),
                    "reason": f"perceptual_phash (distance={distance})",
                    "matched_with": existing_file,
                })
                logger.info(
                    "Perceptual duplicate: %s matches %s (distance=%d)",
                    filepath.name, existing_file, distance,
                )
                is_perceptual_dup = True
                break

        if not is_perceptual_dup:
            unique.append(filepath)
            index["md5"][md5] = str(filepath.name)
            index["phash"][phash] = str(filepath.name)

    return unique, duplicates