from pathlib import Path

# --- Helpers ---

def make_image_paths(names: list[str]) -> list[Path]:
    """Create fake Path objects for a list of filenames."""
    return [Path(f"dataset/segmentation/png_images/IMAGES/{n}") for n in names]