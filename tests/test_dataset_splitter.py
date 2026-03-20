import pytest
from pathlib import Path

from dataset_splitter import (
    find_png_dirs,
)

# --- Helpers ---

def make_image_paths(names: list[str]) -> list[Path]:
    """Create fake Path objects for a list of filenames."""
    return [Path(f"dataset/segmentation/png_images/IMAGES/{n}") for n in names]

# --- find_png_dirs tests ---

class TestFindPngDirs:
    
    def test_raises_if_images_dir_missing(self, tmp_path):
        (tmp_path / "png_masks" / "MASKS").mkdir(parents=True)
        with pytest.raises(FileNotFoundError, match="Images dir not found"):
            find_png_dirs(tmp_path)

    def test_raises_if_masks_dir_missing(self, tmp_path):
        (tmp_path / "png_images" / "IMAGES").mkdir(parents=True)
        with pytest.raises(FileNotFoundError, match="Masks dir not found"):
            find_png_dirs(tmp_path)
 
    def test_finds_nested_layout(self, tmp_path):
        images = tmp_path / "png_images" / "IMAGES"
        masks = tmp_path / "png_masks" / "MASKS"
        images.mkdir(parents=True)
        masks.mkdir(parents=True)
        found_images, found_masks = find_png_dirs(tmp_path)
        assert found_images == images
        assert found_masks == masks
 
    def test_finds_flat_layout(self, tmp_path):
        images = tmp_path / "png_images"
        masks = tmp_path / "png_masks"
        images.mkdir(parents=True)
        masks.mkdir(parents=True)
        found_images, found_masks = find_png_dirs(tmp_path)
        assert found_images == images
        assert found_masks == masks