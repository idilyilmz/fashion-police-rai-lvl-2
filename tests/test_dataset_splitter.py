import pytest
from pathlib import Path

from dataset_splitter import (
    find_png_dirs,
    generate_split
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

# --- generate_split tests ---

class TestGenerateSplit:
    def test_ratios_must_sum_to_one(self):
        files = make_image_paths([f"img_{i:04d}.png" for i in range(10)])
        with pytest.raises(ValueError, match="Ratios must sum to 1.0"):
            generate_split(files, seed=42, train_ratio=0.8, val_ratio=0.15, test_ratio=0.15)
 
    def test_empty_file_list_raises(self):
        with pytest.raises(RuntimeError, match="No image files provided"):
            generate_split([], seed=42, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
 
    def test_all_items_are_assigned(self):
        n = 100
        files = make_image_paths([f"img_{i:04d}.png" for i in range(n)])
        train, val, test = generate_split(files, seed=42, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
        assert len(train) + len(val) + len(test) == n
 
    def test_no_overlap_between_splits(self):
        files = make_image_paths([f"img_{i:04d}.png" for i in range(200)])
        train, val, test = generate_split(files, seed=42, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
        all_files = train + val + test
        assert len(all_files) == len(set(all_files)), "Duplicate items found across splits!"
 
    def test_approximate_ratio(self):
        """With 1000 items, split sizes should be within 2 of the expected count."""
        n = 1000
        files = make_image_paths([f"img_{i:04d}.png" for i in range(n)])
        train, val, test = generate_split(files, seed=42, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
        assert abs(len(train) - 700) <= 2
        assert abs(len(val) - 150) <= 2
 
    def test_returns_filenames_not_paths(self):
        """Output should be plain strings (filenames), not Path objects."""
        files = make_image_paths([f"img_{i:04d}.png" for i in range(10)])
        train, val, test = generate_split(files, seed=42, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
        for item in train + val + test:
            assert isinstance(item, str)