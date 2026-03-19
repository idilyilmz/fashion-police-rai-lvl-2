from __future__ import annotations

import re
from pathlib import Path

import pytest

from src.model.utils.file_naming import (
    generate_image_filename,
    generate_mask_filename,
    generate_pair_filenames,
    _is_valid,
    _INVALID_CHARS,
)

# --- Helpers ---

PATTERN_IMAGE = re.compile(r"^img_\d{8}_\d{4}\.png$")
PATTERN_MASK  = re.compile(r"^seg_\d{8}_\d{4}\.png$")

# --- AC 1 - Fixed naming pattern ---

class TestNamingPattern:

    def test_image_filename_matches_pattern(self, tmp_path):
        """Generated image filename must match img_YYYYMMDD_NNNN.png."""
        name = generate_image_filename(tmp_path)
        assert PATTERN_IMAGE.match(name), f"Unexpected filename: {name}"
 
    def test_mask_filename_matches_pattern(self, tmp_path):
        """Generated mask filename must match seg_YYYYMMDD_NNNN.png."""
        name = generate_mask_filename(tmp_path)
        assert PATTERN_MASK.match(name), f"Unexpected filename: {name}"
 
    def test_pair_filenames_both_match_pattern(self, tmp_path):
        """generate_pair_filenames returns one image and one mask, both matching."""
        img_dir  = tmp_path / "images"
        mask_dir = tmp_path / "masks"
        img_dir.mkdir()
        mask_dir.mkdir()
 
        img_name, mask_name = generate_pair_filenames(img_dir, mask_dir)
 
        assert PATTERN_IMAGE.match(img_name),  f"Image filename invalid: {img_name}"
        assert PATTERN_MASK.match(mask_name),  f"Mask filename invalid: {mask_name}"

# --- AC 2 - No invalid characters ---

class TestFilenameCharacters:
    
    def test_image_filename_has_no_invalid_chars(self, tmp_path):
        name = generate_image_filename(tmp_path)
        assert _is_valid(name), f"Invalid characters in: {name}"
 
    def test_mask_filename_has_no_invalid_chars(self, tmp_path):
        name = generate_mask_filename(tmp_path)
        assert _is_valid(name), f"Invalid characters in: {name}"
 
    def test_pair_filenames_have_no_invalid_chars(self, tmp_path):
        img_dir  = tmp_path / "images"
        mask_dir = tmp_path / "masks"
        img_dir.mkdir()
        mask_dir.mkdir()
 
        img_name, mask_name = generate_pair_filenames(img_dir, mask_dir)
 
        assert _is_valid(img_name),  f"Invalid characters in: {img_name}"
        assert _is_valid(mask_name), f"Invalid characters in: {mask_name}"

# --- AC 3 - Unique filenames ---

class TestUniqueness:
    def test_sequential_image_filenames_are_unique(self, tmp_path):
        """Calling generate_image_filename N times produces N unique names."""
        names = set()
        for _ in range(10):
            name = generate_image_filename(tmp_path)
            assert name not in names, f"Duplicate filename generated: {name}"
            names.add(name)
            # Simulate the file being saved so the next call sees it
            (tmp_path / name).touch()
 
    def test_sequential_mask_filenames_are_unique(self, tmp_path):
        """Calling generate_mask_filename N times produces N unique names."""
        names = set()
        for _ in range(10):
            name = generate_mask_filename(tmp_path)
            assert name not in names, f"Duplicate filename generated: {name}"
            names.add(name)
            (tmp_path / name).touch()
 
    def test_pair_filenames_are_unique_across_calls(self, tmp_path):
        """Paired filenames stay unique even when both dirs already have files."""
        img_dir  = tmp_path / "images"
        mask_dir = tmp_path / "masks"
        img_dir.mkdir()
        mask_dir.mkdir()
 
        seen_images = set()
        seen_masks  = set()
 
        for _ in range(10):
            img_name, mask_name = generate_pair_filenames(img_dir, mask_dir)
 
            assert img_name  not in seen_images, f"Duplicate image name: {img_name}"
            assert mask_name not in seen_masks,  f"Duplicate mask name: {mask_name}"
 
            seen_images.add(img_name)
            seen_masks.add(mask_name)
 
            # Simulate saving both files
            (img_dir  / img_name).touch()
            (mask_dir / mask_name).touch()
 
    def test_existing_files_are_not_overwritten(self, tmp_path):
        """If a file already exists, the next call must return a different name."""
        first = generate_image_filename(tmp_path)
        (tmp_path / first).touch()          # "save" the first file
 
        second = generate_image_filename(tmp_path)
        assert first != second, "Second call returned the same filename as the first."

# --- Edge cases ---

class TestEdgeCases:
    def test_raises_when_directory_does_not_exist(self):
        with pytest.raises(FileNotFoundError):
            generate_image_filename("/nonexistent/path/xyz")
 
    def test_raises_when_mask_directory_does_not_exist(self):
        with pytest.raises(FileNotFoundError):
            generate_mask_filename("/nonexistent/path/xyz")
 
    def test_pair_raises_when_image_dir_missing(self, tmp_path):
        mask_dir = tmp_path / "masks"
        mask_dir.mkdir()
        with pytest.raises(FileNotFoundError):
            generate_pair_filenames("/nonexistent/images", mask_dir)
 
    def test_pair_raises_when_mask_dir_missing(self, tmp_path):
        img_dir = tmp_path / "images"
        img_dir.mkdir()
        with pytest.raises(FileNotFoundError):
            generate_pair_filenames(img_dir, "/nonexistent/masks")
 
    def test_index_increments_past_large_gaps(self, tmp_path):
        """Works correctly when many files already exist."""
        date_str = __import__("datetime").date.today().strftime("%Y%m%d")
        for i in range(1, 50):
            (tmp_path / f"img_{date_str}_{i:04d}.png").touch()
 
        name = generate_image_filename(tmp_path)
        assert name == f"img_{date_str}_0050.png"