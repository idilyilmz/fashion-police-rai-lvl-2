"""Tests for duplicate detection module."""

import json
from pathlib import Path

import pytest
from PIL import Image

from src.model.utils.duplicate_detector import (
    compute_md5,
    compute_phash,
    find_duplicates,
    load_hash_index,
    log_summary,
    save_hash_index,
)

# --- Helper functions for tests ---

def _create_image(path: Path, color: tuple = (255, 0, 0), size: tuple = (100, 100)):
    """Helper: create a simple solid-color image."""
    img = Image.new("RGB", size, color)
    img.save(path)
    return path

def _create_pattern_image(path: Path, seed: int, size: tuple = (100, 100)):
    """Helper: create an image with a unique pixel pattern."""
    import random
    random.seed(seed)
    img = Image.new("RGB", size)
    pixels = img.load()
    for x in range(size[0]):
        for y in range(size[1]):
            pixels[x, y] = (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
    img.save(path)
    return path

# --- Tests for duplicate_detector.py ---

class TestComputeMd5:
    def test_same_file_gives_same_hash(self, tmp_path):
        img = _create_image(tmp_path / "a.png")
        assert compute_md5(img) == compute_md5(img)

    def test_identical_copies_give_same_hash(self, tmp_path):
        a = _create_image(tmp_path / "a.png", color=(0, 0, 255))
        b = tmp_path / "b.png"
        b.write_bytes(a.read_bytes())
        assert compute_md5(a) == compute_md5(b)

    def test_different_images_give_different_hash(self, tmp_path):
        a = _create_image(tmp_path / "a.png", color=(255, 0, 0))
        b = _create_image(tmp_path / "b.png", color=(0, 0, 255))
        assert compute_md5(a) != compute_md5(b)


# --- Tests for compute_phash, load/save_hash_index, find_duplicates, log_summary ---

class TestComputePhash:
    def test_identical_images_give_same_phash(self, tmp_path):
        a = _create_image(tmp_path / "a.png", color=(100, 100, 100))
        b = tmp_path / "b.png"
        b.write_bytes(a.read_bytes())
        assert compute_phash(a) == compute_phash(b)

    def test_very_different_images_give_different_phash(self, tmp_path):
        a = _create_image(tmp_path / "a.png", color=(0, 0, 0))
        b = _create_image(tmp_path / "b.png", color=(255, 255, 255), size=(200, 200))
        assert compute_phash(a) != compute_phash(b)


# --- Tests for load_hash_index, save_hash_index, find_duplicates, log_summary ---

class TestHashIndex:
    def test_load_nonexistent_returns_empty(self, tmp_path):
        index = load_hash_index(tmp_path / "nope.json")
        assert index == {"md5": {}, "phash": {}}

    def test_save_and_load_roundtrip(self, tmp_path):
        index_path = tmp_path / "index.json"
        index = {"md5": {"abc123": "img_0001.png"}, "phash": {"fe12": "img_0001.png"}}
        save_hash_index(index, index_path)
        loaded = load_hash_index(index_path)
        assert loaded == index

    def test_save_creates_parent_dirs(self, tmp_path):
        index_path = tmp_path / "sub" / "dir" / "index.json"
        save_hash_index({"md5": {}, "phash": {}}, index_path)
        assert index_path.exists()


# --- Tests for find_duplicates and log_summary ---

class TestFindDuplicates:
    def test_no_duplicates_all_unique(self, tmp_path):
        a = _create_pattern_image(tmp_path / "a.png", seed=1)
        b = _create_pattern_image(tmp_path / "b.png", seed=2)
        index = {"md5": {}, "phash": {}}

        unique, duplicates = find_duplicates([a, b], index)
        assert len(unique) == 2
        assert len(duplicates) == 0

    def test_exact_duplicate_detected(self, tmp_path):
        a = _create_image(tmp_path / "a.png", color=(255, 0, 0))
        b = tmp_path / "b.png"
        b.write_bytes(a.read_bytes())  # exact copy
        index = {"md5": {}, "phash": {}}

        # First pass: a gets added
        unique, duplicates = find_duplicates([a], index)
        assert len(unique) == 1

        # Second pass: b is a duplicate of a
        unique, duplicates = find_duplicates([b], index)
        assert len(unique) == 0
        assert len(duplicates) == 1
        assert duplicates[0]["reason"] == "exact_md5"

    def test_perceptual_duplicate_detected(self, tmp_path):
        # Nearly identical images: tiny color difference
        a = _create_image(tmp_path / "a.png", color=(100, 100, 100))
        b = _create_image(tmp_path / "b.png", color=(101, 100, 100))
        index = {"md5": {}, "phash": {}}

        find_duplicates([a], index)
        unique, duplicates = find_duplicates([b], index)
        assert len(duplicates) == 1
        assert "perceptual_phash" in duplicates[0]["reason"]

    def test_index_grows_after_unique_files(self, tmp_path):
        a = _create_pattern_image(tmp_path / "a.png", seed=1)
        b = _create_pattern_image(tmp_path / "b.png", seed=2)
        index = {"md5": {}, "phash": {}}

        find_duplicates([a, b], index)
        assert len(index["md5"]) == 2
        assert len(index["phash"]) == 2

    def test_duplicate_log_contains_filename_and_reason(self, tmp_path):
        a = _create_image(tmp_path / "a.png", color=(50, 50, 50))
        b = tmp_path / "b.png"
        b.write_bytes(a.read_bytes())
        index = {"md5": {}, "phash": {}}

        find_duplicates([a], index)
        _, duplicates = find_duplicates([b], index)

        assert "file" in duplicates[0]
        assert "reason" in duplicates[0]
        assert "matched_with" in duplicates[0]


# --- Tests for log_summary ---

class TestLogSummary:
    def test_log_summary_runs_without_error(self, tmp_path):
        a = _create_image(tmp_path / "a.png")
        unique = [a]
        duplicates = [{"file": "b.png", "reason": "exact_md5", "matched_with": "a.png"}]
        # Should not raise
        log_summary(unique, duplicates)