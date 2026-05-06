import pytest
from pathlib import Path

from unittest.mock import patch

from dataset_splitter import (
    calculate_current_split_distribution,
    calculate_split_distribution,
    check_data_leakage,
    check_split_ratio_deviation,
    extract_group_id,
    find_png_dirs,
    generate_split,
    group_samples,
    load_split_entries,
    save_split_files,
    mask_path_from_image,
    compute_pixel_distribution_9_classes,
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
        with pytest.raises(ValueError, match="No image files provided"):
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

class TestReproducibility:
    def test_same_seed_same_result(self):
        files = make_image_paths([f"img_{i:04d}.png" for i in range(100)])
        train_a, val_a, test_a = generate_split(files, seed=42, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
        train_b, val_b, test_b = generate_split(files, seed=42, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
        assert train_a == train_b
        assert val_a == val_b
        assert test_a == test_b
 
    def test_different_seed_different_result(self):
        files = make_image_paths([f"img_{i:04d}.png" for i in range(100)])
        train_a, _, _ = generate_split(files, seed=42, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
        train_b, _, _ = generate_split(files, seed=99, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
        assert train_a != train_b

# --- save_split_files --- 

class TestSaveSplitFiles:
    def test_creates_splits_dir(self, tmp_path):
        save_split_files(tmp_path, ["a.png"], ["b.png"], ["c.png"])
        assert (tmp_path / "splits").is_dir()
 
    def test_creates_all_three_txt_files(self, tmp_path):
        save_split_files(tmp_path, ["a.png"], ["b.png"], ["c.png"])
        assert (tmp_path / "splits" / "train.txt").exists()
        assert (tmp_path / "splits" / "val.txt").exists()
        assert (tmp_path / "splits" / "test.txt").exists()
 
    def test_txt_content_matches_input(self, tmp_path):
        train = ["img_0001.png", "img_0002.png"]
        val = ["img_0003.png"]
        test = ["img_0004.png"]
        save_split_files(tmp_path, train, val, test)
        written = (tmp_path / "splits" / "train.txt").read_text().splitlines()
        assert written == train
 
    def test_txt_files_have_trailing_newline(self, tmp_path):
        save_split_files(tmp_path, ["a.png"], ["b.png"], ["c.png"])
        content = (tmp_path / "splits" / "train.txt").read_text()
        assert content.endswith("\n")
 
    def test_returns_splits_dir_path(self, tmp_path):
        result = save_split_files(tmp_path, ["a.png"], ["b.png"], ["c.png"])
        assert result == tmp_path / "splits"


class TestSplitDistributionHelpers:
    def test_calculate_split_distribution_ratios(self):
        ratios = calculate_split_distribution(
            train_files=["a.png", "b.png", "c.png"],
            val_files=["d.png"],
            test_files=["e.png"],
        )

        assert ratios["train"] == pytest.approx(3 / 5)
        assert ratios["val"] == pytest.approx(1 / 5)
        assert ratios["test"] == pytest.approx(1 / 5)

    def test_calculate_split_distribution_empty_raises(self):
        with pytest.raises(ValueError, match="empty split"):
            calculate_split_distribution([], [], [])

    def test_load_split_entries_reads_non_empty_lines(self, tmp_path):
        save_split_files(tmp_path, ["a.png", "b.png"], ["c.png"], ["d.png"])

        train_entries = load_split_entries(tmp_path, "train")

        assert train_entries == ["a.png", "b.png"]

    def test_calculate_current_split_distribution_from_disk(self, tmp_path):
        save_split_files(
            tmp_path,
            ["a.png", "b.png", "c.png", "d.png"],
            ["e.png"],
            ["f.png"],
        )

        ratios = calculate_current_split_distribution(tmp_path)

        assert ratios["train"] == pytest.approx(4 / 6)
        assert ratios["val"] == pytest.approx(1 / 6)
        assert ratios["test"] == pytest.approx(1 / 6)


class TestSplitRatioDeviation:
    def test_prints_warning_when_deviation_exceeds_threshold(self):
        current = {"train": 0.80, "val": 0.10, "test": 0.10}
        expected = {"train": 0.70, "val": 0.15, "test": 0.15}

        with pytest.warns(UserWarning, match="WAARSCHUWING"):
            check_split_ratio_deviation(current, expected, threshold=0.05)


    def test_does_not_print_warning_within_threshold(self, capsys):
        current = {"train": 0.705, "val": 0.145, "test": 0.15}
        expected = {"train": 0.70, "val": 0.15, "test": 0.15}

        check_split_ratio_deviation(current, expected, threshold=0.05)

        captured = capsys.readouterr()
        assert "WAARSCHUWING" not in captured.out

# --- mask_path_from_image ---

class TestMaskPathFromImage:
    def test_correct_mask_filename(self):
        masks_dir = Path("dataset/segmentation/png_masks/MASKS")
        result = mask_path_from_image(masks_dir, "img_0042.png")
        assert result == masks_dir / "seg_0042.png"
 
    def test_works_with_different_ids(self):
        masks_dir = Path("masks")
        assert mask_path_from_image(masks_dir, "img_0001.png") == masks_dir / "seg_0001.png"
        assert mask_path_from_image(masks_dir, "img_0999.png") == masks_dir / "seg_0999.png"

# --- compute_pixel_distribution_9_classes ---

class TestComputePixelDistribution:
    def test_returns_dict_with_9_classes(self, tmp_path):
        """Should return counts for all 9 class indices even if some are zero."""
        
        import numpy as np
        from PIL import Image
 
        masks_dir = tmp_path / "masks"
        masks_dir.mkdir()
 
        # Create a fake mask with only class 0 pixels (after remap)
        mask_array = np.zeros((10, 10), dtype=np.uint8)
        Image.fromarray(mask_array).save(masks_dir / "seg_0001.png")
 
        with patch("dataset_splitter.remap_mask", side_effect=lambda x: x):
            result = compute_pixel_distribution_9_classes(masks_dir, ["img_0001.png"])
 
        assert set(result.keys()) == set(range(9))
 
    def test_raises_if_mask_missing(self, tmp_path):
        masks_dir = tmp_path / "masks"
        masks_dir.mkdir()
        with pytest.raises(FileNotFoundError, match="Mask not found"):
            compute_pixel_distribution_9_classes(masks_dir, ["img_0001.png"])


# --- extract_group_id tests ---

class TestExtractGroupId:
    def test_default_extracts_base_and_numeric_id(self):
        assert extract_group_id("person_001_shot_1.png") == "person_001"

    def test_default_independent_sample_returns_img_id(self):
        assert extract_group_id("img_0001.png") == "img_0001"

    def test_custom_pattern_extracts_match(self):
        result = extract_group_id("person_042_front.png", group_pattern=r"(person_\d+)")
        assert result == "person_042"

    def test_custom_pattern_no_match_falls_back_to_stem(self):
        result = extract_group_id("img_0001.png", group_pattern=r"(person_\d+)")
        assert result == "img_0001"

    def test_different_person_ids_give_different_group_ids(self):
        assert extract_group_id("person_001_front.png") != extract_group_id("person_002_front.png")

    def test_same_person_different_shots_give_same_group_id(self):
        id_a = extract_group_id("person_001_front.png")
        id_b = extract_group_id("person_001_back.png")
        assert id_a == id_b


# --- group_samples tests ---

class TestGroupSamples:
    def test_groups_related_filenames_with_pattern(self):
        filenames = [
            "person_001_front.png",
            "person_001_back.png",
            "person_002_front.png",
        ]
        groups = group_samples(filenames, group_pattern=r"(person_\d+)")
        assert set(groups["person_001"]) == {"person_001_front.png", "person_001_back.png"}
        assert groups["person_002"] == ["person_002_front.png"]

    def test_independent_samples_each_in_own_group(self):
        filenames = ["img_0001.png", "img_0002.png", "img_0003.png"]
        groups = group_samples(filenames)
        assert len(groups) == 3

    def test_all_filenames_are_included(self):
        filenames = ["person_001_a.png", "person_001_b.png", "person_002_a.png"]
        groups = group_samples(filenames, group_pattern=r"(person_\d+)")
        all_in_groups = [f for members in groups.values() for f in members]
        assert sorted(all_in_groups) == sorted(filenames)


# --- group integrity in generate_split tests ---

class TestGroupBasedSplitting:
    def test_group_members_stay_together(self):
        """All images of the same person must land in the same split."""
        files = []
        for person_id in range(1, 21):
            for shot in range(3):
                files.append(Path(f"dataset/person_{person_id:03d}_shot_{shot}.png"))

        train, val, test = generate_split(
            files,
            seed=42,
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            group_pattern=r"(person_\d+)",
        )

        train_groups = {extract_group_id(f, r"(person_\d+)") for f in train}
        val_groups = {extract_group_id(f, r"(person_\d+)") for f in val}
        test_groups = {extract_group_id(f, r"(person_\d+)") for f in test}

        assert len(train_groups & val_groups) == 0, "Leakage between train and val"
        assert len(train_groups & test_groups) == 0, "Leakage between train and test"
        assert len(val_groups & test_groups) == 0, "Leakage between val and test"

    def test_each_sample_appears_exactly_once(self):
        """No sample is dropped or duplicated when using group-based splitting."""
        files = []
        for person_id in range(1, 11):
            for shot in range(5):
                files.append(Path(f"dataset/person_{person_id:03d}_shot_{shot}.png"))

        train, val, test = generate_split(
            files,
            seed=42,
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15,
            group_pattern=r"(person_\d+)",
        )

        all_assigned = train + val + test
        assert len(all_assigned) == len(files)
        assert len(set(all_assigned)) == len(all_assigned), "Duplicate samples found"


# --- check_data_leakage tests ---

class TestCheckDataLeakage:
    def test_no_leakage_when_groups_are_separate(self):
        train = ["person_001_front.png", "person_001_back.png"]
        val = ["person_002_front.png"]
        test = ["person_003_front.png"]

        report = check_data_leakage(train, val, test, group_pattern=r"(person_\d+)")

        assert not report["has_leakage"]
        assert report["leakage_train_val"] == []
        assert report["leakage_train_test"] == []
        assert report["leakage_val_test"] == []

    def test_detects_train_val_leakage(self):
        train = ["person_001_front.png"]
        val = ["person_001_back.png"]
        test = ["person_002_front.png"]

        report = check_data_leakage(train, val, test, group_pattern=r"(person_\d+)")

        assert report["has_leakage"]
        assert "person_001" in report["leakage_train_val"]

    def test_detects_train_test_leakage(self):
        train = ["person_001_front.png"]
        val = ["person_002_front.png"]
        test = ["person_001_back.png"]

        report = check_data_leakage(train, val, test, group_pattern=r"(person_\d+)")

        assert report["has_leakage"]
        assert "person_001" in report["leakage_train_test"]

    def test_detects_val_test_leakage(self):
        train = ["person_003_front.png"]
        val = ["person_001_front.png"]
        test = ["person_001_back.png"]

        report = check_data_leakage(train, val, test, group_pattern=r"(person_\d+)")

        assert report["has_leakage"]
        assert "person_001" in report["leakage_val_test"]

    def test_report_sample_and_group_counts(self):
        train = ["person_001_front.png", "person_001_back.png"]
        val = ["person_002_front.png"]
        test = ["person_003_front.png"]

        report = check_data_leakage(train, val, test, group_pattern=r"(person_\d+)")

        assert report["num_samples_train"] == 2
        assert report["num_samples_val"] == 1
        assert report["num_samples_test"] == 1
        assert report["num_groups_train"] == 1
        assert report["num_groups_val"] == 1
        assert report["num_groups_test"] == 1