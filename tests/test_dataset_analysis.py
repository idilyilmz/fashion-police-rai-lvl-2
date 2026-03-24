import json

import pytest

from src.model.dataset_analysis import analyze_dataset_balance


def test_calculates_group_distribution() -> None:
	metadata = [
		{"age_group": "18-25", "education": "hbo"},
		{"age_group": "18-25", "education": "hbo"},
		{"age_group": "26-35", "education": "wo"},
		{"age_group": "36-45", "education": "mbo"},
	]

	result = analyze_dataset_balance(
		metadata=metadata,
		group_columns=["age_group", "education"],
		underrepresented_threshold=0.10,
		overrepresented_threshold=0.70,
	)

	age_distribution = {
		row["group_value"]: row["count"]
		for row in result["group_distributions"]["age_group"]
	}

	assert result["total_samples"] == 4
	assert age_distribution == {"18-25": 2, "26-35": 1, "36-45": 1}


def test_generates_under_and_over_representation_warnings() -> None:
	metadata = [{"group": "A"}] * 90 + [{"group": "B"}] * 10

	result = analyze_dataset_balance(
		metadata=metadata,
		group_columns=["group"],
		underrepresented_threshold=0.20,
		overrepresented_threshold=0.80,
	)

	warning_types = {
		(w["group_value"], w["type"]) for w in result["warnings"] if w["group_column"] == "group"
	}

	assert ("A", "overrepresented") in warning_types
	assert ("B", "underrepresented") in warning_types


def test_creates_report_files_and_plots(tmp_path) -> None:
	metadata = [
		{"gender": "female", "education": "hbo"},
		{"gender": "male", "education": "wo"},
		{"gender": "female", "education": "wo"},
	]

	result = analyze_dataset_balance(
		metadata=metadata,
		group_columns=["gender", "education"],
		save_dir=tmp_path,
		show_plots=False,
	)

	report_paths = result["report_paths"]
	json_path = tmp_path / "dataset_balance_report.json"
	csv_path = tmp_path / "dataset_balance_distribution.csv"
	gender_plot = tmp_path / "balance_gender.png"
	education_plot = tmp_path / "balance_education.png"

	assert report_paths["json"] == str(json_path)
	assert report_paths["csv"] == str(csv_path)
	assert json_path.exists()
	assert csv_path.exists()
	assert gender_plot.exists()
	assert education_plot.exists()

	persisted = json.loads(json_path.read_text(encoding="utf-8"))
	assert persisted["total_samples"] == 3


def test_handles_small_and_large_datasets() -> None:
	small_metadata = [{"group": "A"}, {"group": "B"}]
	large_metadata = [{"group": "A"}] * 7000 + [{"group": "B"}] * 3000

	small_result = analyze_dataset_balance(
		metadata=small_metadata,
		group_columns=["group"],
	)
	large_result = analyze_dataset_balance(
		metadata=large_metadata,
		group_columns=["group"],
		underrepresented_threshold=0.25,
		overrepresented_threshold=0.75,
	)

	assert small_result["total_samples"] == 2
	assert large_result["total_samples"] == 10000
	assert large_result["warnings"] == []


def test_input_dataset_remains_unchanged() -> None:
	metadata = [
		{"group": "A"},
		{"group": "B"},
	]
	original = [row.copy() for row in metadata]

	analyze_dataset_balance(metadata=metadata, group_columns=["group"])

	assert metadata == original


def test_raises_for_missing_group_column() -> None:
	metadata = [{"group": "A"}, {"group": "B"}]

	with pytest.raises(KeyError, match="missing"):
		analyze_dataset_balance(metadata=metadata, group_columns=["age_group"])


def test_raises_for_empty_metadata() -> None:
	with pytest.raises(ValueError, match="empty"):
		analyze_dataset_balance(metadata=[], group_columns=["group"])
