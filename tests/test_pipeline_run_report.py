import json
import csv
from pathlib import Path

import pytest

from src.model.evaluation.dataset_summary import (
    PipelineRunReport,
    accumulate_run_stats,
    create_run_report,
    export_pipeline_run_report,
)


# --- create_run_report ---

class TestCreateRunReport:
    def test_sets_run_dir(self, tmp_path):
        report = create_run_report(tmp_path)
        assert report.run_dir == str(tmp_path)

    def test_generates_run_id_when_not_provided(self, tmp_path):
        report = create_run_report(tmp_path)
        assert len(report.run_id) > 0

    def test_uses_provided_run_id(self, tmp_path):
        report = create_run_report(tmp_path, run_id="run_001")
        assert report.run_id == "run_001"

    def test_started_at_is_iso8601(self, tmp_path):
        from datetime import datetime
        report = create_run_report(tmp_path)
        parsed = datetime.fromisoformat(report.started_at)
        assert parsed is not None

    def test_counters_start_at_zero(self, tmp_path):
        report = create_run_report(tmp_path)
        assert report.total_generated == 0
        assert report.filtered_overlap == 0
        assert report.filtered_small == 0
        assert report.filtered_no_id == 0
        assert report.filtered_waiting_stability == 0
        assert report.filtered_seen == 0
        assert report.filtered_not_standing == 0
        assert report.total_filtered == 0


# --- accumulate_run_stats ---

class TestAccumulateRunStats:
    def test_increments_generated(self, tmp_path):
        report = create_run_report(tmp_path)
        accumulate_run_stats(report, generated=5)
        assert report.total_generated == 5

    def test_accumulates_across_multiple_calls(self, tmp_path):
        report = create_run_report(tmp_path)
        accumulate_run_stats(report, generated=3)
        accumulate_run_stats(report, generated=2)
        assert report.total_generated == 5

    def test_increments_all_filter_counters(self, tmp_path):
        report = create_run_report(tmp_path)
        accumulate_run_stats(
            report,
            generated=4,
            filtered_overlap=2,
            filtered_small=1,
            filtered_no_id=1,
            filtered_waiting_stability=3,
            filtered_seen=2,
            filtered_not_standing=1,
        )
        assert report.filtered_overlap == 2
        assert report.filtered_small == 1
        assert report.filtered_no_id == 1
        assert report.filtered_waiting_stability == 3
        assert report.filtered_seen == 2
        assert report.filtered_not_standing == 1

    def test_total_filtered_is_sum_of_breakdown(self, tmp_path):
        report = create_run_report(tmp_path)
        accumulate_run_stats(
            report,
            generated=0,
            filtered_overlap=2,
            filtered_small=3,
            filtered_no_id=1,
            filtered_waiting_stability=4,
            filtered_seen=2,
            filtered_not_standing=1,
        )
        assert report.total_filtered == 2 + 3 + 1 + 4 + 2 + 1

    def test_defaults_all_filters_to_zero(self, tmp_path):
        report = create_run_report(tmp_path)
        accumulate_run_stats(report, generated=10)
        assert report.total_filtered == 0

    def test_simulates_full_run(self, tmp_path):
        report = create_run_report(tmp_path)
        frames = [
            {"generated": 2, "filtered_overlap": 1, "filtered_not_standing": 1},
            {"generated": 1, "filtered_small": 2, "filtered_seen": 1},
            {"generated": 3, "filtered_waiting_stability": 5},
        ]
        for frame in frames:
            accumulate_run_stats(report, **frame)

        assert report.total_generated == 6
        assert report.filtered_overlap == 1
        assert report.filtered_small == 2
        assert report.filtered_seen == 1
        assert report.filtered_not_standing == 1
        assert report.filtered_waiting_stability == 5


# --- export_pipeline_run_report ---

class TestExportPipelineRunReport:
    def test_creates_json_and_csv(self, tmp_path):
        report = create_run_report(tmp_path, run_id="run_test")
        accumulate_run_stats(report, generated=10, filtered_overlap=2)

        json_path, csv_path = export_pipeline_run_report(report, output_dir=tmp_path)

        assert json_path.exists()
        assert csv_path.exists()

    def test_json_contains_run_id(self, tmp_path):
        report = create_run_report(tmp_path, run_id="run_abc")
        export_pipeline_run_report(report, output_dir=tmp_path)

        data = json.loads((tmp_path / "pipeline_run_report.json").read_text())
        assert data["run_id"] == "run_abc"

    def test_json_contains_generated_and_filtered_totals(self, tmp_path):
        report = create_run_report(tmp_path, run_id="run_xyz")
        accumulate_run_stats(
            report,
            generated=7,
            filtered_overlap=3,
            filtered_not_standing=2,
        )
        export_pipeline_run_report(report, output_dir=tmp_path)

        data = json.loads((tmp_path / "pipeline_run_report.json").read_text())
        assert data["total_generated"] == 7
        assert data["total_filtered"] == 5

    def test_json_breakdown_matches_counters(self, tmp_path):
        report = create_run_report(tmp_path, run_id="run_bd")
        accumulate_run_stats(
            report,
            generated=0,
            filtered_overlap=1,
            filtered_small=2,
            filtered_no_id=3,
            filtered_waiting_stability=4,
            filtered_seen=5,
            filtered_not_standing=6,
        )
        export_pipeline_run_report(report, output_dir=tmp_path)

        data = json.loads((tmp_path / "pipeline_run_report.json").read_text())
        bd = data["filtered_breakdown"]
        assert bd["overlap"] == 1
        assert bd["small_detection"] == 2
        assert bd["no_tracking_id"] == 3
        assert bd["waiting_stability"] == 4
        assert bd["duplicate_seen"] == 5
        assert bd["not_standing"] == 6

    def test_csv_has_metric_value_header(self, tmp_path):
        report = create_run_report(tmp_path, run_id="run_csv")
        export_pipeline_run_report(report, output_dir=tmp_path)

        with (tmp_path / "pipeline_run_report.csv").open(newline="") as f:
            rows = list(csv.reader(f))

        assert rows[0] == ["metric", "value"]

    def test_csv_contains_all_metrics(self, tmp_path):
        report = create_run_report(tmp_path, run_id="run_csv2")
        accumulate_run_stats(report, generated=5, filtered_seen=2)
        export_pipeline_run_report(report, output_dir=tmp_path)

        with (tmp_path / "pipeline_run_report.csv").open(newline="") as f:
            metrics = {row[0] for row in csv.reader(f) if row}

        expected = {
            "metric",
            "run_id",
            "run_dir",
            "started_at",
            "total_generated",
            "total_filtered",
            "filtered_overlap",
            "filtered_small_detection",
            "filtered_no_tracking_id",
            "filtered_waiting_stability",
            "filtered_duplicate_seen",
            "filtered_not_standing",
        }
        assert expected.issubset(metrics)

    def test_saves_to_run_dir_by_default(self, tmp_path):
        report = create_run_report(tmp_path, run_id="run_default")
        json_path, csv_path = export_pipeline_run_report(report)

        assert json_path == tmp_path / "pipeline_run_report.json"
        assert csv_path == tmp_path / "pipeline_run_report.csv"
        assert json_path.exists()
        assert csv_path.exists()

    def test_returns_paths_to_created_files(self, tmp_path):
        report = create_run_report(tmp_path, run_id="run_paths")
        json_path, csv_path = export_pipeline_run_report(report, output_dir=tmp_path)

        assert json_path == tmp_path / "pipeline_run_report.json"
        assert csv_path == tmp_path / "pipeline_run_report.csv"
