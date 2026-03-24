from __future__ import annotations

from pathlib import Path
import argparse
from typing import Optional

import matplotlib.pyplot as plt

import csv
import json
from collections import Counter

from typing import Any, Optional

# Mapping of class IDs to names for the fashion dataset
CLASS_NAMES = {
    0: "background",
    1: "upper_body",
    2: "lower_body",
    3: "full_body",
    4: "shoes",
    5: "accessories",
    6: "skin",
    7: "hair",
    8: "other",
}

# warn if a class covers less than this fraction of total pixels
DEFAULT_UNDERREPRESENTED_THRESHOLD = 0.10
DEFAULT_OVERREPRESENTED_THRESHOLD = 0.60

# --- Dataset analysis functions ---

def load_metadata_from_csv(csv_path: str | Path) -> list[dict[str, str]]:
    """Load metadata rows from a CSV file. Returns a list of dicts where each dict represents a row with column names as keys. Raises errors if the file is missing or empty."""

    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {csv_path}") # explicitly raise if file is missing

    with csv_path.open("r", encoding="utf-8", newline="") as fh: # use newline='' for consistent CSV parsing across platforms
        reader = csv.DictReader(fh)
        rows = list(reader)

    if not rows:
        raise ValueError("Metadata CSV is empty.") # explicitly raise if file is empty

    return rows


def _normalize_value(value: Any) -> str:
    """Normalize a metadata value for consistent grouping. Converts None and empty strings to "unknown"."""

    if value is None: # explicitly check for None to avoid converting falsy values like 0 or False to "unknown"
        return "unknown"

    if isinstance(value, str): # strip whitespace from strings and convert empty strings to "unknown"
        cleaned = value.strip()
        return cleaned if cleaned else "unknown"

    return str(value)


def _build_warnings(
    group_column: str,
    distribution: list[dict[str, Any]],
    underrepresented_threshold: float,
    overrepresented_threshold: float,
) -> list[dict[str, Any]]:
    """Build warning dicts for under- or overrepresented groups based on the distribution and thresholds.""" 

    warnings: list[dict[str, Any]] = []

    for item in distribution: # check each group value's ratio against the thresholds and build appropriate warning dicts

        # if ratio is below underrepresented threshold, add an underrepresentation warning
        if item["ratio"] < underrepresented_threshold: 
            warnings.append(
                {
                    "group_column": group_column,
                    "group_value": item["group_value"],
                    "severity": "warning",
                    "type": "underrepresented",
                    "ratio": item["ratio"],
                    "count": item["count"],
                    "message": (
                        f"{group_column}='{item['group_value']}' is underrepresented "
                        f"({item['ratio']:.2%} < {underrepresented_threshold:.2%})"
                    ),
                }
            )

        # if ratio is above overrepresented threshold, add an overrepresentation warning
        if item["ratio"] > overrepresented_threshold: 
            warnings.append(
                {
                    "group_column": group_column,
                    "group_value": item["group_value"],
                    "severity": "warning",
                    "type": "overrepresented",
                    "ratio": item["ratio"],
                    "count": item["count"],
                    "message": (
                        f"{group_column}='{item['group_value']}' is overrepresented "
                        f"({item['ratio']:.2%} > {overrepresented_threshold:.2%})"
                    ),
                }
            )

    return warnings


def _write_distribution_csv(
    group_distributions: dict[str, list[dict[str, Any]]],
    output_path: Path,
) -> None:
    """Write group distribution data to a CSV file with columns: group_column, group_value, count, ratio."""

    # Use newline='' when opening the file for writing to ensure consistent CSV formatting across platforms
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["group_column", "group_value", "count", "ratio"])

        # Write a row for each group column and its values, including the count and ratio for each group value
        for group_column, values in group_distributions.items():
            for row in values:
                writer.writerow(
                    [
                        group_column,
                        row["group_value"],
                        row["count"],
                        f"{row['ratio']:.6f}",
                    ]
                )


def _plot_group_distribution(
    group_column: str,
    rows: list[dict[str, Any]],
    output_dir: Path,
    show_plots: bool,
) -> str:
    """Create and save a bar plot for the distribution of a group column. Returns the path to the saved plot."""

    labels = [r["group_value"] for r in rows]
    counts = [r["count"] for r in rows]

    plt.figure(figsize=(8, 4))
    plt.bar(labels, counts)
    plt.title(f"Distribution for {group_column}")
    plt.xlabel(group_column)
    plt.ylabel("count")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()

    plot_path = output_dir / f"balance_{group_column}.png"
    plt.savefig(plot_path)

    # Show the plot interactively if requested, otherwise close it to free memory
    if show_plots:
        plt.show()
    else:
        plt.close()

    return str(plot_path)


def analyze_dataset_balance(
    metadata: str | Path | list[dict[str, Any]],
    group_columns: list[str],
    underrepresented_threshold: float = DEFAULT_UNDERREPRESENTED_THRESHOLD,
    overrepresented_threshold: float = DEFAULT_OVERREPRESENTED_THRESHOLD,
    save_dir: Optional[str | Path] = None,
    show_plots: bool = False,
) -> dict[str, Any]:
    """Analyze dataset balance for one or more metadata group columns."""

    # Validate input parameters and raise errors for invalid configurations to prevent silent failures or misleading results later in the analysis. This includes checks for missing group columns, invalid threshold values, and empty metadata.
    if not group_columns:
        raise ValueError("At least one group column must be provided.")

    if underrepresented_threshold < 0 or overrepresented_threshold > 1:
        raise ValueError("Thresholds must be between 0 and 1.")

    if underrepresented_threshold >= overrepresented_threshold:
        raise ValueError("underrepresented_threshold must be lower than overrepresented_threshold.")

    # load metadata rows from CSV if a path is provided, otherwise use the provided list of dicts directly
    if isinstance(metadata, (str, Path)):
        rows = load_metadata_from_csv(metadata)
    else:
        rows = list(metadata)

    # explicitly check if metadata is empty and raise an error if so, to avoid division by zero later on
    if not rows:
        raise ValueError("Metadata is empty.")

    total_samples = len(rows)
    group_distributions: dict[str, list[dict[str, Any]]] = {}
    warnings: list[dict[str, Any]] = []

    # for each group column, calculate the distribution of group values and build warnings based on the specified thresholds. This includes normalizing values for consistent grouping and checking for missing group columns in the metadata.
    for group_column in group_columns:
        missing_column = any(group_column not in row for row in rows)
        if missing_column:
            raise KeyError(f"Group column '{group_column}' is missing in one or more metadata rows.")

        counts = Counter(_normalize_value(row.get(group_column)) for row in rows)

        distribution_rows: list[dict[str, Any]] = []
        for value, count in sorted(counts.items(), key=lambda item: item[0]):
            ratio = count / total_samples
            distribution_rows.append(
                {
                    "group_value": value,
                    "count": count,
                    "ratio": ratio,
                }
            )

        group_distributions[group_column] = distribution_rows
        warnings.extend(
            _build_warnings(
                group_column=group_column,
                distribution=distribution_rows,
                underrepresented_threshold=underrepresented_threshold,
                overrepresented_threshold=overrepresented_threshold,
            )
        )

    result: dict[str, Any] = {
        "total_samples": total_samples,
        "underrepresented_threshold": underrepresented_threshold,
        "overrepresented_threshold": overrepresented_threshold,
        "group_distributions": group_distributions,
        "warnings": warnings,
    }

    # If a save directory is provided, save the analysis results to JSON and CSV files, and generate plots for each group column. The paths to the saved reports and plots are included in the result dict for reference.
    if save_dir is not None:
        output_dir = Path(save_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        json_report_path = output_dir / "dataset_balance_report.json"
        csv_report_path = output_dir / "dataset_balance_distribution.csv"

        json_report_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        _write_distribution_csv(group_distributions, csv_report_path)

        plot_paths: dict[str, str] = {}
        for group_column, values in group_distributions.items():
            plot_paths[group_column] = _plot_group_distribution(
                group_column=group_column,
                rows=values,
                output_dir=output_dir,
                show_plots=show_plots,
            )

        result["report_paths"] = {
            "json": str(json_report_path),
            "csv": str(csv_report_path),
            "plots": plot_paths,
        }

    return result

# --- CLI entry point ---

def _build_cli_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser for the dataset balance analysis tool."""

    parser = argparse.ArgumentParser(
        description="Analyze dataset balance across metadata groups.",
    )
    parser.add_argument( # required argument for the path to the metadata CSV file, which will be loaded and analyzed
        "--metadata",
        required=True,
        help="Path to metadata CSV file.",
    )
    parser.add_argument(
        "--groups",
        nargs="+",
        required=True,
        help="One or more metadata columns to analyze (e.g. age_group education).",
    )
    parser.add_argument(
        "--under-threshold",
        type=float,
        default=DEFAULT_UNDERREPRESENTED_THRESHOLD,
        help="Underrepresentation warning threshold (0-1).",
    )
    parser.add_argument(
        "--over-threshold",
        type=float,
        default=DEFAULT_OVERREPRESENTED_THRESHOLD,
        help="Overrepresentation warning threshold (0-1).",
    )
    parser.add_argument(
        "--save-dir",
        default=None,
        help="Optional directory for JSON/CSV reports and plots.",
    )
    parser.add_argument( # flag to control whether plots are displayed interactively or just saved to files
        "--show-plots",
        action="store_true",
        help="Display plots interactively.",
    )
    return parser


# --- Main function for CLI execution ---

def main() -> None:
    """Entry point for the CLI. Parses arguments and runs the dataset balance analysis."""

    parser = _build_cli_parser()
    args = parser.parse_args()

    result = analyze_dataset_balance(
        metadata=args.metadata,
        group_columns=args.groups,
        underrepresented_threshold=args.under_threshold,
        overrepresented_threshold=args.over_threshold,
        save_dir=args.save_dir,
        show_plots=args.show_plots,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()