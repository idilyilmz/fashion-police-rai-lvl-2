# Dataset Balance Analysis

**Source**: `src/model/dataset_analysis.py`

Analyzes metadata balance across one or more groups (for example `age_group`, `education`, `gender`) and flags under- and overrepresentation early in the pipeline.

This module supports the bias-detection user story by computing group distributions, generating warnings, and exporting reports and plots.

## Usage

Run from the project root:

```bash
python src/model/dataset_analysis.py \
    --metadata path/to/metadata.csv \
    --groups age_group education \
    --under-threshold 0.10 \
    --over-threshold 0.60 \
    --save-dir reports/dataset_balance
```

Required arguments:

- `--metadata`
- `--groups`

Optional arguments:

- `--under-threshold` (default `0.10`)
- `--over-threshold` (default `0.60`)
- `--save-dir` (if omitted, no files are written)
- `--show-plots` (shows plots interactively)

## Expected Metadata Format

Input should be a CSV with one row per sample and one or more group columns.

Example:

```csv
image_id,age_group,education,gender
img_0001,18-25,hbo,female
img_0002,26-35,wo,male
img_0003,18-25,mbo,female
```

## What It Computes

For each group column:

- `count` per group value
- `ratio = count / total_samples`
- warnings when `ratio < under-threshold`
- warnings when `ratio > over-threshold`

Returned payload includes:

- `total_samples`
- thresholds used
- `group_distributions`
- `warnings`
- optional `report_paths`

## Output Files

When `--save-dir` is provided, the script creates:

```text
<save-dir>/
├── dataset_balance_report.json
├── dataset_balance_distribution.csv
├── balance_<group_1>.png
└── balance_<group_n>.png
```

## Example Warning

```text
education='mbo' is underrepresented (8.00% < 10.00%)
```

## Error Handling

The script fails early with clear errors for:

- missing metadata file
- empty metadata file
- missing group columns
- invalid threshold settings

## Related Tests

Coverage is implemented in:

- `tests/test_dataset_analysis.py`

Test cases verify:

- distribution calculation
- under/overrepresentation warnings
- report file generation
- behavior on small and large datasets
- input dataset immutability

## User Story Traceability

This section maps the implemented code and tests directly to the issue tasks and acceptance criteria.

### Taken (Tasks)

- [x] **Automatische berekening van groepsdistributies**  
    `analyze_dataset_balance` uses `Counter` to compute per-group value counts and ratios, stored in `group_distributions`. Validated by `test_calculates_group_distribution`.

- [x] **Drempels voor onder- en overrepresentatie**  
    `DEFAULT_UNDERREPRESENTED_THRESHOLD = 0.10` and `DEFAULT_OVERREPRESENTED_THRESHOLD = 0.60` are configurable per call. `_build_warnings` applies them. Validated by `test_generates_under_and_over_representation_warnings`.

- [x] **Rapportages en visualisaties**  
    `_write_distribution_csv`, JSON reporting, and `_plot_group_distribution` (bar charts per group) are generated when `save_dir` is provided. Validated by `test_creates_report_files_and_plots`.

- [x] **Testen met kleine en grote datasets**  
    `test_handles_small_and_large_datasets` explicitly tests with 2 rows and 10,000 rows.

- [x] **Waarschuwingen bij scheve datasets**  
    `_build_warnings` triggers for both under- and overrepresentation. `test_generates_under_and_over_representation_warnings` verifies both warning types for a 90/10 split.

### Acceptatiecriteria

- [x] **Het systeem berekent automatisch de verdeling van groepen**  
    `analyze_dataset_balance` computes distributions for every column in `group_columns` without manual post-processing.

- [x] **Waarschuwingen worden gegenereerd bij onder-/oververtegenwoordiging**  
    `_build_warnings` returns structured warning dictionaries with `type`, `ratio`, `count`, and a readable `message`.

- [x] **Rapportages of visualisaties geven inzicht in datasetbalans**  
    A JSON report, CSV distribution file, and one PNG bar chart per group column are saved to `save_dir`.

- [x] **Functionaliteit werkt zowel voor kleine als grote datasets**  
    Confirmed by `test_handles_small_and_large_datasets` (2 rows and 10,000 rows both pass).

- [x] **De dataset blijft bruikbaar en consistent na controle**  
    `analyze_dataset_balance` only reads metadata and does not mutate input rows. Confirmed by `test_input_dataset_remains_unchanged`.

## Legacy Context

The previous documentation version described a folder-based class counter (for example class subfolders like `male/` and `female/`) and referenced `src/backend/dataset_analysis.py`.

That legacy script is not present in the current repository anymore. The active implementation is metadata-driven in `src/model/dataset_analysis.py`, because this fits the current bias-check user story better:

- analyze balance per metadata group column
- configurable warning thresholds
- structured warnings and report exports

If needed, folder-based class counting can be documented separately as a historical or auxiliary workflow, but it is not the currently implemented pipeline in this codebase.