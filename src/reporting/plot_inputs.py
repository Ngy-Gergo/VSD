"""Read and validate the saved dataset and run artifacts that the figures are drawn from."""

import csv
import hashlib
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

from src.common.files import project_path, read_json
from src.dataset.dataset_common import relative_pass_path


SPLITS = ("train", "val", "test")
METRICS_REQUIRED_COLUMNS = ("epoch", "train_loss", "val_loss", "val_mae_kmh")
PASS_REQUIRED_COLUMNS = (
    "relative_pass_path", "model_name", "speed_kmh", "camera_angle_deg",
)
PREDICTIONS_REQUIRED_COLUMNS = (
    *PASS_REQUIRED_COLUMNS, "predicted_kmh", "error_kmh",
)
# A comparison record belongs to an evaluation only if all of these agree.
COMPARISON_IDENTITY_KEYS = (
    "split", "sample_fingerprint", "sample_fingerprint_version", "checkpoint_sha256",
    "checkpoint_epoch", "model_name", "frame_selection", "count", "mae_kmh", "rmse_kmh",
    "train_mean_speed_kmh", "mean_baseline_mae_kmh",
)


def report_skip(description, reason):
    print(f"Skipping {description}: {reason}", file=sys.stderr)


def read_optional(description, reader, *args):
    """Call reader(*args); on any failure report the skip and return None."""
    try:
        return reader(*args)
    except Exception as exc:
        report_skip(description, exc)
        return None


def require(value, description):
    if value is None:
        raise ValueError(f"Missing or invalid {description}")
    return value


def read_csv_dicts(path):
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError(f"Required file is empty: {path}")
        rows = list(reader)
        if any(None in row for row in rows):
            raise ValueError(f"Too many CSV fields in: {path}")
        return rows, reader.fieldnames


def read_json_object(path):
    data = read_json(path, encoding="utf-8-sig")
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in: {path}")
    return data


def read_optional_json(path):
    return read_optional(str(path), read_json_object, path)


def validate_required_columns(fieldnames, required_columns, source_path):
    missing = [column for column in required_columns if column not in fieldnames]
    if missing:
        raise ValueError(f"{source_path} is missing required columns: {', '.join(missing)}")


def float_value(row, column, source_path, row_index=None):
    try:
        value = float(row[column])
        if not math.isfinite(value):
            raise ValueError("non-finite value")
        return value
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        location = f" row {row_index}" if row_index is not None else ""
        raise ValueError(f"{source_path}{location} has invalid number for '{column}'") from exc


def nonnegative_metric(row, key, source):
    value = float_value(row, key, source)
    if value < 0:
        raise ValueError(f"Negative {key} in {source}")
    return value


def read_metrics(run_dir):
    """Per-epoch training metrics sorted by epoch; epochs must be unique positive integers."""
    path = run_dir / "metrics.csv"
    rows, fieldnames = read_csv_dicts(path)
    validate_required_columns(fieldnames, METRICS_REQUIRED_COLUMNS, path)
    if not rows:
        raise ValueError(f"Required file has no metric rows: {path}")
    metrics = []
    seen = set()
    # CSV row numbers in messages count the header as row 1.
    for index, row in enumerate(rows, start=2):
        values = {key: float_value(row, key, path, index) for key in METRICS_REQUIRED_COLUMNS}
        epoch = values["epoch"]
        valid_epoch = epoch.is_integer() and epoch >= 1 and epoch not in seen
        if not valid_epoch or values["val_mae_kmh"] < 0:
            raise ValueError(f"Invalid/duplicate epoch or negative MAE in {path} row {index}")
        seen.add(epoch)
        values["epoch"] = int(epoch)
        metrics.append(values)
    return sorted(metrics, key=lambda row: row["epoch"])


def parse_pass_values(row, path, index):
    """Check the car model folder and convert speed/angle to validated floats in place."""
    if not row["model_name"] or Path(row["relative_pass_path"]).parts[0] != row["model_name"]:
        raise ValueError(f"Invalid car model/path in {path} row {index}")
    for key in ("speed_kmh", "camera_angle_deg"):
        row[key] = float_value(row, key, path, index)
    if row["speed_kmh"] <= 0 or not 0 < row["camera_angle_deg"] <= 90:
        raise ValueError(f"Invalid speed/camera angle in {path} row {index}")


def parse_prediction_values(row, path, index):
    """Convert prediction columns in place; error_kmh must equal predicted - true speed."""
    for key in ("predicted_kmh", "error_kmh"):
        row[key] = float_value(row, key, path, index)
    if not math.isclose(row["predicted_kmh"] - row["speed_kmh"], row["error_kmh"],
                        rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"Inconsistent error_kmh in {path} row {index}")


def read_pass_rows(path, dataset_dir, predictions=False):
    """Rows of a metadata, split or predictions CSV with normalized, unique pass paths."""
    rows, fieldnames = read_csv_dicts(path)
    required = PREDICTIONS_REQUIRED_COLUMNS if predictions else PASS_REQUIRED_COLUMNS
    validate_required_columns(fieldnames, required, path)
    seen = set()
    for index, row in enumerate(rows, start=2):
        passage = relative_pass_path(dataset_dir, row["relative_pass_path"] or "")
        if passage in seen:
            raise ValueError(f"Duplicate pass in {path}: {passage}")
        seen.add(passage)
        row["relative_pass_path"] = passage
        parse_pass_values(row, path, index)
        if predictions:
            parse_prediction_values(row, path, index)
    if predictions and not rows:
        raise ValueError(f"Required file has no predictions: {path}")
    return rows


def same_pass_metadata(row, reference):
    return all(row[key] == reference[key] for key in PASS_REQUIRED_COLUMNS)


def read_split_assignments(splits_dir, dataset_dir, metadata):
    """Map each pass path to its split; every split row must match metadata.csv."""
    require(metadata, "metadata.csv")
    by_path = {row["relative_pass_path"]: row for row in metadata}
    assignments = {}
    for split in SPLITS:
        path = splits_dir / f"{split}.csv"
        for row in read_pass_rows(path, dataset_dir):
            passage = row["relative_pass_path"]
            if passage in assignments:
                raise ValueError(f"Pass belongs to multiple splits: {passage}")
            if passage not in by_path:
                raise ValueError(f"{path} contains a pass absent from metadata.csv: {passage}")
            if not same_pass_metadata(row, by_path[passage]):
                raise ValueError(f"{path} disagrees with metadata.csv: {passage}")
            assignments[passage] = split
    return assignments


def comparison_paths(runs_root, split):
    """Existing comparison files; compare_models appends the full fingerprint when sample sets differ."""
    candidates = set(runs_root.glob(f"model_comparison_{split}_*.json"))
    candidates.add(runs_root / f"model_comparison_{split}.json")
    return sorted(path for path in candidates if path.is_file())


def comparison_record_key(row, split):
    """The resolved run folder a comparison record describes."""
    if (not isinstance(row, dict) or not isinstance(row.get("run_dir"), str)
            or not row["run_dir"].strip()):
        raise ValueError("comparison record needs run_dir")
    if row.get("split") != split:
        raise ValueError(f"record is not for split={split}")
    return project_path(row["run_dir"])


def read_comparisons(runs_root, split):
    """Unique comparison records grouped by run folder; unusable files or records are skipped."""
    records = defaultdict(list)
    for path in comparison_paths(runs_root, split):
        data = read_optional(str(path), read_json, path, "utf-8-sig")
        if data is None:
            continue
        if not isinstance(data, list):
            report_skip(str(path), "expected a list of comparison records")
            continue
        for row in data:
            try:
                key = comparison_record_key(row, split)
            except Exception as exc:
                report_skip(str(path), exc)
                continue
            if row not in records[key]:
                records[key].append(row)
    return records


def requested_run_path(root, path):
    """A --runs value names a folder under the runs root, or any other path."""
    candidate = root / path
    if not path.is_absolute() and candidate.is_dir():
        return candidate
    return project_path(path)


def has_run_artifacts(path, split):
    names = ("metrics.csv", "training_config.json", f"evaluation_{split}.json",
             f"predictions_{split}.csv")
    return path.is_dir() and any((path / name).is_file() for name in names)


def discover_runs(args):
    """Requested run folders, or every run-like folder directly under the runs root."""
    root = project_path(args.runs_root)
    if args.runs:
        paths = [requested_run_path(root, path) for path in args.runs]
    else:
        if not root.is_dir():
            raise FileNotFoundError(f"Run root not found: {root}")
        paths = [path for path in root.iterdir() if has_run_artifacts(path, args.split)]
    return sorted({path.resolve() for path in paths}, key=lambda path: str(path).casefold())


def sanitize_filename_part(value):
    sanitized = re.sub(r"[^A-Za-z0-9_.-]", "_", str(value).strip())
    return sanitized.strip("._") or "run"


def safe_run_name(run_dir):
    """Filename-safe run name; the path digest separates same-named runs in different roots."""
    digest = hashlib.sha256(str(run_dir).encode("utf-8")).hexdigest()[:10]
    return f"{sanitize_filename_part(run_dir.name)}_{digest}"


def same_identity(left, right):
    return all(left.get(key) == right.get(key) for key in COMPARISON_IDENTITY_KEYS)


def comparison_for_run(summaries, evaluation, run_dir):
    """The one comparison record that matches the run's current evaluation, or None."""
    description = f"comparison record for {run_dir}"
    if evaluation is None:
        matching = summaries
    else:
        matching = [row for row in summaries if same_identity(row, evaluation)]
        if summaries and not matching:
            report_skip(description, "does not match the current evaluation")
    if not matching:
        return None
    if not all(same_identity(row, matching[0]) for row in matching[1:]):
        report_skip(description, "multiple evaluations; cannot select a checkpoint")
        return None
    return matching[0]


def evaluation_file_name(evaluation, comparison, split):
    """Evaluation file the run's figures use; a lone comparison record may name another checkpoint."""
    name = f"evaluation_{split}.json"
    if evaluation is not None or comparison is None:
        return name
    name = Path(comparison.get("evaluation_json", name)).name
    if not re.fullmatch(rf"evaluation_{split}(?:_.+)?\.json", name):
        raise ValueError(f"Invalid evaluation_json name: {name}")
    return name


def predictions_path_for(run_dir, evaluation_name):
    """predictions_<suffix>.csv belonging to evaluation_<suffix>.json."""
    suffix = evaluation_name[len("evaluation_"):-len(".json")]
    return run_dir / f"predictions_{suffix}.csv"


def run_identity(run_dir, config, evaluation):
    """(model name, frame selection), preferring the evaluation over the training config."""
    identity = evaluation or {}
    model_name = str(identity.get("model_name") or config.get("model") or
                     config.get("model_name") or run_dir.name)
    selection = str(identity.get("frame_selection") or config.get("frame_selection") or "unknown")
    return model_name, selection


def load_run(run_dir, comparisons, split, dataset_dir):
    """Collect one run's artifacts; missing optional parts are reported and left as None."""
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run folder not found: {run_dir}")
    config = read_optional_json(run_dir / "training_config.json") or {}
    evaluation_path = run_dir / f"evaluation_{split}.json"
    evaluation = read_optional_json(evaluation_path) if evaluation_path.exists() else None
    comparison = comparison_for_run(comparisons.get(run_dir, []), evaluation, run_dir)
    predictions_path = predictions_path_for(
        run_dir, evaluation_file_name(evaluation, comparison, split))
    if evaluation is None:
        # The comparison record then stands in for the missing evaluation.
        evaluation = comparison
    model_name, selection = run_identity(run_dir, config, evaluation)
    is_control = model_name == "single_frame"
    return {
        "run_dir": run_dir, "model_name": model_name,
        "model_key": f"single_frame:{selection}" if is_control else model_name,
        "is_control": is_control, "frame_selection": selection,
        "safe_run_name": safe_run_name(run_dir),
        "training_config": config, "evaluation": evaluation, "comparison": comparison,
        "dataset_dir": dataset_dir,
        "metrics": read_optional(str(run_dir / "metrics.csv"), read_metrics, run_dir),
        "predictions": read_optional(str(predictions_path), read_pass_rows,
                                     predictions_path, dataset_dir, True),
    }
