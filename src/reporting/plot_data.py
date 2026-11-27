"""Plotted values derived from predictions, cross-checked against the saved evaluations."""

import math
import re
from collections import defaultdict

from src.common.files import project_path
from src.reporting.plot_inputs import (
    float_value, nonnegative_metric, read_pass_rows, report_skip, require, same_pass_metadata,
)
from src.reporting.plot_style import run_display_order


METRIC_TOLERANCE_KMH = 1e-3
GROUP_COLUMNS = {
    "mae_per_camera_angle": "camera_angle_deg", "mae_per_speed": "speed_kmh",
    "mae_per_model_name": "model_name",
}


def matches_saved(value, saved):
    return math.isclose(value, saved, rel_tol=0, abs_tol=METRIC_TOLERANCE_KMH)


def error_metrics(errors):
    return {"mae_kmh": math.fsum(abs(error) for error in errors) / len(errors),
            "rmse_kmh": math.sqrt(math.fsum(error * error for error in errors) / len(errors))}


def check_prediction_passes(predictions, evaluation, dataset_dir):
    """Predictions must cover exactly the passes of the evaluation's split CSV, unchanged."""
    split_csv = evaluation.get("split_csv")
    if not isinstance(split_csv, str) or not split_csv.strip():
        raise ValueError("Evaluation has no split_csv; cannot validate prediction sample identities")
    expected = {row["relative_pass_path"]: row
                for row in read_pass_rows(project_path(split_csv), dataset_dir)}
    expected_paths = set(expected)
    actual = {row["relative_pass_path"] for row in predictions}
    if actual != expected_paths:
        missing = len(expected_paths - actual)
        unexpected = len(actual - expected_paths)
        raise ValueError("Prediction sample identities (relative_pass_path set) disagree with "
                         f"evaluation split CSV {split_csv}: "
                         f"{missing} missing, {unexpected} unexpected")
    for row in predictions:
        passage = row["relative_pass_path"]
        if not same_pass_metadata(row, expected[passage]):
            raise ValueError(f"Prediction metadata disagrees with evaluation split CSV: {passage}")


def run_predictions(run, split):
    """The run's predictions after checking passes, count and MAE/RMSE against its evaluation."""
    predictions = require(run["predictions"], f"predictions_{split}.csv")
    evaluation = require(run["evaluation"], f"evaluation_{split}.json for prediction validation")
    if evaluation.get("split") != split:
        raise ValueError(f"Evaluation is not for split={split}")
    if evaluation.get("count") != len(predictions):
        raise ValueError("Prediction count disagrees with evaluation")
    check_prediction_passes(predictions, evaluation, run["dataset_dir"])
    errors = [row["predicted_kmh"] - row["speed_kmh"] for row in predictions]
    for key, value in error_metrics(errors).items():
        saved = nonnegative_metric(evaluation, key, f"evaluation_{split}.json")
        if not matches_saved(value, saved):
            raise ValueError(f"Predictions {key}={value:.6f} disagrees with "
                             f"evaluation {key}={saved:.6f} (tolerance 0.001 km/h)")
    return predictions


def baseline_metrics(run, split):
    """MAE/RMSE of always predicting the training-set mean speed on the run's passes."""
    evaluation = require(run["evaluation"], f"evaluation_{split}.json")
    mean = float_value(evaluation, "train_mean_speed_kmh", run["run_dir"])
    errors = [mean - row["speed_kmh"] for row in run_predictions(run, split)]
    return {"mean": mean, **error_metrics(errors)}


def comparison_rows(runs, split):
    """(run, saved MAE/RMSE, train-mean baseline) for every run that can be compared."""
    selected = []
    for run in runs:
        try:
            summary = require(run["comparison"] or run["evaluation"],
                              f"matching comparison record or evaluation_{split}.json")
            metrics = {key: nonnegative_metric(summary, key, run["run_dir"])
                       for key in ("mae_kmh", "rmse_kmh")}
            selected.append((run, metrics, baseline_metrics(run, split)))
        except Exception as exc:
            report_skip(f"MAE/RMSE comparison for {run['run_dir']}", exc)
    if not selected:
        raise ValueError("No runs with evaluation metrics and validated baseline prediction targets")
    return selected


def saved_group_maes(evaluation, key, numeric):
    """Group MAEs saved in the evaluation, keyed like prediction_group_maes."""
    values = evaluation.get(key)
    if not isinstance(values, dict) or not values:
        raise ValueError(f"Missing or empty {key}")
    saved = {}
    for label in values:
        group = float_value({"label": label}, "label", key) if numeric else str(label)
        if group in saved:
            raise ValueError(f"Duplicate numeric group in {key}: {label}")
        saved[group] = nonnegative_metric(values, label, key)
    return saved


def prediction_group_maes(rows, column, numeric):
    errors = defaultdict(list)
    for row in rows:
        # Match the numeric group labels saved by evaluate.grouped_mae.
        group = float(f"{row[column]:g}") if numeric else str(row[column])
        errors[group].append(abs(row["predicted_kmh"] - row["speed_kmh"]))
    return {group: math.fsum(values) / len(values) for group, values in errors.items()}


def check_group_maes(points, saved, key):
    if points.keys() != saved.keys():
        raise ValueError(f"Prediction groups disagree with evaluation {key}")
    for label, value in points.items():
        if not matches_saved(value, saved[label]):
            raise ValueError(f"Predictions {key}[{label}]={value:.6f} disagrees with "
                             f"evaluation {saved[label]:.6f} (tolerance 0.001 km/h)")


def grouped_values(runs, key, numeric, split):
    """(run, {group: MAE}) for each run whose predictions reproduce the saved group MAEs."""
    column = GROUP_COLUMNS[key]
    selected = []
    for run in runs:
        try:
            rows = run_predictions(run, split)
            evaluation = require(run["evaluation"], "evaluation JSON")
            saved = saved_group_maes(evaluation, key, numeric)
            points = prediction_group_maes(rows, column, numeric)
            check_group_maes(points, saved, key)
            selected.append((run, points))
        except Exception as exc:
            report_skip(f"{key} for {run['run_dir']}", exc)
    if not selected:
        raise ValueError(f"No valid {key} values")
    return selected


def sample_set(evaluation):
    """(version, fingerprint) of a supported sample fingerprint, otherwise None."""
    fingerprint = evaluation.get("sample_fingerprint")
    version = evaluation.get("sample_fingerprint_version")
    valid_fingerprint = (isinstance(fingerprint, str)
                         and re.fullmatch(r"[0-9a-fA-F]{64}", fingerprint) is not None)
    # type() rather than isinstance() so that booleans are rejected.
    valid_version = type(version) is int and version >= 1
    return (version, fingerprint) if valid_fingerprint and valid_version else None


def group_comparable_runs(runs, split):
    """Runs evaluated on the same sample set, keyed by (version, fingerprint), in display order."""
    groups = defaultdict(list)
    for run in runs:
        description = f"comparisons for {run['run_dir']}"
        evaluation = run["evaluation"]
        if evaluation is None or evaluation.get("split") != split:
            report_skip(description, f"missing evaluation for split={split}")
            continue
        key = sample_set(evaluation)
        if key is None:
            report_skip(description, "missing/unsupported sample fingerprint")
            continue
        groups[key].append(run)
    if len(groups) > 1:
        print("Sample fingerprints or versions differ; generating separate figures for each sample set.")
    return {key: sorted(values, key=run_display_order) for key, values in sorted(groups.items())}
