"""Collect evaluated runs into a regression comparison table and its reliability report."""

import argparse
import csv
import json
import warnings
from collections import defaultdict
from pathlib import Path

from src.common.files import project_path, read_csv_rows, read_json, save_json, write_csv
from src.evaluation.reliability import print_reliability, reliability
from src.training.speed_dataset import SAMPLE_FINGERPRINT_VERSION


METRIC_KEYS = ("count", "mae_kmh", "rmse_kmh", "mape_percent", "r2", "max_error_kmh",
               "mae_per_camera_angle", "mae_per_speed", "mae_per_model_name")
# Nested values are stored as JSON text in the CSV table.
JSON_CSV_COLUMNS = ("dataset_identity", "mae_per_camera_angle", "mae_per_speed", "mae_per_model_name")


def summarize_run(evaluation_path, evaluation=None):
    """One comparison row: run/checkpoint identity, validation history and test metrics."""
    run_dir = evaluation_path.parent
    evaluation = read_json(evaluation_path) if evaluation is None else evaluation
    config = read_json(run_dir / "training_config.json")
    metrics = read_csv_rows(run_dir / "metrics.csv")
    summary = {
        "model_name": evaluation["model_name"],
        "run_dir": str(run_dir),
        "evaluation_json": str(evaluation_path),
        "checkpoint": evaluation["checkpoint"],
        "checkpoint_sha256": evaluation["checkpoint_sha256"],
        "checkpoint_epoch": evaluation["checkpoint_epoch"],
        "split": evaluation["split"],
        "dataset_dir": evaluation["dataset_dir"],
        "dataset_identity": evaluation.get("dataset_identity"),
        "frame_selection": evaluation.get("frame_selection"),
        "sample_fingerprint": evaluation.get("sample_fingerprint"),
        "sample_fingerprint_version": evaluation.get("sample_fingerprint_version"),
        "split_csv": evaluation["split_csv"],
        "epochs_completed": len(metrics),
        "pretrained": config["pretrained"],
        "train_mean_speed_kmh": evaluation["train_mean_speed_kmh"],
        "mean_baseline_mae_kmh": evaluation["mean_baseline_mae_kmh"],
        "best_validation_mae_kmh": min(float(row["val_mae_kmh"]) for row in metrics),
        "final_validation_mae_kmh": float(metrics[-1]["val_mae_kmh"]),
    }
    for key in METRIC_KEYS:
        summary[key] = evaluation[key]
    return summary


def eligible_evaluation(evaluation, path, split):
    """True for a normal evaluation of ``split`` with a current sample fingerprint (else warn)."""
    if not isinstance(evaluation, dict):
        warnings.warn(f"Skipping {path}: unsupported evaluation metadata")
        return False
    if evaluation.get("split") != split:
        warnings.warn(f"Skipping {path}: split={evaluation.get('split')}, requested {split}")
        return False
    if evaluation.get("input_check", "none") != "none":
        warnings.warn(f"Skipping {path}: input_check={evaluation.get('input_check')} is not a normal evaluation")
        return False
    fingerprint = evaluation.get("sample_fingerprint")
    if (not isinstance(fingerprint, str) or not fingerprint
            or evaluation.get("sample_fingerprint_version") != SAMPLE_FINGERPRINT_VERSION):
        warnings.warn(f"Skipping {path}: missing/unsupported sample fingerprint")
        return False
    return True


def group_comparable_runs(summaries, split):
    """Group eligible summaries by sample fingerprint; each group is sorted by MAE."""
    groups = defaultdict(list)
    for row in summaries:
        if eligible_evaluation(row, row["evaluation_json"], split):
            groups[row["sample_fingerprint"]].append(row)
    if len(groups) > 1:
        warnings.warn("Sample fingerprints differ; writing separate comparisons for each sample set.")
    return {fingerprint: sorted(rows, key=lambda row: row["mae_kmh"])
            for fingerprint, rows in sorted(groups.items())}


def load_summaries(evaluations, split):
    """Summarize every eligible evaluation, warning about unusable ones."""
    summaries = []
    for path in evaluations:
        try:
            evaluation = read_json(path)
            if eligible_evaluation(evaluation, path, split):
                summaries.append(summarize_run(path, evaluation))
        except (OSError, ValueError, KeyError, TypeError, IndexError, csv.Error) as exc:
            warnings.warn(f"Skipping {path}: unsupported/incomplete evaluation artifacts ({exc})")
    return summaries


def write_reliability(report_path, summaries, split, fingerprint):
    """Write the reliability report of one sample set; warn and skip when it cannot be made."""
    try:
        report = reliability(summaries, split)
    except (OSError, ValueError, KeyError) as exc:
        warnings.warn(f"Reliability skipped for sample fingerprint {fingerprint} "
                      f"(runs: {', '.join(Path(row['run_dir']).name for row in summaries)}): {exc}")
        return
    save_json(report_path, report)
    print_reliability(report)
    print(f"Reliability written to: {report_path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare evaluated speed regression runs.")
    parser.add_argument("--output-root", type=Path, default=Path("training_runs"))
    parser.add_argument("--runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    args = parser.parse_args(argv)
    root = project_path(args.output_root)
    if args.runs:
        evaluations = sorted({path for run in args.runs
                              for path in project_path(run).glob("evaluation_*.json")})
    else:
        evaluations = sorted(root.glob("*/evaluation_*.json"))
    if not evaluations:
        parser.error(f"No evaluated runs found in {root}")
    groups = group_comparable_runs(load_summaries(evaluations, args.split), args.split)
    if not groups:
        parser.error(f"No evaluations with a supported sample fingerprint for split={args.split}")
    output = project_path(args.output) if args.output else root / f"model_comparison_{args.split}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    for fingerprint, summaries in groups.items():
        # Several sample sets get one file set each, tagged with their fingerprint.
        tag = "" if len(groups) == 1 else f"_{fingerprint}"
        destination = output.with_name(f"{output.stem}{tag}{output.suffix}")
        rows = [{key: json.dumps(value) if key in JSON_CSV_COLUMNS else value
                 for key, value in summary.items()} for summary in summaries]
        write_csv(destination, rows, list(rows[0]))
        save_json(destination.with_suffix(".json"), summaries)
        print(f"Split={args.split}; sample fingerprint={fingerprint}")
        print(f"{'Model':<20} {'Frame':<8} {'Val MAE':>10} {'MAE':>10} {'RMSE':>10} {'Mean MAE':>10}  Run / checkpoint")
        for row in summaries:
            print(f"{row['model_name']:<20} {row['frame_selection'] or 'unknown':<8} "
                  f"{row['best_validation_mae_kmh']:>10.3f} "
                  f"{row['mae_kmh']:>10.3f} {row['rmse_kmh']:>10.3f} {row['mean_baseline_mae_kmh']:>10.3f}  "
                  f"{Path(row['run_dir']).name} / {Path(row['checkpoint']).name}")
        print(f"Comparison written to: {destination} and {destination.with_suffix('.json')}")
        write_reliability(destination.with_name(f"model_reliability_{args.split}{tag}.json"),
                          summaries, args.split, fingerprint)


if __name__ == "__main__":
    main()
