"""Inspect a generated dataset: pass validity, speed x angle coverage and the expected grid."""

import argparse
import csv
import sys
from collections import Counter
from itertools import product
from pathlib import Path

from src.common.files import project_path, read_json, save_json
from src.dataset.dataset_common import (
    SUPPORTED_EXTENSIONS, inspect_pass, number, read_manifest, read_metadata,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Inspect a generated vehicle speed dataset.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--expected-grid", type=Path)
    parser.add_argument("--models-dir", type=Path, default=Path("assets/models"))
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--require-manifest", action="store_true")
    return parser.parse_args()


def read_expected_grid(path, models_dir="assets/models"):
    """Return the expected ``(model, speed, angle)`` combinations."""
    config = read_json(path)
    if not isinstance(config, dict):
        raise ValueError("Expected-grid config must be a JSON object.")
    axes = []
    for key in ("speeds_kmh", "angles_deg"):
        values = config.get(key)
        if not isinstance(values, list) or not values:
            raise ValueError(f"Expected-grid config needs a nonempty {key} list.")
        axis = [number(value, key, positive=True) for value in values]
        if len(set(axis)) != len(axis):
            raise ValueError(f"Expected-grid config has duplicate {key} values.")
        axes.append(sorted(axis))
    models_dir = project_path(models_dir)
    models = sorted(path.stem for path in models_dir.iterdir()
                    if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS)
    if not models:
        raise ValueError(f"No supported models found in {models_dir}.")
    if len(models) != len(set(models)):
        raise ValueError(f"Duplicate model stems in {models_dir}.")
    return set(product(models, *axes))


def inspect_dataset(dataset_dir, expected_grid=None, models_dir="assets/models", require_manifest=False):
    """Inspect ``dataset_dir`` and return the report dict (``valid`` means no critical issue)."""
    issues = []
    warnings = []
    manifest = None
    try:
        manifest = read_manifest(dataset_dir, require_manifest)
        if manifest is None:
            warnings.append("Missing generation_manifest.json; provenance was not checked.")
    except (OSError, ValueError, TypeError) as exc:
        issues.append(f"Could not read generation_manifest.json: {exc}")
    try:
        rows = read_metadata(dataset_dir)
        if not rows:
            issues.append("metadata.csv has zero metadata rows")
    except (OSError, ValueError, TypeError, csv.Error) as exc:
        issues.append(f"Could not read metadata.csv: {exc}")
        rows = []

    metadata_paths = {row["relative_pass_path"] for row in rows}
    disk_paths = {
        path.relative_to(dataset_dir).as_posix()
        for path in dataset_dir.glob("*/*")
        if path.is_dir() and (
            path.name.startswith("speed_") or (path / "ground_truth.json").is_file()
            or any(path.glob("frame_*.png"))
        )
    }
    orphan_passes = sorted(disk_paths - metadata_paths)
    for path in orphan_passes:
        issues.append(f"Pass folder has no metadata row: {path}")

    incomplete = {}
    invisible = []
    coverage = Counter()
    combinations = {}
    for row in rows:
        path = row["relative_pass_path"]
        pass_issues, _ = inspect_pass(dataset_dir, row, manifest)
        if pass_issues:
            incomplete[path] = pass_issues
            issues.extend(f"{path}: {issue}" for issue in pass_issues)
        if row["fully_visible"] == "false":
            invisible.append(path)
            issues.append(f"fully_visible=false: {path}")
        speed, angle = float(row["speed_kmh"]), float(row["camera_angle_deg"])
        combination = (row["model_name"], speed, angle)
        if combination in combinations:
            issues.append(f"Duplicate model/speed/angle: {path} and {combinations[combination]}")
        combinations[combination] = path
        coverage[speed, angle] += 1

    expected = set()
    missing = []
    unexpected = []
    expected_incomplete = []
    if expected_grid is not None:
        try:
            expected = read_expected_grid(expected_grid, models_dir)
            for model, speed, angle in sorted(expected - combinations.keys()):
                item = {"model_name": model, "speed_kmh": speed, "camera_angle_deg": angle}
                missing.append(item)
                issues.append(f"Missing expected pass: {model}, speed={speed:g}, angle={angle:g}")
            for combination in sorted(combinations.keys() - expected):
                path = combinations[combination]
                unexpected.append(path)
                issues.append(f"Pass outside expected grid: {path}")
            expected_incomplete = sorted(
                combinations[key] for key in expected & combinations.keys()
                if combinations[key] in incomplete
            )
        except (OSError, ValueError, TypeError) as exc:
            issues.append(f"Could not read expected grid: {exc}")

    all_paths = metadata_paths | disk_paths
    model_counts = Counter(Path(path).parts[0] for path in all_paths)
    speeds = sorted({speed for speed, _ in coverage} | {speed for _, speed, _ in expected})
    angles = sorted({angle for _, angle in coverage} | {angle for _, _, angle in expected})
    return {
        "dataset_dir": str(dataset_dir),
        "total_models": len(model_counts),
        "total_passes": len(all_paths),
        "total_metadata_rows": len(rows),
        "total_frames": sum(
            1 for path in disk_paths for frame in (dataset_dir / path).glob("*.png")
            if frame.is_file()
        ),
        "per_model": dict(sorted(model_counts.items())),
        "coverage": {
            f"{speed:g}": {f"{angle:g}": coverage[speed, angle] for angle in angles}
            for speed in speeds
        },
        "expected_passes": len(expected) if expected_grid is not None else None,
        "missing_passes": missing,
        "incomplete_passes": incomplete,
        "incomplete_expected_passes": expected_incomplete,
        "unexpected_passes": unexpected,
        "orphan_passes": orphan_passes,
        "fully_visible_false": sorted(invisible),
        "warnings": warnings,
        "critical_issues": issues,
        "valid": not issues,
    }


def print_report(report):
    print("Dataset Inspection Report")
    print(f"Dataset directory: {report['dataset_dir']}")
    print(f"Models: {report['total_models']}; passes: {report['total_passes']}; frames: {report['total_frames']}")
    print("\nPasses per model")
    for model, count in report["per_model"].items():
        print(f"{model}: {count}")
    print("\nSpeed x angle coverage (metadata pass counts)")
    coverage = report["coverage"]
    if coverage:
        angles = next(iter(coverage.values()))
        print("km/h \\ deg " + " ".join(f"{angle:>6}" for angle in angles))
        for speed, counts in coverage.items():
            print(f"{speed:>10} " + " ".join(f"{count:>6}" for count in counts.values()))
    else:
        print("None")
    if report["expected_passes"] is None:
        print("\nExpected grid: not checked (supply --expected-grid)")
    else:
        print(f"\nExpected passes: {report['expected_passes']}; missing: {len(report['missing_passes'])}; "
              f"incomplete: {len(report['incomplete_expected_passes'])}")
    print(f"Incomplete passes: {len(report['incomplete_passes'])}")
    print(f"Passes with fully_visible=false: {len(report['fully_visible_false'])}")
    if report["warnings"]:
        print("\nWarnings")
        for warning in report["warnings"]:
            print(f"- {warning}")
    print("\nCritical Issues")
    for issue in report["critical_issues"]:
        print(f"- {issue}")
    if not report["critical_issues"]:
        print("None")
    print("\nResult: " + ("VALID" if report["valid"] else "INVALID"))


def main():
    args = parse_args()
    try:
        dataset_dir = project_path(args.dataset_dir)
        output = project_path(args.json_out) if args.json_out else None
        if output is not None and output.is_relative_to(dataset_dir):
            raise ValueError("--json-out must be outside the dataset directory.")
        report = inspect_dataset(
            dataset_dir,
            project_path(args.expected_grid) if args.expected_grid else None,
            project_path(args.models_dir),
            args.require_manifest,
        )
        print_report(report)
        if output is not None:
            output.parent.mkdir(parents=True, exist_ok=True)
            save_json(output, report)
    except (OSError, ValueError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
