import argparse
import csv
import json
import os
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.dataset_tools.dataset_common import (
    OUTPUT_COLUMNS, frame_count, inspect_pass, project_path, read_manifest, read_metadata,
)


SPLITS = ("train", "val", "test")


def parse_args():
    parser = argparse.ArgumentParser(description="Create deterministic car-model dataset splits.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("generated_dataset"))
    parser.add_argument("--split-config", type=Path, default=Path("configs/split_config.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("splits"))
    parser.add_argument("--require-manifest", action="store_true")
    return parser.parse_args()


def read_split_config(path, models):
    with path.open("r", encoding="utf-8") as json_file:
        config = json.load(json_file)
    if not isinstance(config, dict) or set(config) != set(SPLITS):
        raise ValueError("Split config must contain exactly train, val, and test.")
    assignments = {}
    for split_name in SPLITS:
        names = config[split_name]
        if not isinstance(names, list) or not all(isinstance(name, str) and name for name in names):
            raise ValueError(f"{split_name} must be a list of model names.")
        for name in names:
            if name in assignments:
                raise ValueError(f"Model {name!r} appears more than once in the split config.")
            assignments[name] = split_name
    unknown = set(assignments) - models
    missing = models - set(assignments)
    if unknown or missing:
        raise ValueError(
            f"Split config model mismatch. Unknown models (absent from metadata): "
            f"{', '.join(sorted(unknown)) or 'none'}; "
            f"missing models (unassigned): {', '.join(sorted(missing)) or 'none'}."
        )
    return assignments


def make_model_split(dataset_dir, rows, assignments, require_manifest=False):
    manifest = read_manifest(dataset_dir, require_manifest)
    if manifest is None:
        print("Warning: missing generation_manifest.json; provenance was not checked.", file=sys.stderr)
    split_rows = {name: [] for name in SPLITS}
    skipped = 0
    for row in rows:
        issues, _ = inspect_pass(dataset_dir, row, manifest)
        if issues:
            raise ValueError(row["relative_pass_path"] + ": " + "; ".join(issues))
        if row["fully_visible"] == "false":
            print(f"Warning: skipping fully_visible=false: {row['relative_pass_path']}", file=sys.stderr)
            skipped += 1
            continue
        split_rows[assignments[row["model_name"]]].append(row)
    seen = set()
    for rows_for_split in split_rows.values():
        rows_for_split.sort(key=lambda row: (row["model_name"], row["relative_pass_path"]))
        paths = {row["relative_pass_path"] for row in rows_for_split}
        if seen & paths:
            raise ValueError("A pass appears in more than one split.")
        seen.update(paths)
    return split_rows, skipped


def _write_split_files(output_dir, split_rows, assignments, skipped):
    summary = {"skipped_fully_visible_false": skipped, "splits": {}}
    for name, rows in split_rows.items():
        with (output_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=OUTPUT_COLUMNS)
            writer.writeheader()
            writer.writerows({key: row[key] for key in OUTPUT_COLUMNS} for row in rows)
        model_counts = Counter({model: 0 for model, split in assignments.items() if split == name})
        model_counts.update(row["model_name"] for row in rows)
        summary["splits"][name] = {
            "passes": len(rows),
            "frames": sum(frame_count(row["frames_per_pass"]) for row in rows),
            "per_model": dict(sorted(model_counts.items())),
            "per_speed": dict(sorted(Counter(row["speed_kmh"] for row in rows).items(), key=lambda item: float(item[0]))),
            "per_angle": dict(sorted(Counter(row["camera_angle_deg"] for row in rows).items(), key=lambda item: float(item[0]))),
        }
    with (output_dir / "split_summary.json").open("w", encoding="utf-8") as json_file:
        json.dump(summary, json_file, indent=2)
        json_file.write("\n")
    return summary


def write_splits(output_dir, split_rows, assignments, skipped):
    output_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=".split-", dir=output_dir))
    keep_backups = False
    try:
        summary = _write_split_files(staging_dir, split_rows, assignments, skipped)
        filenames = [f"{name}.csv" for name in SPLITS] + ["split_summary.json"]
        backup_dir = staging_dir / "backup"
        backup_dir.mkdir()
        # Complete all writes and backups before publishing any file.
        for filename in filenames:
            target = output_dir / filename
            if target.exists():
                shutil.copy2(target, backup_dir / filename)
        published = []
        try:
            for filename in filenames:
                os.replace(staging_dir / filename, output_dir / filename)
                published.append(filename)
        except BaseException as exc:
            # Roll back the whole set, including files absent before this run.
            keep_backups = True
            rollback_errors = []
            for filename in reversed(published):
                backup = backup_dir / filename
                target = output_dir / filename
                try:
                    if backup.exists():
                        os.replace(backup, target)
                    else:
                        target.unlink()
                except OSError as rollback_exc:
                    rollback_errors.append(f"{filename}: {rollback_exc}")
            if rollback_errors:
                raise OSError(
                    f"Split rollback incomplete; backups kept at {backup_dir}: "
                    + "; ".join(rollback_errors)
                ) from exc
            keep_backups = False
            raise
    finally:
        if not keep_backups:
            shutil.rmtree(staging_dir, ignore_errors=True)
    return summary


def main():
    args = parse_args()
    try:
        dataset_dir = project_path(args.dataset_dir)
        rows = read_metadata(dataset_dir)
        assignments = read_split_config(project_path(args.split_config), {row["model_name"] for row in rows})
        split_rows, skipped = make_model_split(dataset_dir, rows, assignments, args.require_manifest)
        output_dir = project_path(args.output_dir)
        summary = write_splits(output_dir, split_rows, assignments, skipped)
    except (OSError, ValueError, TypeError, csv.Error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print("Dataset split summary")
    for name, counts in summary["splits"].items():
        print(f"{name}: {counts['passes']} passes, {counts['frames']} frames, {len(counts['per_model'])} models")
    print(f"Skipped fully_visible=false: {skipped}")
    print(f"Splits written to: {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
