"""Split validated dataset passes into train/val/test by car model and publish the CSVs atomically."""

import argparse
import csv
import json
import os
import shutil
import sys
import uuid
from collections import Counter
from pathlib import Path

from src.common.files import project_path, read_json
from src.dataset.dataset_common import (
    OUTPUT_COLUMNS, frame_count, inspect_pass, read_manifest, read_metadata,
)


SPLITS = ("train", "val", "test")
SPLIT_FILES = (*(f"{name}.csv" for name in SPLITS), "split_summary.json")


def parse_args():
    parser = argparse.ArgumentParser(description="Create deterministic car-model dataset splits.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("generated_dataset"))
    parser.add_argument("--split-config", type=Path, default=Path("configs/split_config.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("splits"))
    parser.add_argument("--require-manifest", action="store_true")
    return parser.parse_args()


def _names_or_none(names):
    return ", ".join(sorted(names)) or "none"


def read_split_config(path, models):
    """Return ``({model: split}, sorted unused models)``; every metadata model must appear once."""
    config = read_json(path)
    if not isinstance(config, dict):
        raise ValueError("Split config must be a JSON object with train, val, test and optional unused.")
    unexpected = set(config) - {*SPLITS, "unused"}
    missing_keys = set(SPLITS) - set(config)
    if unexpected or missing_keys:
        raise ValueError(
            f"Split config keys must be train, val, test and optional unused; "
            f"got unexpected: {_names_or_none(unexpected)}; "
            f"missing: {_names_or_none(missing_keys)}."
        )
    assignments = {}
    unused = set()
    for split_name in (*SPLITS, "unused"):
        names = config.get(split_name, [])
        if not isinstance(names, list) or not all(isinstance(name, str) and name for name in names):
            raise ValueError(f"{split_name} must be a list of model names.")
        for name in names:
            if name in assignments or name in unused:
                raise ValueError(f"Model {name!r} appears more than once in the split config.")
            if split_name == "unused":
                unused.add(name)
            else:
                assignments[name] = split_name
    configured = set(assignments) | unused
    unknown = configured - models
    missing = models - configured
    if unknown or missing:
        raise ValueError(
            f"Split config model mismatch. Unknown models (absent from metadata): "
            f"{_names_or_none(unknown)}; "
            f"missing models (unassigned): {_names_or_none(missing)}."
        )
    return assignments, sorted(unused)


def make_model_split(dataset_dir, rows, assignments, require_manifest=False, unused=()):
    """Validate every pass and group the usable ones by split; return ``(split_rows, skipped)``."""
    manifest = read_manifest(dataset_dir, require_manifest)
    if manifest is None:
        print("Warning: missing generation_manifest.json; provenance was not checked.", file=sys.stderr)
    split_rows = {name: [] for name in SPLITS}
    skipped = 0
    for row in rows:
        issues, _ = inspect_pass(dataset_dir, row, manifest)
        if issues:
            raise ValueError(row["relative_pass_path"] + ": " + "; ".join(issues))
        # Unused models are validated like every other pass but never split or counted.
        if row["model_name"] in unused:
            continue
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


def _count_by_number(rows, key):
    """Count rows per value of ``key``, ordered numerically (labels keep their CSV text)."""
    return dict(sorted(Counter(row[key] for row in rows).items(), key=lambda item: float(item[0])))


def _write_split_files(output_dir, split_rows, assignments, skipped, unused_models=()):
    """Create the split CSVs and split_summary.json in ``output_dir``; files must be new."""
    summary = {"skipped_fully_visible_false": skipped, "unused_models": sorted(unused_models), "splits": {}}
    for name, rows in split_rows.items():
        with (output_dir / f"{name}.csv").open("x", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=OUTPUT_COLUMNS)
            writer.writeheader()
            writer.writerows({key: row[key] for key in OUTPUT_COLUMNS} for row in rows)
        model_counts = Counter({model: 0 for model, split in assignments.items() if split == name})
        model_counts.update(row["model_name"] for row in rows)
        summary["splits"][name] = {
            "passes": len(rows),
            "frames": sum(frame_count(row["frames_per_pass"]) for row in rows),
            "per_model": dict(sorted(model_counts.items())),
            "per_speed": _count_by_number(rows, "speed_kmh"),
            "per_angle": _count_by_number(rows, "camera_angle_deg"),
        }
    with (output_dir / "split_summary.json").open("x", encoding="utf-8") as json_file:
        json.dump(summary, json_file, indent=2)
        json_file.write("\n")
    return summary


def _roll_back(output_dir, backup_dir, published):
    """Restore (or remove) the published files; return the errors that prevented it."""
    errors = []
    for filename in reversed(published):
        backup = backup_dir / filename
        target = output_dir / filename
        try:
            if backup.exists():
                os.replace(backup, target)
            else:
                target.unlink()
        except OSError as exc:
            errors.append(f"{filename}: {exc}")
    return errors


def write_splits(output_dir, split_rows, assignments, skipped, unused_models=()):
    """Publish the split files as one set: either all are replaced or none change."""
    output_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = output_dir / f".split-{uuid.uuid4().hex}"
    # Normal directory creation preserves inherited Windows ACLs for staged files.
    staging_dir.mkdir()
    keep_backups = False
    try:
        summary = _write_split_files(staging_dir, split_rows, assignments, skipped, unused_models)
        backup_dir = staging_dir / "backup"
        backup_dir.mkdir()
        # Complete all writes and backups before publishing any file.
        for filename in SPLIT_FILES:
            target = output_dir / filename
            if target.exists():
                backup = backup_dir / filename
                with target.open("rb") as source, backup.open("xb") as destination:
                    shutil.copyfileobj(source, destination)
                shutil.copystat(target, backup)
        published = []
        try:
            for filename in SPLIT_FILES:
                os.replace(staging_dir / filename, output_dir / filename)
                published.append(filename)
        except BaseException as exc:
            # Roll back the whole set, including files absent before this run.
            keep_backups = True
            rollback_errors = _roll_back(output_dir, backup_dir, published)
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
        models = {row["model_name"] for row in rows}
        assignments, unused = read_split_config(project_path(args.split_config), models)
        split_rows, skipped = make_model_split(dataset_dir, rows, assignments, args.require_manifest, unused)
        output_dir = project_path(args.output_dir)
        summary = write_splits(output_dir, split_rows, assignments, skipped, unused)
    except (OSError, ValueError, TypeError, csv.Error) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print("Dataset split summary")
    for name, counts in summary["splits"].items():
        print(f"{name}: {counts['passes']} passes, {counts['frames']} frames, {len(counts['per_model'])} models")
    print(f"Skipped fully_visible=false: {skipped}")
    print(f"Unused models: {len(unused)}" + (f" ({', '.join(unused)})" if unused else ""))
    print(f"Splits written to: {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
