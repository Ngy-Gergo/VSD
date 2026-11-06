"""Generate Hungarian regression figures from saved dataset and run artifacts."""

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.dataset_tools.dataset_common import frame_count, project_path, relative_pass_path


METRICS_REQUIRED_COLUMNS = ("epoch", "train_loss", "val_loss", "val_mae_kmh")
PASS_REQUIRED_COLUMNS = (
    "relative_pass_path", "model_name", "speed_kmh", "camera_angle_deg",
)
PREDICTIONS_REQUIRED_COLUMNS = (
    *PASS_REQUIRED_COLUMNS, "predicted_kmh", "error_kmh",
)
SPLIT_LABELS = {"train": "Tanítóhalmaz", "val": "Validációs halmaz", "test": "Teszthalmaz"}
SPLIT_COLORS = {
    "train": "#4c78a8", "val": "#f2a541", "test": "#59a14f", "unassigned": "#bab0ac",
}
MODEL_COLORS = {
    "resnet18_gru": "#4c78a8", "r2plus1d_18": "#f28e2b", "flow_cnn": "#59a14f",
    "single_frame:first": "#8c6bb1", "single_frame:middle": "#b07aa1",
    "single_frame:last": "#79706e",
}
MODEL_LABELS = {
    "resnet18_gru": "ResNet-18 + GRU", "r2plus1d_18": "R(2+1)D-18",
    "flow_cnn": "Optikai áramlás + CNN",
}
FRAME_LABELS = {"first": "első", "middle": "középső", "last": "utolsó"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Generate static PNG plots for speed regression.")
    parser.add_argument("--runs-root", type=Path, default=Path("training_runs"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("generated_dataset"))
    parser.add_argument("--splits-dir", type=Path, default=Path("splits"))
    parser.add_argument("--output-dir", type=Path, default=Path("training_runs") / "figures")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--runs", type=Path, nargs="+", help="Run paths or folder names under --runs-root.")
    return parser.parse_args(argv)


def report_skip(description, reason):
    print(f"Skipping {description}: {reason}", file=sys.stderr)


def read_optional(description, reader, *args):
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


def read_json(path):
    with path.open("r", encoding="utf-8-sig") as stream:
        return json.load(stream)


def read_json_object(path):
    data = read_json(path)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in: {path}")
    return data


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


def read_metrics(run_dir):
    path = run_dir / "metrics.csv"
    rows, fieldnames = read_csv_dicts(path)
    validate_required_columns(fieldnames, METRICS_REQUIRED_COLUMNS, path)
    if not rows:
        raise ValueError(f"Required file has no metric rows: {path}")
    metrics = []
    seen = set()
    for index, row in enumerate(rows, start=2):
        values = {key: float_value(row, key, path, index) for key in METRICS_REQUIRED_COLUMNS}
        epoch = values["epoch"]
        if not epoch.is_integer() or epoch < 1 or epoch in seen or values["val_mae_kmh"] < 0:
            raise ValueError(f"Invalid/duplicate epoch or negative MAE in {path} row {index}")
        seen.add(epoch)
        values["epoch"] = int(epoch)
        metrics.append(values)
    return sorted(metrics, key=lambda row: row["epoch"])


def read_pass_rows(path, dataset_dir, predictions=False):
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
        if not row["model_name"] or Path(passage).parts[0] != row["model_name"]:
            raise ValueError(f"Invalid car model/path in {path} row {index}")
        for key in ("speed_kmh", "camera_angle_deg"):
            row[key] = float_value(row, key, path, index)
        if row["speed_kmh"] <= 0 or not 0 < row["camera_angle_deg"] <= 90:
            raise ValueError(f"Invalid speed/camera angle in {path} row {index}")
        if predictions:
            for key in ("predicted_kmh", "error_kmh"):
                row[key] = float_value(row, key, path, index)
            if not math.isclose(row["predicted_kmh"] - row["speed_kmh"], row["error_kmh"],
                                rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError(f"Inconsistent error_kmh in {path} row {index}")
    if predictions and not rows:
        raise ValueError(f"Required file has no predictions: {path}")
    return rows


def read_split_assignments(splits_dir, dataset_dir, metadata):
    require(metadata, "metadata.csv")
    by_path = {row["relative_pass_path"]: row for row in metadata}
    assignments = {}
    for split in SPLIT_LABELS:
        path = splits_dir / f"{split}.csv"
        for row in read_pass_rows(path, dataset_dir):
            passage = row["relative_pass_path"]
            if passage in assignments:
                raise ValueError(f"Pass belongs to multiple splits: {passage}")
            if passage not in by_path:
                raise ValueError(f"{path} contains a pass absent from metadata.csv: {passage}")
            if any(row[key] != by_path[passage][key] for key in PASS_REQUIRED_COLUMNS):
                raise ValueError(f"{path} disagrees with metadata.csv: {passage}")
            assignments[passage] = split
    return assignments


def read_comparisons(runs_root, split):
    paths = sorted(path for path in (
        set(runs_root.glob(f"model_comparison_{split}_*.json")) |
        {runs_root / f"model_comparison_{split}.json"}
    ) if path.is_file())
    records = defaultdict(list)
    for path in paths:
        # compare_models appends the full fingerprint when sample sets differ.
        data = read_optional(str(path), read_json, path)
        if data is None:
            continue
        if not isinstance(data, list):
            report_skip(str(path), "expected a list of comparison records")
            continue
        for row in data:
            try:
                if (not isinstance(row, dict) or not isinstance(row.get("run_dir"), str)
                        or not row["run_dir"].strip()):
                    raise ValueError("comparison record needs run_dir")
                if row.get("split") != split:
                    raise ValueError(f"record is not for split={split}")
                key = project_path(row["run_dir"])
                if row not in records[key]:
                    records[key].append(row)
            except Exception as exc:
                report_skip(str(path), exc)
    return records


def discover_runs(args):
    root = project_path(args.runs_root)
    if args.runs:
        paths = [((root / path) if not path.is_absolute() and (root / path).is_dir()
                  else project_path(path)) for path in args.runs]
    else:
        if not root.is_dir():
            raise FileNotFoundError(f"Run root not found: {root}")
        names = ("metrics.csv", "training_config.json", f"evaluation_{args.split}.json",
                 f"predictions_{args.split}.csv")
        paths = [path for path in root.iterdir() if path.is_dir() and
                 any((path / name).is_file() for name in names)]
    return sorted({path.resolve() for path in paths}, key=lambda path: str(path).casefold())


def sanitize_filename_part(value):
    sanitized = re.sub(r"[^A-Za-z0-9_.-]", "_", str(value).strip())
    return sanitized.strip("._") or "run"


def comparison_for_run(summaries, evaluation, run_dir):
    keys = ("split", "sample_fingerprint", "sample_fingerprint_version", "checkpoint_sha256",
            "checkpoint_epoch", "model_name", "frame_selection", "count", "mae_kmh", "rmse_kmh",
            "train_mean_speed_kmh", "mean_baseline_mae_kmh")
    if evaluation is not None:
        matching = [row for row in summaries
                    if all(row.get(key) == evaluation.get(key) for key in keys)]
        if summaries and not matching:
            report_skip(f"comparison record for {run_dir}", "does not match the current evaluation")
    else:
        matching = summaries
    if not matching:
        return None
    if any(any(row.get(key) != matching[0].get(key) for key in keys) for row in matching[1:]):
        report_skip(f"comparison record for {run_dir}", "multiple evaluations; cannot select a checkpoint")
        return None
    return matching[0]


def load_run(run_dir, comparisons, split, dataset_dir):
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run folder not found: {run_dir}")
    config = read_optional(str(run_dir / "training_config.json"), read_json_object,
                           run_dir / "training_config.json") or {}
    evaluation_path = run_dir / f"evaluation_{split}.json"
    evaluation = (read_optional(str(evaluation_path), read_json_object, evaluation_path)
                  if evaluation_path.exists() else None)
    comparison = comparison_for_run(comparisons.get(run_dir, []), evaluation, run_dir)
    evaluation_name = f"evaluation_{split}.json"
    if evaluation is None and comparison is not None:
        evaluation_name = Path(comparison.get("evaluation_json", evaluation_name)).name
        if not re.fullmatch(rf"evaluation_{split}(?:_.+)?\.json", evaluation_name):
            raise ValueError(f"Invalid evaluation_json name: {evaluation_name}")
    suffix = evaluation_name[len("evaluation_"):-len(".json")]
    predictions_path = run_dir / f"predictions_{suffix}.csv"
    evaluation = evaluation if evaluation is not None else comparison
    identity = evaluation or {}
    model_name = str(identity.get("model_name") or config.get("model") or
                     config.get("model_name") or run_dir.name)
    selection = str(identity.get("frame_selection") or config.get("frame_selection") or "unknown")
    model_key = f"single_frame:{selection}" if model_name == "single_frame" else model_name
    digest = hashlib.sha256(str(run_dir).encode("utf-8")).hexdigest()[:10]
    return {
        "run_dir": run_dir, "model_name": model_name, "model_key": model_key,
        "is_control": model_name == "single_frame", "frame_selection": selection,
        "safe_run_name": f"{sanitize_filename_part(run_dir.name)}_{digest}",
        "training_config": config, "evaluation": evaluation, "comparison": comparison,
        "dataset_dir": dataset_dir,
        "metrics": read_optional(str(run_dir / "metrics.csv"), read_metrics, run_dir),
        "predictions": read_optional(str(predictions_path), read_pass_rows,
                                     predictions_path, dataset_dir, True),
    }


def set_run_styles(runs):
    counts = Counter(run["model_key"] for run in runs)
    for run in runs:
        key = run["model_key"]
        # Unknown model names also keep a stable color across subsets/invocations.
        digest = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)
        run["color"] = MODEL_COLORS.get(key, plt.get_cmap("tab20")(digest % 20))
        if run["is_control"]:
            frame = FRAME_LABELS.get(run["frame_selection"], "ismeretlen")
            label = f"Egy képkocka – {frame} (kontroll)"
        else:
            label = MODEL_LABELS.get(run["model_name"], run["model_name"])
        if counts[key] > 1:
            label += f" [{run['run_dir'].name}]"
        run["label"] = label


def group_comparable_runs(runs, split):
    groups = defaultdict(list)
    for run in runs:
        evaluation = run["evaluation"]
        if evaluation is None or evaluation.get("split") != split:
            report_skip(f"comparisons for {run['run_dir']}", f"missing evaluation for split={split}")
            continue
        fingerprint = evaluation.get("sample_fingerprint")
        version = evaluation.get("sample_fingerprint_version")
        if (not isinstance(fingerprint, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", fingerprint)
                or type(version) is not int or version < 1):
            report_skip(f"comparisons for {run['run_dir']}", "missing/unsupported sample fingerprint")
            continue
        groups[version, fingerprint].append(run)
    if len(groups) > 1:
        print("Sample fingerprints or versions differ; generating separate figures for each sample set.")
    order = {key: index for index, key in enumerate(MODEL_COLORS)}
    return {key: sorted(values, key=lambda run: (run["is_control"],
                                                order.get(run["model_key"], len(order)),
                                                run["model_key"], str(run["run_dir"])))
            for key, values in sorted(groups.items())}


def save_figure(fig, path):
    try:
        fig.tight_layout()
        fig.savefig(path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)
    return path


def generate_figure(figures, caption, plotter, *args):
    try:
        path = plotter(*args)
        figures.append((path, caption))
    except Exception as exc:
        report_skip(caption, exc)
    finally:
        # A failed plot may have raised before reaching save_figure.
        plt.close("all")


def plot_dataset_overview(metadata, assignments, output_dir):
    rows = require(metadata, "metadata.csv")
    require(assignments, "split CSV files")
    if not rows:
        raise ValueError("metadata.csv contains no passes")
    columns = (("model_name", "Autómodell"), ("speed_kmh", "Sebesség (km/h)"),
               ("camera_angle_deg", "Kameraszög (°)"))
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
    split_labels = {**SPLIT_LABELS, "unassigned": "Nem besorolt"}
    for ax, (key, xlabel) in zip(axes, columns):
        labels = sorted({row[key] for row in rows})
        counts = Counter((row[key], assignments.get(row["relative_pass_path"], "unassigned"))
                         for row in rows)
        bottom = [0] * len(labels)
        for split, split_label in split_labels.items():
            values = [counts[label, split] for label in labels]
            if not any(values):
                continue
            ax.bar(range(len(labels)), values, bottom=bottom,
                   color=SPLIT_COLORS[split], label=split_label)
            bottom = [left + right for left, right in zip(bottom, values)]
        ticks = [f"{label:g}" if isinstance(label, (int, float)) else label for label in labels]
        ax.set_xticks(range(len(labels)), ticks, rotation=40 if key == "model_name" else 0,
                      ha="right" if key == "model_name" else "center")
        ax.set_title(f"Áthaladások – {xlabel.lower()}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Áthaladások száma (db)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Az adathalmaz összetétele felosztásonként")
    return save_figure(fig, output_dir / "dataset_overview.png")


def plot_example_frames(metadata, dataset_dir, angle, output_dir):
    rows = require(metadata, "metadata.csv")
    candidates = sorted((row for row in rows if row["camera_angle_deg"] == angle),
                        key=lambda row: (-row["speed_kmh"], row["model_name"], row["relative_pass_path"]))
    if not candidates:
        raise ValueError(f"No pass at camera angle {angle} degrees")
    images = None
    selected = None
    for row in candidates:
        try:
            indices = (0, frame_count(row.get("frames_per_pass")) - 1)
            images = [plt.imread(dataset_dir / row["relative_pass_path"] / f"frame_{index:04d}.png")
                      for index in indices]
            selected = row
            break
        except Exception as exc:
            report_skip(f"example pass {row['relative_pass_path']}", exc)
    if selected is None:
        raise ValueError(f"No readable first/last frame pair at {angle} degrees")
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.8))
    for ax, image, index in zip(axes, images, indices):
        ax.imshow(image)
        ax.set_title(f"{index}. képkocka")
        ax.set_axis_off()
    fig.suptitle(f"Példaáthaladás – {angle}°, {selected['speed_kmh']:g} km/h\n"
                 f"Autómodell: {selected['model_name']}")
    return save_figure(fig, output_dir / f"dataset_example_angle_{angle:03g}.png")


def plot_training_curves(run, output_dir):
    metrics = require(run["metrics"], "metrics.csv")
    epochs = [row["epoch"] for row in metrics]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].plot(epochs, [row["train_loss"] for row in metrics], marker="o",
                 color=run["color"], label="Tanítási veszteség")
    axes[0].plot(epochs, [row["val_loss"] for row in metrics], marker="o", linestyle="--",
                 color=run["color"], alpha=0.65, label="Validációs veszteség")
    axes[0].set_title("Tanítási és validációs veszteség")
    axes[0].set_ylabel("Veszteség (normalizált)")
    axes[0].legend()
    axes[1].plot(epochs, [row["val_mae_kmh"] for row in metrics], marker="o",
                 color=run["color"], label="Validációs MAE")
    axes[1].set_title("Validációs átlagos abszolút hiba")
    axes[1].set_ylabel("MAE (km/h)")
    axes[1].set_ylim(bottom=0)
    for ax in axes:
        lower, upper = ax.get_ylim()
        ax.set_ylim(top=upper + (upper - lower) * 0.1)
        ax.set_xlabel("Tanítási korszak")
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"Tanítási görbék – {run['label']}")
    return save_figure(fig, output_dir / f"run_{run['safe_run_name']}_training_curves.png")


def run_predictions(run, split):
    predictions = require(run["predictions"], f"predictions_{split}.csv")
    evaluation = require(run["evaluation"], f"evaluation_{split}.json for prediction validation")
    if evaluation.get("split") != split:
        raise ValueError(f"Evaluation is not for split={split}")
    if evaluation.get("count") != len(predictions):
        raise ValueError("Prediction count disagrees with evaluation")
    split_csv = evaluation.get("split_csv")
    if not isinstance(split_csv, str) or not split_csv.strip():
        raise ValueError("Evaluation has no split_csv; cannot validate prediction sample identities")
    expected = {row["relative_pass_path"]: row for row in
                read_pass_rows(project_path(split_csv), run["dataset_dir"])}
    expected_paths = set(expected)
    actual = {row["relative_pass_path"] for row in predictions}
    if actual != expected_paths:
        raise ValueError("Prediction sample identities (relative_pass_path set) disagree with "
                         f"evaluation split CSV {split_csv}: "
                         f"{len(expected_paths - actual)} missing, {len(actual - expected_paths)} unexpected")
    for row in predictions:
        passage = row["relative_pass_path"]
        if any(row[key] != expected[passage][key] for key in PASS_REQUIRED_COLUMNS):
            raise ValueError(f"Prediction metadata disagrees with evaluation split CSV: {passage}")
    errors = [row["predicted_kmh"] - row["speed_kmh"] for row in predictions]
    metrics = {"mae_kmh": math.fsum(abs(error) for error in errors) / len(errors),
               "rmse_kmh": math.sqrt(math.fsum(error * error for error in errors) / len(errors))}
    for key, value in metrics.items():
        saved = nonnegative_metric(evaluation, key, f"evaluation_{split}.json")
        if not math.isclose(value, saved, rel_tol=0, abs_tol=1e-3):
            raise ValueError(f"Predictions {key}={value:.6f} disagrees with "
                             f"evaluation {key}={saved:.6f} (tolerance 0.001 km/h)")
    return predictions


def plot_predictions(run, split, output_dir):
    rows = run_predictions(run, split)
    fig, ax = plt.subplots(figsize=(7, 6))
    angles = sorted({row["camera_angle_deg"] for row in rows})
    angle_norm = Normalize(vmin=angles[0], vmax=angles[-1])
    for angle in angles:
        selected = [row for row in rows if row["camera_angle_deg"] == angle]
        ax.scatter([row["speed_kmh"] for row in selected],
                   [row["predicted_kmh"] for row in selected], alpha=0.7, s=25,
                   color=plt.get_cmap("viridis")(angle_norm(angle)), label=f"{angle:g}°")
    values = [row[key] for row in rows for key in ("speed_kmh", "predicted_kmh")]
    margin = max((max(values) - min(values)) * 0.05, 1)
    limits = (min(values) - margin, max(values) + margin)
    ax.plot(limits, limits, color="black", linestyle="--", linewidth=1, label="Ideális becslés (y = x)")
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"Becsült és valós sebesség – {SPLIT_LABELS[split].lower()}\n{run['label']}")
    ax.set_xlabel("Valós sebesség (km/h)")
    ax.set_ylabel("Becsült sebesség (km/h)")
    ax.grid(True, alpha=0.3)
    ax.legend(title="Kameraszög", fontsize=8)
    return save_figure(fig, output_dir / f"run_{run['safe_run_name']}_predicted_vs_true_{split}.png")


def plot_error_distribution(run, split, output_dir):
    rows = run_predictions(run, split)
    fig, ax = plt.subplots(figsize=(8, 5))
    bins = min(30, max(1, math.ceil(math.sqrt(len(rows)))))
    ax.hist([row["error_kmh"] for row in rows], bins=bins, color=run["color"],
            edgecolor="white", alpha=0.9)
    ax.axvline(0, color="black", linestyle="--", linewidth=1, label="Hibamentes becslés")
    ax.set_title(f"A becslési hiba eloszlása – {SPLIT_LABELS[split].lower()}\n{run['label']}")
    ax.set_xlabel("Becslési hiba: becsült − valós sebesség (km/h)")
    ax.set_ylabel("Áthaladások száma (db)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    return save_figure(fig, output_dir / f"run_{run['safe_run_name']}_error_distribution_{split}.png")


def nonnegative_metric(row, key, source):
    value = float_value(row, key, source)
    if value < 0:
        raise ValueError(f"Negative {key} in {source}")
    return value


def baseline_metrics(run, split):
    evaluation = require(run["evaluation"], f"evaluation_{split}.json")
    mean = float_value(evaluation, "train_mean_speed_kmh", run["run_dir"])
    rows = run_predictions(run, split)
    errors = [mean - row["speed_kmh"] for row in rows]
    return {"mean": mean, "mae_kmh": sum(abs(error) for error in errors) / len(errors),
            "rmse_kmh": math.sqrt(sum(error * error for error in errors) / len(errors))}


def comparison_title(title, split, fingerprint):
    return f"{title} – {SPLIT_LABELS[split].lower()}\nMintaazonosító: {fingerprint[:12]}"


def plot_model_comparison(runs, split, fingerprint, output_path):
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
    fig, axes = plt.subplots(1, 2, figsize=(max(11, len(selected) * 2.4), 6))
    # A gap, background and hatching keep the single-frame controls distinct.
    positions = []
    boundary = None
    for index, (run, _, _) in enumerate(selected):
        if run["is_control"] and index and not selected[index - 1][0]["is_control"]:
            boundary = index - 0.5
        positions.append(index + (0.7 if boundary is not None else 0))
    for ax, metric, title in zip(axes, ("mae_kmh", "rmse_kmh"),
                                  ("Átlagos abszolút hiba (MAE)", "Négyzetes középhiba gyöke (RMSE)")):
        for position, (run, metrics, _) in zip(positions, selected):
            bars = ax.bar(position, metrics[metric], width=0.7, color=run["color"],
                          hatch="///" if run["is_control"] else None,
                          edgecolor="#333333" if run["is_control"] else "white")
            ax.annotate(f"{metrics[metric]:.2f}", (position, bars[0].get_height()),
                        xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8)
        baselines = {}
        for run, _, baseline in selected:
            baselines.setdefault((baseline["mean"], baseline[metric]), []).append(run)
        for (mean, value), owners in baselines.items():
            label = f"Tanítóátlag-alapmodell ({mean:g} km/h): {value:.2f} km/h"
            if len(baselines) > 1:
                label += f" – {', '.join(run['label'] for run in owners)}"
            ax.axhline(value, color="black" if len(baselines) == 1 else owners[0]["color"],
                       linestyle="--", linewidth=1.3, label=label)
        if boundary is not None:
            ax.axvspan(boundary + 0.35, positions[-1] + 0.5, color="#eeeeee", zorder=0)
        ax.set_title(title)
        ax.set_xlabel("Modell / tanítási futás (a sraffozott oszlopok kontrollok)")
        ax.set_ylabel("Hiba (km/h)")
        ax.set_xticks(positions, [run["label"] for run, _, _ in selected], rotation=30, ha="right")
        ax.set_ylim(bottom=0)
        ax.margins(y=0.15)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(comparison_title("Modellek összehasonlítása", split, fingerprint))
    return save_figure(fig, output_path)


def grouped_values(runs, key, numeric, split):
    column = {"mae_per_camera_angle": "camera_angle_deg", "mae_per_speed": "speed_kmh",
              "mae_per_model_name": "model_name"}[key]
    selected = []
    for run in runs:
        try:
            rows = run_predictions(run, split)
            evaluation = require(run["evaluation"], "evaluation JSON")
            values = evaluation.get(key)
            if not isinstance(values, dict) or not values:
                raise ValueError(f"Missing or empty {key}")
            saved = {}
            for label in values:
                x = float_value({"label": label}, "label", key) if numeric else str(label)
                if x in saved:
                    raise ValueError(f"Duplicate numeric group in {key}: {label}")
                saved[x] = nonnegative_metric(values, label, key)
            errors = defaultdict(list)
            for row in rows:
                # Match the numeric group labels saved by evaluate.grouped_mae.
                label = float(f"{row[column]:g}") if numeric else str(row[column])
                errors[label].append(abs(row["predicted_kmh"] - row["speed_kmh"]))
            points = {label: math.fsum(group) / len(group) for label, group in errors.items()}
            if points.keys() != saved.keys():
                raise ValueError(f"Prediction groups disagree with evaluation {key}")
            for label, value in points.items():
                if not math.isclose(value, saved[label], rel_tol=0, abs_tol=1e-3):
                    raise ValueError(f"Predictions {key}[{label}]={value:.6f} disagrees with "
                                     f"evaluation {saved[label]:.6f} (tolerance 0.001 km/h)")
            selected.append((run, points))
        except Exception as exc:
            report_skip(f"{key} for {run['run_dir']}", exc)
    if not selected:
        raise ValueError(f"No valid {key} values")
    return selected


def plot_grouped_mae(runs, key, xlabel, split, fingerprint, output_path):
    selected = grouped_values(runs, key, numeric=True, split=split)
    labels = sorted({label for _, points in selected for label in points})
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for run, points in selected:
        ax.plot(labels, [points.get(label, math.nan) for label in labels], marker="o",
                color=run["color"], linestyle="--" if run["is_control"] else "-",
                label=run["label"])
    title = "MAE a kameraszög függvényében" if key == "mae_per_camera_angle" else "MAE a sebesség függvényében"
    ax.set_title(comparison_title(title, split, fingerprint))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Átlagos abszolút hiba (MAE, km/h)")
    ax.set_xticks(labels)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    return save_figure(fig, output_path)


def plot_car_model_mae(runs, split, fingerprint, output_path):
    selected = grouped_values(runs, "mae_per_model_name", numeric=False, split=split)
    labels = sorted({label for _, points in selected for label in points})
    width = 0.8 / len(selected)
    fig, ax = plt.subplots(figsize=(max(10, len(labels) * len(selected) * 0.35), 6))
    for index, (run, points) in enumerate(selected):
        offset = (index - (len(selected) - 1) / 2) * width
        # Missing groups remain gaps instead of implying a zero error.
        positions = [(position + offset, points[label]) for position, label in enumerate(labels)
                     if label in points]
        ax.bar([position for position, _ in positions], [value for _, value in positions],
               width=width, color=run["color"], hatch="///" if run["is_control"] else None,
               edgecolor="#333333" if run["is_control"] else "white", label=run["label"])
    ax.set_title(comparison_title("MAE autómodellenként", split, fingerprint))
    ax.set_xlabel("Autómodell")
    ax.set_ylabel("Átlagos abszolút hiba (MAE, km/h)")
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0)
    return save_figure(fig, output_path)


def write_index(output_dir, figures):
    lines = ["# Sebességbecslési ábrák", ""]
    if not figures:
        lines.extend(["Nem készült ábra; a kihagyások okai a parancs kimenetében olvashatók.", ""])
    for path, caption in figures:
        lines.extend([f"- [{path.name}]({path.name}): {caption}", ""])
    path = output_dir / "index.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def print_summary(output_dir, figures):
    print("Plot generation complete.")
    print(f"Output directory: {output_dir}")
    print(f"Figures created: {len(figures)}")
    for path, _ in figures:
        print(f"- {path}")


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    output_dir = project_path(args.output_dir)
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        report_skip("all figures", exc)
        return 1
    dataset_dir = project_path(args.dataset_dir)
    metadata = read_optional("dataset metadata", read_pass_rows, dataset_dir / "metadata.csv", dataset_dir)
    assignments = read_optional("dataset split assignments", read_split_assignments,
                                project_path(args.splits_dir), dataset_dir, metadata)
    comparisons = read_optional("model comparison inputs", read_comparisons,
                               project_path(args.runs_root), args.split) or {}
    run_dirs = read_optional("run discovery", discover_runs, args) or []
    runs = []
    for run_dir in run_dirs:
        run = read_optional(str(run_dir), load_run, run_dir, comparisons, args.split, dataset_dir)
        if run is not None:
            runs.append(run)
    set_run_styles(runs)

    figures = []
    generate_figure(figures, "Áthaladások száma autómodell, sebesség és kameraszög szerint, "
                    "a tanító-, validációs és teszthalmaz színeivel.",
                    plot_dataset_overview, metadata, assignments, output_dir)
    angles = sorted({row["camera_angle_deg"] for row in metadata or []})
    example_angles = dict.fromkeys((angles[0], angles[len(angles) // 2], angles[-1])) if angles else []
    for angle in example_angles:
        generate_figure(figures, f"Példaáthaladás {angle:g}°-os kameraszögnél: az első és az utolsó képkocka; "
                        "a sebesség az ábra címében szerepel.",
                        plot_example_frames, metadata, dataset_dir, angle, output_dir)
    split_label = SPLIT_LABELS[args.split].lower()
    for run in runs:
        generate_figure(figures, f"{run['label']}: tanítási és validációs veszteség, valamint "
                        "validációs MAE tanítási korszakonként.", plot_training_curves, run, output_dir)
        generate_figure(figures, f"{run['label']}: becsült és valós sebesség a {split_label} mintáin, "
                        "kameraszög szerinti színezéssel és az ideális becslés egyenesével.",
                        plot_predictions, run, args.split, output_dir)
        generate_figure(figures, f"{run['label']}: a becsült és a valós sebesség különbségének "
                        f"eloszlása a {split_label} mintáin (km/h).",
                        plot_error_distribution, run, args.split, output_dir)

    groups = group_comparable_runs(runs, args.split)
    versions = {version for version, _ in groups}
    for (version, fingerprint), comparable in groups.items():
        suffix = f"_{fingerprint}" if len(groups) > 1 else ""
        if len(versions) > 1:
            suffix = f"_v{version}{suffix}"
        context = f"{split_label}, mintaazonosító (v{version}): {fingerprint}"
        generate_figure(figures, f"Modell-összehasonlítás ({context}): MAE és RMSE; a szaggatott "
                        "vonalak a tanítóátlag-alapmodellt, a sraffozott oszlopok a kontrollokat jelölik.",
                        plot_model_comparison, comparable, args.split, fingerprint,
                        output_dir / f"model_comparison_{args.split}{suffix}.png")
        for key, xlabel, stem, caption in (
            ("mae_per_camera_angle", "Kameraszög (°)", "mae_by_camera_angle", "MAE kameraszög szerint"),
            ("mae_per_speed", "Sebesség (km/h)", "mae_by_speed", "MAE valós sebesség szerint"),
        ):
            generate_figure(figures, f"{caption} modellenként ({context}); a kontrollok szaggatott vonallal.",
                            plot_grouped_mae, comparable, key, xlabel, args.split, fingerprint,
                            output_dir / f"{stem}_{args.split}{suffix}.png")
        generate_figure(figures, f"MAE autómodellenként, modellenként csoportosított oszlopokon "
                        f"({context}); a kontrollok sraffozással szerepelnek.",
                        plot_car_model_mae, comparable, args.split, fingerprint,
                        output_dir / f"mae_by_car_model_{args.split}{suffix}.png")
    if not groups:
        report_skip("all model comparison figures", "no comparable evaluated runs")
    index = read_optional("figure index", write_index, output_dir, figures)
    print_summary(output_dir, figures)
    if index is not None:
        print(f"Figure index: {index}")
    return 0 if index is not None else 1


if __name__ == "__main__":
    sys.exit(main())
