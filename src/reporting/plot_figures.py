"""Draw and atomically save the individual Hungarian PNG figures."""

import math
import os
import uuid
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from src.common.files import check_output_path, is_path_alias
from src.dataset.dataset_common import frame_count
from src.reporting.plot_data import comparison_rows, grouped_values, run_predictions
from src.reporting.plot_inputs import report_skip, require
from src.reporting.plot_style import (
    SPLIT_COLORS, SPLIT_LABELS, bar_style, comparison_tick_label, comparison_title, split_title,
)


OVERVIEW_COLUMNS = (("model_name", "Autómodell"), ("speed_kmh", "Sebesség (km/h)"),
                    ("camera_angle_deg", "Kameraszög (°)"))
OVERVIEW_SPLIT_LABELS = {**SPLIT_LABELS, "unassigned": "Nem besorolt"}
COMPARISON_METRICS = (("mae_kmh", "Átlagos abszolút hiba (MAE)"),
                      ("rmse_kmh", "Négyzetes középhiba gyöke (RMSE)"))


def save_figure(fig, path):
    """Save through a private sibling file so an existing figure is replaced only when complete."""
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    created = False
    try:
        fig.tight_layout()
        check_output_path(path, path.parent)
        check_output_path(temporary, path.parent)
        with temporary.open("xb") as handle:
            created = True
            fig.savefig(handle, format=path.suffix.lstrip("."), dpi=150, bbox_inches="tight")
        check_output_path(path, path.parent)
        check_output_path(temporary, path.parent)
        os.replace(temporary, path)
    finally:
        if created and not is_path_alias(temporary):
            temporary.unlink(missing_ok=True)
        plt.close(fig)
    return path


def generate_figure(figures, caption, draw):
    """Call draw() now and record (its saved path, caption); a failure skips only this figure."""
    try:
        path = draw()
        figures.append((path, caption))
    except Exception as exc:
        report_skip(caption, exc)
    finally:
        # A failed plot may have raised before reaching save_figure.
        plt.close("all")


def values_of(rows, key):
    return [row[key] for row in rows]


def draw_split_counts(ax, rows, assignments, key):
    """Stacked pass counts per value of key, one bar segment per split; returns the values."""
    labels = sorted({row[key] for row in rows})
    counts = Counter((row[key], assignments.get(row["relative_pass_path"], "unassigned"))
                     for row in rows)
    bottom = [0] * len(labels)
    for split, split_label in OVERVIEW_SPLIT_LABELS.items():
        values = [counts[label, split] for label in labels]
        if not any(values):
            continue
        ax.bar(range(len(labels)), values, bottom=bottom,
               color=SPLIT_COLORS[split], label=split_label)
        bottom = [left + right for left, right in zip(bottom, values)]
    return labels


def plot_dataset_overview(metadata, assignments, output_path):
    rows = require(metadata, "metadata.csv")
    require(assignments, "split CSV files")
    if not rows:
        raise ValueError("metadata.csv contains no passes")
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
    for ax, (key, xlabel) in zip(axes, OVERVIEW_COLUMNS):
        labels = draw_split_counts(ax, rows, assignments, key)
        ticks = [f"{label:g}" if isinstance(label, (int, float)) else label for label in labels]
        is_model = key == "model_name"
        ax.set_xticks(range(len(labels)), ticks, rotation=40 if is_model else 0,
                      ha="right" if is_model else "center")
        ax.set_title(f"Áthaladások – {xlabel.lower()}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Áthaladások száma (db)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Az adathalmaz összetétele felosztásonként")
    return save_figure(fig, output_path)


def first_readable_frame_pair(candidates, dataset_dir):
    """(row, frame indices, images) of the first candidate whose first and last frames load."""
    for row in candidates:
        try:
            indices = (0, frame_count(row.get("frames_per_pass")) - 1)
            pass_dir = dataset_dir / row["relative_pass_path"]
            images = [plt.imread(pass_dir / f"frame_{index:04d}.png") for index in indices]
            return row, indices, images
        except Exception as exc:
            report_skip(f"example pass {row['relative_pass_path']}", exc)
    return None


def plot_example_frames(metadata, dataset_dir, angle, output_path):
    rows = require(metadata, "metadata.csv")
    # The fastest pass shows the largest displacement between the first and last frame.
    candidates = sorted((row for row in rows if row["camera_angle_deg"] == angle),
                        key=lambda row: (-row["speed_kmh"], row["model_name"],
                                         row["relative_pass_path"]))
    if not candidates:
        raise ValueError(f"No pass at camera angle {angle} degrees")
    found = first_readable_frame_pair(candidates, dataset_dir)
    if found is None:
        raise ValueError(f"No readable first/last frame pair at {angle} degrees")
    selected, indices, images = found
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.8))
    for ax, image, index in zip(axes, images, indices):
        ax.imshow(image)
        ax.set_title(f"{index}. képkocka")
        ax.set_axis_off()
    fig.suptitle(f"Példaáthaladás – {angle}°, {selected['speed_kmh']:g} km/h\n"
                 f"Autómodell: {selected['model_name']}")
    return save_figure(fig, output_path)


def plot_training_curves(run, output_path):
    metrics = require(run["metrics"], "metrics.csv")
    epochs = values_of(metrics, "epoch")
    color = run["color"]
    fig, (loss_ax, mae_ax) = plt.subplots(1, 2, figsize=(12, 4.8))
    loss_ax.plot(epochs, values_of(metrics, "train_loss"), marker="o",
                 color=color, label="Tanítási veszteség")
    loss_ax.plot(epochs, values_of(metrics, "val_loss"), marker="o", linestyle="--",
                 color=color, alpha=0.65, label="Validációs veszteség")
    loss_ax.set_title("Tanítási és validációs veszteség")
    loss_ax.set_ylabel("Veszteség (normalizált)")
    loss_ax.legend()
    mae_ax.plot(epochs, values_of(metrics, "val_mae_kmh"), marker="o",
                color=color, label="Validációs MAE")
    mae_ax.set_title("Validációs átlagos abszolút hiba")
    mae_ax.set_ylabel("MAE (km/h)")
    mae_ax.set_ylim(bottom=0)
    for ax in (loss_ax, mae_ax):
        # 10% headroom keeps the legend off the curves.
        lower, upper = ax.get_ylim()
        ax.set_ylim(top=upper + (upper - lower) * 0.1)
        ax.set_xlabel("Tanítási korszak")
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"Tanítási görbék – {run['label']}")
    return save_figure(fig, output_path)


def plot_predictions(run, split, output_path):
    rows = run_predictions(run, split)
    fig, ax = plt.subplots(figsize=(7, 6))
    angles = sorted({row["camera_angle_deg"] for row in rows})
    angle_norm = Normalize(vmin=angles[0], vmax=angles[-1])
    for angle in angles:
        selected = [row for row in rows if row["camera_angle_deg"] == angle]
        ax.scatter(values_of(selected, "speed_kmh"), values_of(selected, "predicted_kmh"),
                   alpha=0.7, s=25, color=plt.get_cmap("viridis")(angle_norm(angle)),
                   label=f"{angle:g}°")
    values = [row[key] for row in rows for key in ("speed_kmh", "predicted_kmh")]
    margin = max((max(values) - min(values)) * 0.05, 1)
    limits = (min(values) - margin, max(values) + margin)
    ax.plot(limits, limits, color="black", linestyle="--", linewidth=1, label="Ideális becslés (y = x)")
    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"{split_title('Becsült és valós sebesség', split)}\n{run['label']}")
    ax.set_xlabel("Valós sebesség (km/h)")
    ax.set_ylabel("Becsült sebesség (km/h)")
    ax.grid(True, alpha=0.3)
    ax.legend(title="Kameraszög", fontsize=8)
    return save_figure(fig, output_path)


def plot_error_distribution(run, split, output_path):
    rows = run_predictions(run, split)
    fig, ax = plt.subplots(figsize=(8, 5))
    bins = min(30, max(1, math.ceil(math.sqrt(len(rows)))))
    ax.hist(values_of(rows, "error_kmh"), bins=bins, color=run["color"],
            edgecolor="white", alpha=0.9)
    ax.axvline(0, color="black", linestyle="--", linewidth=1, label="Hibamentes becslés")
    ax.set_title(f"{split_title('A becslési hiba eloszlása', split)}\n{run['label']}")
    ax.set_xlabel("Becslési hiba: becsült − valós sebesség (km/h)")
    ax.set_ylabel("Áthaladások száma (db)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    return save_figure(fig, output_path)


def bar_positions(runs):
    """x positions with a gap before the first control, and the gap's boundary (or None)."""
    positions = []
    boundary = None
    for index, run in enumerate(runs):
        if run["is_control"] and index and not runs[index - 1]["is_control"]:
            boundary = index - 0.5
        positions.append(index + (0.7 if boundary is not None else 0))
    return positions, boundary


def draw_baselines(ax, selected, metric):
    """One dashed train-mean baseline per distinct (mean, value); owners named if several."""
    baselines = {}
    for run, _, baseline in selected:
        baselines.setdefault((baseline["mean"], baseline[metric]), []).append(run)
    for (mean, value), owners in baselines.items():
        label = f"Tanítóátlag-alapmodell ({mean:g} km/h): {value:.2f} km/h"
        if len(baselines) > 1:
            label += f" – {', '.join(run['label'] for run in owners)}"
        ax.axhline(value, color="black" if len(baselines) == 1 else owners[0]["color"],
                   linestyle="--", linewidth=1.3, label=label)


def plot_model_comparison(runs, split, fingerprint, output_path):
    selected = comparison_rows(runs, split)
    selected_runs = [run for run, _, _ in selected]
    fig, axes = plt.subplots(1, 2, figsize=(max(11, len(selected) * 2.4), 6.5))
    # A gap, background and hatching keep the single-frame controls distinct.
    positions, boundary = bar_positions(selected_runs)
    for ax, (metric, title) in zip(axes, COMPARISON_METRICS):
        for position, (run, metrics, _) in zip(positions, selected):
            bars = ax.bar(position, metrics[metric], width=0.7, color=run["color"],
                          **bar_style(run))
            ax.annotate(f"{metrics[metric]:.2f}", (position, bars[0].get_height()),
                        xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8)
        draw_baselines(ax, selected, metric)
        if boundary is not None:
            ax.axvspan(boundary + 0.35, positions[-1] + 0.5, color="#eeeeee", zorder=0)
        ax.set_title(title)
        ax.set_xlabel("Modell / tanítási futás (a sraffozott oszlopok kontrollok)")
        ax.set_ylabel("Hiba (km/h)")
        ax.set_xticks(positions, [comparison_tick_label(run) for run in selected_runs],
                      fontsize=10)
        ax.set_ylim(bottom=0)
        ax.margins(y=0.15)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=10)
    fig.suptitle(comparison_title("Modellek összehasonlítása", split, fingerprint))
    return save_figure(fig, output_path)


def all_groups(selected):
    return sorted({label for _, points in selected for label in points})


def plot_grouped_mae(runs, key, title, xlabel, split, fingerprint, output_path):
    selected = grouped_values(runs, key, numeric=True, split=split)
    labels = all_groups(selected)
    fig, ax = plt.subplots(figsize=(11, 7))
    for run, points in selected:
        ax.plot(labels, [points.get(label, math.nan) for label in labels], marker=run["marker"],
                color=run["color"], linestyle="--" if run["is_control"] else "-",
                label=run["label"])
    ax.set_title(comparison_title(title, split, fingerprint))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Átlagos abszolút hiba (MAE, km/h)")
    ax.set_xticks(labels)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.18),
              ncol=2, borderaxespad=0)
    return save_figure(fig, output_path)


def plot_car_model_mae(runs, split, fingerprint, output_path):
    selected = grouped_values(runs, "mae_per_model_name", numeric=False, split=split)
    labels = all_groups(selected)
    width = 0.8 / len(selected)
    fig, ax = plt.subplots(figsize=(max(10, len(labels) * len(selected) * 0.35), 6))
    for index, (run, points) in enumerate(selected):
        offset = (index - (len(selected) - 1) / 2) * width
        # Missing groups remain gaps instead of implying a zero error.
        present = [(position, label) for position, label in enumerate(labels) if label in points]
        ax.bar([position + offset for position, _ in present],
               [points[label] for _, label in present],
               width=width, color=run["color"], label=run["label"], **bar_style(run))
    ax.set_title(comparison_title("MAE autómodellenként", split, fingerprint))
    ax.set_xlabel("Autómodell")
    ax.set_ylabel("Átlagos abszolút hiba (MAE, km/h)")
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=10, loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0)
    return save_figure(fig, output_path)
