"""Generate Hungarian regression figures from saved dataset and run artifacts."""

import argparse
import sys
from pathlib import Path

# Also runnable by file path from any working directory (python src/reporting/generate_plots.py).
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.common.files import atomic_output, project_path
from src.reporting.plot_data import group_comparable_runs
from src.reporting.plot_figures import (
    generate_figure, plot_car_model_mae, plot_dataset_overview, plot_error_distribution,
    plot_example_frames, plot_grouped_mae, plot_model_comparison, plot_predictions,
    plot_training_curves,
)
from src.reporting.plot_inputs import (
    discover_runs, load_run, read_comparisons, read_optional, read_pass_rows,
    read_split_assignments, report_skip,
)
from src.reporting.plot_style import SPLIT_LABELS, set_run_styles


# (evaluation key, title, x axis label, file stem, caption start) of the grouped MAE line plots.
GROUPED_MAE_FIGURES = (
    ("mae_per_camera_angle", "MAE a kameraszög függvényében", "Kameraszög (°)",
     "mae_by_camera_angle", "MAE kameraszög szerint"),
    ("mae_per_speed", "MAE a sebesség függvényében", "Sebesség (km/h)",
     "mae_by_speed", "MAE valós sebesség szerint"),
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Generate static PNG plots for speed regression.")
    parser.add_argument("--runs-root", type=Path, default=Path("training_runs"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("generated_dataset"))
    parser.add_argument("--splits-dir", type=Path, default=Path("splits"))
    parser.add_argument("--output-dir", type=Path, default=Path("training_runs") / "figures")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--runs", type=Path, nargs="+", help="Run paths or folder names under --runs-root.")
    return parser.parse_args(argv)


def load_runs(args, dataset_dir):
    """Every readable run with its color and unique label; unreadable runs are skipped."""
    comparisons = read_optional("model comparison inputs", read_comparisons,
                                project_path(args.runs_root), args.split) or {}
    run_dirs = read_optional("run discovery", discover_runs, args) or []
    runs = []
    for run_dir in run_dirs:
        run = read_optional(str(run_dir), load_run, run_dir, comparisons, args.split, dataset_dir)
        if run is not None:
            runs.append(run)
    set_run_styles(runs)
    return runs


def example_angles(metadata):
    """Smallest, middle and largest camera angle, without repeats."""
    angles = sorted({row["camera_angle_deg"] for row in metadata or []})
    if not angles:
        return []
    return list(dict.fromkeys((angles[0], angles[len(angles) // 2], angles[-1])))


def run_figure_path(output_dir, run, name):
    return output_dir / f"run_{run['safe_run_name']}_{name}.png"


def add_dataset_figures(figures, metadata, assignments, dataset_dir, output_dir):
    generate_figure(
        figures, "Áthaladások száma autómodell, sebesség és kameraszög szerint, "
        "a tanító-, validációs és teszthalmaz színeivel.",
        lambda: plot_dataset_overview(metadata, assignments, output_dir / "dataset_overview.png"))
    for angle in example_angles(metadata):
        path = output_dir / f"dataset_example_angle_{angle:03g}.png"
        generate_figure(
            figures, f"Példaáthaladás {angle:g}°-os kameraszögnél: az első és az utolsó képkocka; "
            "a sebesség az ábra címében szerepel.",
            lambda: plot_example_frames(metadata, dataset_dir, angle, path))


def add_run_figures(figures, runs, split, output_dir):
    split_label = SPLIT_LABELS[split].lower()
    for run in runs:
        generate_figure(
            figures, f"{run['label']}: tanítási és validációs veszteség, valamint "
            "validációs MAE tanítási korszakonként.",
            lambda: plot_training_curves(run, run_figure_path(output_dir, run, "training_curves")))
        generate_figure(
            figures, f"{run['label']}: becsült és valós sebesség a {split_label} mintáin, "
            "kameraszög szerinti színezéssel és az ideális becslés egyenesével.",
            lambda: plot_predictions(
                run, split, run_figure_path(output_dir, run, f"predicted_vs_true_{split}")))
        generate_figure(
            figures, f"{run['label']}: a becsült és a valós sebesség különbségének "
            f"eloszlása a {split_label} mintáin (km/h).",
            lambda: plot_error_distribution(
                run, split, run_figure_path(output_dir, run, f"error_distribution_{split}")))


def comparison_suffix(groups, version, fingerprint):
    """File name suffix that keeps figures of different sample sets apart."""
    suffix = f"_{fingerprint}" if len(groups) > 1 else ""
    if len({group_version for group_version, _ in groups}) > 1:
        suffix = f"_v{version}{suffix}"
    return suffix


def add_comparison_figures(figures, runs, split, output_dir):
    """One set of comparison figures per sample set the runs were evaluated on."""
    split_label = SPLIT_LABELS[split].lower()
    groups = group_comparable_runs(runs, split)
    for (version, fingerprint), comparable in groups.items():
        suffix = comparison_suffix(groups, version, fingerprint)
        context = f"{split_label}, mintaazonosító (v{version}): {fingerprint}"
        path = output_dir / f"model_comparison_{split}{suffix}.png"
        generate_figure(
            figures, f"Modell-összehasonlítás ({context}): MAE és RMSE; a szaggatott "
            "vonalak a tanítóátlag-alapmodellt, a sraffozott oszlopok a kontrollokat jelölik.",
            lambda: plot_model_comparison(comparable, split, fingerprint, path))
        for key, title, xlabel, stem, caption in GROUPED_MAE_FIGURES:
            path = output_dir / f"{stem}_{split}{suffix}.png"
            generate_figure(
                figures, f"{caption} modellenként ({context}); a kontrollok szaggatott vonallal.",
                lambda: plot_grouped_mae(comparable, key, title, xlabel, split, fingerprint, path))
        path = output_dir / f"mae_by_car_model_{split}{suffix}.png"
        generate_figure(
            figures, f"MAE autómodellenként, modellenként csoportosított oszlopokon "
            f"({context}); a kontrollok sraffozással szerepelnek.",
            lambda: plot_car_model_mae(comparable, split, fingerprint, path))
    if not groups:
        report_skip("all model comparison figures", "no comparable evaluated runs")


def write_index(output_dir, figures):
    lines = ["# Sebességbecslési ábrák", ""]
    if not figures:
        lines.extend(["Nem készült ábra; a kihagyások okai a parancs kimenetében olvashatók.", ""])
    for path, caption in figures:
        lines.extend([f"- [{path.name}]({path.name}): {caption}", ""])
    path = output_dir / "index.md"
    with atomic_output(path, output_dir) as handle:
        handle.write("\n".join(lines))
    return path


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
    runs = load_runs(args, dataset_dir)

    figures = []
    add_dataset_figures(figures, metadata, assignments, dataset_dir, output_dir)
    add_run_figures(figures, runs, args.split, output_dir)
    add_comparison_figures(figures, runs, args.split, output_dir)
    index = read_optional("figure index", write_index, output_dir, figures)
    print("Plot generation complete.")
    print(f"Output directory: {output_dir}")
    print(f"Figures created: {len(figures)}")
    for path, _ in figures:
        print(f"- {path}")
    if index is not None:
        print(f"Figure index: {index}")
    return 0 if index is not None else 1


if __name__ == "__main__":
    sys.exit(main())
