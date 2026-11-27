import json
import math
import os
import shutil
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from conftest import ROOT, build_dataset, read_csv, write_csv
from src.reporting import generate_plots as gp
from src.reporting import plot_data, plot_figures, plot_inputs, plot_style
from src.evaluation.compare_models import summarize_run

SCRIPT = ROOT / "src/reporting/generate_plots.py"
SAVE_FIGURE = plot_figures.save_figure
FP1, FP2 = "a" * 64, "b" * 64
SPEEDS, ANGLES = (30, 60), (30, 90)
MODELS = {"train": "m_train", "val": "m_val", "test": "m_test"}


def pass_row(model, speed, angle):
    return {"relative_pass_path": f"{model}/speed_{speed:03d}_angle_{angle:02d}", "model_name": model,
            "speed_kmh": speed, "camera_angle_deg": angle, "camera_height_m": 5.0, "fps": 30,
            "frames_per_pass": 2}


def split_rows(split):
    return [pass_row(MODELS[split], s, a) for s in SPEEDS for a in ANGLES]


@pytest.fixture
def world(tmp_path):
    dataset, splits, runs = (tmp_path / name for name in ("dataset", "splits", "runs"))
    dataset.mkdir()
    runs.mkdir()
    build_dataset(dataset, [(m, s, a) for m in MODELS.values() for s in SPEEDS for a in ANGLES],
                  frames=2, image_size=8)
    for split in MODELS:
        write_csv(splits / f"{split}.csv", split_rows(split))
    return {"dataset": dataset, "splits": splits, "runs": runs, "out": tmp_path / "figs"}


def grouped_maes(rows, deltas):
    def group(key, label):
        values = {}
        for row, delta in zip(rows, deltas):
            values.setdefault(label(row[key]), []).append(abs(delta))
        return {k: sum(v) / len(v) for k, v in values.items()}
    return {"mae_per_camera_angle": group("camera_angle_deg", lambda v: f"{float(v):g}"),
            "mae_per_speed": group("speed_kmh", lambda v: f"{float(v):g}"),
            "mae_per_model_name": group("model_name", str)}


def make_run(world, name, model="resnet18_gru", fingerprint=FP1, version=3, selection=None,
             deltas=(1.0, -2.0, 3.0, -4.0), metrics=True, evaluation=True, predictions=True,
             config=True, eval_mae_shift=0.0, extra_eval=None):
    run = world["runs"] / name
    run.mkdir()
    if metrics:
        write_csv(run / "metrics.csv", [
            {"epoch": 1, "train_loss": 1.0, "val_loss": .9, "val_mae_kmh": 20.0},
            {"epoch": 2, "train_loss": .5, "val_loss": .6, "val_mae_kmh": 12.0}])
    if config:
        (run / "training_config.json").write_text(json.dumps(
            {"model": model, "frame_selection": selection or "all", "pretrained": True}))
    test_rows = split_rows("test")
    if predictions:
        write_csv(run / "predictions_test.csv", [
            {**{key: row[key] for key in ("relative_pass_path", "model_name", "speed_kmh", "camera_angle_deg")},
             "predicted_kmh": row["speed_kmh"] + delta, "error_kmh": delta}
            for row, delta in zip(test_rows, deltas)])
    if evaluation:
        errors = [abs(d) for d in deltas]
        data = {"split": "test", "split_csv": str(world["splits"] / "test.csv"),
                "count": len(test_rows), "mae_kmh": sum(errors) / len(errors) + eval_mae_shift,
                "rmse_kmh": math.sqrt(sum(d * d for d in deltas) / len(deltas)),
                "train_mean_speed_kmh": 45.0, "sample_fingerprint": fingerprint,
                "sample_fingerprint_version": version, "checkpoint_sha256": "c" * 64,
                "checkpoint_epoch": 2, "model_name": model, "frame_selection": selection or "all",
                "checkpoint": str(run / "best_model.pt"), "dataset_dir": str(world["dataset"]),
                "mean_baseline_mae_kmh": sum(abs(45.0 - r["speed_kmh"]) for r in test_rows) / len(test_rows),
                "mape_percent": 5.0, "r2": .9, "max_error_kmh": max(errors),
                "dataset_identity": {"source": "metadata.csv", "sha256": "0" * 64},
                **grouped_maes(test_rows, deltas), **(extra_eval or {})}
        (run / "evaluation_test.json").write_text(json.dumps(data))
    return run


def run_main(world, *extra):
    return gp.main(["--runs-root", str(world["runs"]), "--dataset-dir", str(world["dataset"]),
                    "--splits-dir", str(world["splits"]), "--output-dir", str(world["out"]), *extra])


def names(world):
    return sorted(p.name for p in world["out"].glob("*.png"))


def run_figs(world, suffix):
    return sorted(p.name for p in world["out"].glob(f"run_*_{suffix}.png"))


def loaded(world, name="r", **kwargs):
    return plot_inputs.load_run(make_run(world, name, **kwargs).resolve(), {}, "test", world["dataset"])


@pytest.fixture(autouse=True)
def cheap_rendering(monkeypatch):
    def quick(fig, path):
        try:
            fig.tight_layout()
            fig.savefig(path, dpi=40)
        finally:
            plt.close(fig)
        return path
    monkeypatch.setattr(plot_figures, "save_figure", quick)


def test_full_run_creates_deterministic_sanitized_figures_and_index(world, capsys):
    make_run(world, "weird name!")
    make_run(world, "flow", model="flow_cnn")
    assert run_main(world) == 0
    produced = names(world)
    assert {"dataset_overview.png", "dataset_example_angle_030.png", "dataset_example_angle_090.png",
            "model_comparison_test.png", "mae_by_camera_angle_test.png", "mae_by_speed_test.png",
            "mae_by_car_model_test.png"} <= set(produced)
    for suffix in ("training_curves", "predicted_vs_true_test", "error_distribution_test"):
        assert len(run_figs(world, suffix)) == 2
    assert any(n.startswith("run_weird_name_") for n in run_figs(world, "training_curves"))
    assert all(" " not in n and "!" not in n for n in produced)
    assert all((world["out"] / n).stat().st_size > 0 for n in produced)
    assert (world["out"] / produced[0]).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    index = (world["out"] / "index.md").read_text(encoding="utf-8")
    assert index.startswith("# Sebességbecslési ábrák") and all(f"({n})" in index for n in produced)
    assert f"Figures created: {len(produced)}" in capsys.readouterr().out
    assert all(not n.endswith(("_val.png", "_train.png")) for n in produced)
    assert run_main(world) == 0
    assert names(world) == produced and (world["out"] / "index.md").read_text(encoding="utf-8") == index


@pytest.mark.parametrize("requested,fragment", [("one", ""), ("ghost", "Run folder not found")])
def test_runs_argument_selects_folders_and_skips_missing(world, capsys, requested, fragment):
    make_run(world, "one")
    make_run(world, "two", model="flow_cnn")
    assert run_main(world, "--runs", "one", requested) == 0
    assert len(run_figs(world, "training_curves")) == 1
    if fragment:
        assert fragment in capsys.readouterr().err


@pytest.mark.parametrize("fingerprint,version,suffixes,message", [
    (FP2, 3, (FP1, FP2), "separate figures"),
    (FP1, 4, (f"v3_{FP1}", f"v4_{FP1}"), "versions differ"),
])
def test_incomparable_fingerprints_and_versions_get_separate_figures(world, capsys, fingerprint, version, suffixes, message):
    make_run(world, "r1")
    make_run(world, "r2", model="flow_cnn", fingerprint=fingerprint, version=version)
    assert run_main(world) == 0
    produced = names(world)
    assert "model_comparison_test.png" not in produced
    for stem in ("model_comparison_test", "mae_by_camera_angle_test", "mae_by_speed_test", "mae_by_car_model_test"):
        assert all(f"{stem}_{suffix}.png" in produced for suffix in suffixes)
    assert message in capsys.readouterr().out


@pytest.mark.parametrize("fingerprint,version", [("short", 3), (None, 3), (FP1, None), (FP1, 0),
                                               (FP1, "3"), (FP1, 2.5), (FP1, True)])
def test_unsupported_fingerprints_skip_comparison_only(world, capsys, fingerprint, version):
    make_run(world, "r", fingerprint=fingerprint, version=version)
    assert run_main(world) == 0
    assert "unsupported sample fingerprint" in capsys.readouterr().err
    assert "model_comparison_test.png" not in names(world)
    assert len(run_figs(world, "training_curves")) == 1


@pytest.mark.parametrize("version", [1, 2, 4, 9])
def test_positive_integer_fingerprint_versions_are_accepted(world, capsys, version):
    make_run(world, "r", version=version)
    assert run_main(world) == 0
    assert "unsupported sample fingerprint" not in capsys.readouterr().err
    assert "model_comparison_test.png" in names(world)
    assert f"(v{version})" in (world["out"] / "index.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("damage,kwargs,fragment", [
    ("pass_set", {}, "Prediction sample identities"), ("error", {}, "Inconsistent error_kmh"),
    (None, {"eval_mae_shift": .5}, "disagrees with evaluation mae_kmh"),
    (None, {"extra_eval": {"count": 99}}, "Prediction count disagrees"),
    (None, {"extra_eval": {"split": "val"}}, "missing evaluation for split=test"),
])
def test_stale_predictions_are_skipped_without_losing_other_figures(world, capsys, damage, kwargs, fragment):
    run = make_run(world, "stale", **kwargs)
    if damage:
        path = run / "predictions_test.csv"
        rows = read_csv(path)[1]
        if damage == "pass_set":
            other = pass_row(MODELS["val"], 30, 30)
            rows[0].update(relative_pass_path=other["relative_pass_path"], model_name=other["model_name"])
        else:
            rows[0]["error_kmh"] = "50"
        write_csv(path, rows)
    assert run_main(world) == 0
    assert fragment in capsys.readouterr().err
    assert run_figs(world, "predicted_vs_true_test") == run_figs(world, "error_distribution_test") == []
    assert len(run_figs(world, "training_curves")) == 1
    assert "dataset_overview.png" in names(world) and "model_comparison_test.png" not in names(world)
    assert (world["out"] / "index.md").is_file()


@pytest.mark.parametrize("good", [False, True])
def test_stale_grouped_values_skip_only_the_affected_run_and_group(world, capsys, good):
    if good:
        make_run(world, "good")
    make_run(world, "stale", model="flow_cnn", extra_eval={"mae_per_speed": {"30": 50.0, "60": 50.0}})
    assert run_main(world) == 0
    assert "mae_per_speed" in capsys.readouterr().err
    assert ("mae_by_speed_test.png" in names(world)) is good
    assert "mae_by_camera_angle_test.png" in names(world)


def test_one_stale_run_does_not_block_valid_predictions(world):
    make_run(world, "good")
    make_run(world, "stale", model="flow_cnn", eval_mae_shift=5.0)
    assert run_main(world) == 0
    assert len(run_figs(world, "predicted_vs_true_test")) == 1
    assert "model_comparison_test.png" in names(world)


@pytest.mark.parametrize("missing,kwargs,curves,predictions,overview,examples,comparison,fragment", [
    (None, {"metrics": False}, 0, 1, True, True, True, "metrics.csv"),
    (None, {"predictions": False, "evaluation": False}, 1, 0, True, True, False, "Skipping"),
    (None, {"evaluation": False}, 1, 0, True, True, False, "Skipping"),
    (None, {"config": False}, 1, 1, True, True, True, None),
    ("metadata", {}, 1, 1, False, False, True, "dataset metadata"),
    ("split", {}, 1, 1, False, True, True, None),
    ("frames", {}, 1, 1, True, False, True, None),
    ("corrupt_evaluation", {}, 1, 0, True, True, False, "evaluation_test.json"),
])
def test_missing_inputs_skip_only_dependent_figures(world, capsys, missing, kwargs, curves, predictions, overview, examples, comparison, fragment):
    run = make_run(world, "r", **kwargs)
    if missing == "metadata":
        (world["dataset"] / "metadata.csv").unlink()
    elif missing == "split":
        (world["splits"] / "val.csv").unlink()
    elif missing == "frames":
        for path in world["dataset"].glob("*/*/frame_0001.png"):
            path.unlink()
    elif missing == "corrupt_evaluation":
        (run / "evaluation_test.json").write_text("{broken")
    assert run_main(world) == 0
    if fragment:
        assert fragment in capsys.readouterr().err
    assert len(run_figs(world, "training_curves")) == curves
    assert len(run_figs(world, "predicted_vs_true_test")) == predictions
    assert ("dataset_overview.png" in names(world)) is overview
    assert bool(list(world["out"].glob("dataset_example_*"))) is examples
    assert ("model_comparison_test.png" in names(world)) is comparison


@pytest.mark.parametrize("empty", [False, True])
def test_no_runs_still_writes_an_index(world, capsys, empty):
    if empty:
        for key in ("dataset", "splits", "runs"):
            shutil.rmtree(world[key])
    assert run_main(world) == 0
    index = (world["out"] / "index.md").read_text(encoding="utf-8")
    if empty:
        assert names(world) == [] and "Nem készült ábra" in index
        assert "Skipping" in capsys.readouterr().err
    else:
        assert "dataset_overview.png" in index and "no comparable evaluated runs" in capsys.readouterr().err


@pytest.mark.parametrize("kind,fragment", [("absent", ""), ("matching", ""),
    ("stale", "does not match the current evaluation"), ("broken", "Skipping"), ("object", "expected a list")])
def test_optional_comparison_records_fall_back_to_current_evaluation(world, capsys, kind, fragment):
    run = make_run(world, "r")
    if kind != "absent":
        record = summarize_run(run / "evaluation_test.json")
        if kind == "stale":
            record["mae_kmh"] = 99.0
        content = {"broken": "not json", "object": '{"not": "a list"}'}.get(kind, json.dumps([record]))
        (world["runs"] / "model_comparison_test.json").write_text(content)
    assert run_main(world) == 0 and "model_comparison_test.png" in names(world)
    err = capsys.readouterr().err
    assert fragment in err if fragment else err == ""


@pytest.mark.parametrize("labels", [("Egy képkocka – középső (kontroll)", "ResNet-18 + GRU")])
def test_model_and_control_labels_are_unambiguous(world, labels):
    make_run(world, "gru_a")
    make_run(world, "gru_b", model="single_frame", selection="middle")
    assert run_main(world) == 0 and "model_comparison_test.png" in names(world)
    assert all(label in (world["out"] / "index.md").read_text(encoding="utf-8") for label in labels)


@pytest.mark.parametrize("model,selection,expected", [
    ("resnet18_gru", None, "ResNet-18 + GRU"),
    ("single_frame", "first", "Egy képkocka – első (kontroll)"),
    ("single_frame", "last", "Egy képkocka – utolsó (kontroll)"),
])
def test_run_label_is_model_label_only(world, model, selection, expected):
    run = loaded(world, name="misleading_frozen_run_999", model=model, selection=selection)
    run["training_config"] = {"freeze_backbone": True}
    plot_style.set_run_styles([run])
    assert run["label"] == expected
    assert "comparison_label" not in run


def test_same_run_name_under_different_parents_gets_distinct_labels(world):
    runs = []
    for parent in ("cars10", "cars20"):
        folder = world["runs"] / parent
        folder.mkdir()
        runs.append(loaded({**world, "runs": folder}, name="resnet18_gru_run_001"))
    other = loaded(world, name="flow_run", model="flow_cnn")
    plot_style.set_run_styles([*runs, other])
    assert runs[0]["label"].endswith("[cars10/resnet18_gru_run_001]")
    assert runs[1]["label"].endswith("[cars20/resnet18_gru_run_001]")
    assert "[" not in other["label"]  # only real collisions get a suffix


def test_repeated_runs_of_one_model_get_distinct_shade_and_marker(world):
    runs = [loaded(world, name=f"r2plus1d_18_run_{index:03d}", model="r2plus1d_18") for index in (2, 1)]
    runs.append(loaded(world, name="flow_cnn_run_001", model="flow_cnn"))
    plot_style.set_run_styles(runs)
    second, first, flow = runs
    # run_001 keeps the model color and circle marker; run_002 is darker with another marker.
    assert first["color"] == plot_style.MODEL_COLORS["r2plus1d_18"] and first["marker"] == "o"
    assert second["color"] != first["color"] and second["marker"] != first["marker"]
    assert flow["color"] == plot_style.MODEL_COLORS["flow_cnn"] and flow["marker"] == "o"


def test_identical_parent_and_run_name_fall_back_to_safe_run_name(world):
    runs = []
    for root in ("one", "two"):
        folder = world["runs"] / root / "same"
        folder.mkdir(parents=True)
        runs.append(loaded({**world, "runs": folder}, name="run"))
    plot_style.set_run_styles(runs)
    safe = [run["safe_run_name"] for run in runs]
    assert safe[0] != safe[1] and not any("/" in n or "\\" in n for n in safe)
    assert [run["label"] for run in runs] == [f"ResNet-18 + GRU [same/run] [{n}]" for n in safe]


@pytest.mark.parametrize("kind", ["comparison", "mae_per_camera_angle", "mae_per_speed"])
def test_comparison_labels_do_not_overlap_data_or_each_other(world, monkeypatch, kind):
    runs = [loaded(world, name=f"{model}_run_{index:03d}", model=model, selection=selection)
            for index, (model, selection) in enumerate([
                ("resnet18_gru", None), ("resnet18_gru", None), ("r2plus1d_18", None),
                ("r2plus1d_18", None), ("flow_cnn", None), ("single_frame", "first"),
                ("single_frame", "middle"), ("single_frame", "last")])]
    plot_style.set_run_styles(runs)

    def check_ticks(fig, path):
        fig.tight_layout()
        fig.canvas.draw()
        for ax in fig.axes:
            if kind == "comparison":
                bounds = [tick.get_window_extent() for tick in ax.get_xticklabels()]
                assert all(left.x1 < right.x0 for left, right in zip(bounds, bounds[1:]))
            else:
                legend = ax.get_legend()
                assert legend.get_window_extent().y1 < ax.get_window_extent().y0
                assert ax.get_window_extent().height > fig.bbox.height * 0.45
                assert all(text.get_fontsize() == 10 for text in legend.get_texts())
        plt.close(fig)
        return path

    monkeypatch.setattr(plot_figures, "save_figure", check_ticks)
    if kind == "comparison":
        plot_figures.plot_model_comparison(runs, "test", FP1, world["out"] / "comparison.png")
    else:
        plot_figures.plot_grouped_mae(runs, kind, "Test title", "Test axis", "test", FP1,
                                     world["out"] / "grouped.png")


@pytest.mark.parametrize("writer", ["figure", "index"])
def test_failed_atomic_publication_preserves_existing_output(tmp_path, monkeypatch, writer):
    path = tmp_path / ("figure.png" if writer == "figure" else "index.md")
    path.write_bytes(b"existing output")

    def fail_replace(source, target):
        assert source.parent == target.parent == tmp_path
        assert source.read_bytes() != b"existing output"
        assert target.read_bytes() == b"existing output"
        raise OSError("publication failed")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="publication failed"):
        if writer == "figure":
            SAVE_FIGURE(plt.figure(), path)
        else:
            gp.write_index(tmp_path, [])
    assert path.read_bytes() == b"existing output"
    assert list(tmp_path.iterdir()) == [path]


def test_read_metrics_validation(tmp_path):
    base = {"epoch": 1, "train_loss": 1, "val_loss": 1, "val_mae_kmh": 1}
    write_csv(tmp_path / "metrics.csv", [dict(base, epoch=2), base])
    assert [m["epoch"] for m in plot_inputs.read_metrics(tmp_path)] == [1, 2]
    for rows in ([base, base], [dict(base, train_loss="nan")], [{"epoch": 1, "train_loss": 1}]):
        write_csv(tmp_path / "metrics.csv", rows)
        with pytest.raises(ValueError):
            plot_inputs.read_metrics(tmp_path)


@pytest.mark.parametrize("updates,duplicate", [({"relative_pass_path": "../x/speed_001_angle_01"}, False),
    ({"model_name": "other"}, False), ({"speed_kmh": -5}, False), ({"camera_angle_deg": 120}, False), ({}, True)])
def test_read_pass_rows_rejects_bad_rows(world, tmp_path, updates, duplicate):
    row = dict(pass_row("m_test", 30, 30), **updates)
    path = write_csv(tmp_path / "rows.csv", [row] * (2 if duplicate else 1))
    with pytest.raises(ValueError, match="Duplicate" if duplicate else None):
        plot_inputs.read_pass_rows(path, world["dataset"])


def test_split_assignments_reject_pass_in_two_splits(world):
    write_csv(world["splits"] / "val.csv", split_rows("train"))
    metadata = plot_inputs.read_pass_rows(world["dataset"] / "metadata.csv", world["dataset"])
    with pytest.raises(ValueError, match="multiple splits"):
        plot_inputs.read_split_assignments(world["splits"], world["dataset"], metadata)


@pytest.mark.parametrize("empty", [False, True])
def test_direct_script_invocation_outside_project(world, tmp_path, empty):
    if empty:
        for key in ("dataset", "splits", "runs"):
            shutil.rmtree(world[key])
    else:
        make_run(world, "gru")
    result = subprocess.run([sys.executable, str(SCRIPT), "--runs-root", str(world["runs"]),
        "--dataset-dir", str(world["dataset"]), "--splits-dir", str(world["splits"]),
        "--output-dir", str(world["out"])], capture_output=True, cwd=str(tmp_path), timeout=180)
    stdout = result.stdout.decode("utf-8", errors="replace")
    assert result.returncode == 0, stdout + result.stderr.decode("utf-8", errors="replace")
    assert (world["out"] / "index.md").is_file()
    if empty:
        assert b"Skipping" in result.stderr
    else:
        assert "Plot generation complete." in stdout
        assert {"model_comparison_test.png", "dataset_overview.png"} <= set(names(world))


def test_plot_data_math_uses_validated_predictions(world):
    run = loaded(world, extra_eval={"mean_baseline_mae_kmh": 1.0})
    rows = plot_data.run_predictions(run, "test")
    assert [r["error_kmh"] for r in rows] == [1.0, -2.0, 3.0, -4.0]
    assert [r["predicted_kmh"] - r["speed_kmh"] for r in rows] == [1.0, -2.0, 3.0, -4.0]
    assert [r["speed_kmh"] for r in rows] == [30.0, 30.0, 60.0, 60.0]
    assert run["evaluation"]["mae_kmh"] == pytest.approx(2.5)
    assert run["evaluation"]["rmse_kmh"] == pytest.approx(math.sqrt(30 / 4))
    assert plot_data.baseline_metrics(run, "test") == pytest.approx({"mean": 45.0, "mae_kmh": 15.0, "rmse_kmh": 15.0})
    for key, numeric, expected in [("mae_per_camera_angle", True, {30.0: 2.0, 90.0: 3.0}),
        ("mae_per_speed", True, {30.0: 1.5, 60.0: 3.5}), ("mae_per_model_name", False, {"m_test": 2.5})]:
        assert dict(plot_data.grouped_values([run], key, numeric, "test")[0][1]) == pytest.approx(expected)


@pytest.mark.parametrize("key,numeric,bad", [
    ("mae_per_camera_angle", True, {"30": 2.0, "90": 9.0}),
    ("mae_per_speed", True, {"30": 1.5, "60": 3.5, "90": 1.0}),
    ("mae_per_speed", True, {"30": 1.5}), ("mae_per_model_name", False, {"m_test": 2.5101}),
])
def test_stale_saved_grouped_maes_are_rejected(world, capsys, key, numeric, bad):
    run = loaded(world, extra_eval={key: bad})
    with pytest.raises(ValueError, match="No valid"):
        plot_data.grouped_values([run], key, numeric, "test")
    assert "disagree" in capsys.readouterr().err


def test_grouped_mae_within_tolerance_is_accepted(world):
    run = loaded(world, extra_eval={"mae_per_speed": {"30": 1.5004, "60": 3.4996}})
    assert plot_data.grouped_values([run], "mae_per_speed", True, "test")


def last_checkpoint(world):
    run = make_run(world, "ckpt")
    for stem, extension in (("evaluation", "json"), ("predictions", "csv")):
        (run / f"{stem}_test.{extension}").rename(run / f"{stem}_test_last_model.{extension}")
    return run, summarize_run(run / "evaluation_test_last_model.json")


def test_last_checkpoint_uses_its_predictions_and_can_use_comparison_record_alone(world, capsys):
    run, summary = last_checkpoint(world)
    (world["runs"] / "model_comparison_test.json").write_text(json.dumps([summary]))
    assert run_main(world) == 0
    assert len(run_figs(world, "predicted_vs_true_test")) == len(run_figs(world, "error_distribution_test")) == 1
    assert "model_comparison_test.png" in names(world) and capsys.readouterr().err == ""
    result = plot_inputs.load_run(run.resolve(), {run.resolve(): [summary]}, "test", world["dataset"])
    assert result["evaluation"] is result["comparison"] and result["evaluation"]["mae_kmh"] == pytest.approx(2.5)
    assert plot_data.run_predictions(result, "test")


def test_best_checkpoint_ignores_stale_last_checkpoint_predictions(world):
    run = make_run(world, "ckpt")
    rows = read_csv(run / "predictions_test.csv")[1]
    for row in rows:
        row["predicted_kmh"] = float(row["predicted_kmh"]) + 100
        row["error_kmh"] = float(row["error_kmh"]) + 100
    write_csv(run / "predictions_test_last_model.csv", rows)
    assert plot_data.run_predictions(plot_inputs.load_run(run.resolve(), {}, "test", world["dataset"]), "test")


@pytest.mark.parametrize("bad_name", ["evaluation_val.json", "evaluation_testx.json", "other.json", "evaluation_test_.json"])
def test_comparison_record_rejects_mismatched_evaluation_name(world, bad_name):
    run, summary = last_checkpoint(world)
    summary["evaluation_json"] = str(run / bad_name)
    with pytest.raises(ValueError, match="Invalid evaluation_json name"):
        plot_inputs.load_run(run.resolve(), {run.resolve(): [summary]}, "test", world["dataset"])
