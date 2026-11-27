"""Numeric training/evaluation checks, the real optical-flow loader, patience handling and comparison."""
import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from src.training import speed_dataset as ds
from src.training import train as training_module
from src.evaluation.compare_models import main as compare_main
from src.evaluation import evaluate as evaluate_module
from src.evaluation.compare_models import load_summaries
from src.evaluation.reliability import reliability
from src.evaluation.evaluate import (
    evaluate, evaluation_suffix, grouped_mae, regression_metrics, static_frames, validate_evaluation_split,
)
from src.training.train import dataset_split_membership, parse_args, run_epoch

from conftest import build_pipeline_dataset, pass_row, sample, train_argv, write_csv

NORMALIZATION = {"center": 50.0, "scale": 10.0}
# five samples in two uneven batches (3 + 2); mixed-sign errors
TARGETS = [[40.0, 60.0, 80.0], [30.0, 100.0]]
PREDICTIONS = [[45.0, 55.0, 90.0], [20.0, 105.0]]            # errors +5, -5, +10 | -10, +5


class Passthrough(nn.Module):
    """Returns the normalized prediction smuggled in frames[:, 0, 0, 0, 0]; has one trainable bias."""

    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, frames, angle):
        return frames[:, 0, 0, 0, 0] + self.bias


def make_batches(model_names=None, angles=None):
    batches = []
    names = iter(model_names or ["m"] * 5)
    degrees = iter(angles or [30] * 5)
    for targets, predictions in zip(TARGETS, PREDICTIONS):
        n = len(targets)
        frames = torch.zeros(n, 1, 3, 2, 2)
        frames[:, 0, 0, 0, 0] = (torch.tensor(predictions) - NORMALIZATION["center"]) / NORMALIZATION["scale"]
        batches.append({"frames": frames, "angle": torch.zeros(n, 1), "target": torch.tensor(targets),
                        "meta": {"speed_kmh": list(targets), "camera_angle_deg": [next(degrees) for _ in targets],
                                 "relative_pass_path": [f"m/p{i}" for i in range(n)],
                                 "model_name": [next(names) for _ in targets]}})
    return batches


# ---------- numeric epoch / metric correctness ----------
@pytest.mark.parametrize("lr", [None, 0.0, 0.1])
def test_epoch_sample_weighting_and_training(lr):
    model = Passthrough()
    optimizer = None if lr is None else torch.optim.SGD(model.parameters(), lr=lr)
    result = run_epoch(model, make_batches(), nn.MSELoss(), torch.device("cpu"), optimizer=optimizer,
                       target_normalization=NORMALIZATION)
    assert model.training == (optimizer is not None)
    if lr == 0.1:
        assert model.bias.item() != 0.0
    else:
        assert result == pytest.approx({"mae_kmh": 7.0, "rmse_kmh": np.sqrt(55.0), "loss": 0.55})
        assert result["mae_kmh"] != pytest.approx((20 / 3 + 15 / 2) / 2)
    if optimizer is not None:
        assert model.bias.grad is not None


def test_run_epoch_rejects_empty_loader_and_non_finite_loss():
    with pytest.raises(ValueError, match="empty dataloader"):
        run_epoch(Passthrough(), [], nn.MSELoss(), torch.device("cpu"), target_normalization=NORMALIZATION)
    bad = make_batches()
    bad[0]["frames"][0, 0, 0, 0, 0] = float("nan")
    with pytest.raises(RuntimeError, match="Non-finite loss"):
        run_epoch(Passthrough(), bad, nn.MSELoss(), torch.device("cpu"), target_normalization=NORMALIZATION)


def test_evaluation_metrics_by_hand_on_uneven_batches():
    metrics, predictions = evaluate(Passthrough(), make_batches(["m1", "m1", "m2", "m2", "m2"], [30, 30, 60, 60, 90]),
                                    torch.device("cpu"), NORMALIZATION, 62.0)
    expected = {"count": 5, "mae_kmh": 7.0, "rmse_kmh": np.sqrt(55.0), "max_error_kmh": 10.0,
                "mape_percent": (5 / 40 + 5 / 60 + 10 / 80 + 10 / 30 + 5 / 100) / 5 * 100,
                "r2": 1 - 275.0 / 3280.0, "mape_count": 5}
    for actual in (metrics, regression_metrics(sum(TARGETS, []), sum(PREDICTIONS, []))):
        assert {key: actual[key] for key in expected} == pytest.approx(expected)
    for field, values in {"predicted_kmh": [45, 55, 90, 20, 105], "error_kmh": [5, -5, 10, -10, 5],
                          "mean_baseline_error_kmh": [22, 2, -18, 32, -38]}.items():
        assert [row[field] for row in predictions] == pytest.approx(values)
    assert metrics["mae_per_camera_angle"] == pytest.approx({"30": 5.0, "60": 10.0, "90": 5.0})
    assert metrics["mae_per_speed"] == pytest.approx({"30": 10.0, "40": 5.0, "60": 5.0, "80": 10.0, "100": 5.0})
    assert list(metrics["mae_per_speed"]) == ["30", "40", "60", "80", "100"]
    assert metrics["mae_per_model_name"] == pytest.approx({"m1": 5.0, "m2": 25.0 / 3})
    assert metrics["train_mean_speed_kmh"] == 62.0
    assert metrics["mean_baseline_mae_kmh"] == pytest.approx(np.mean([22, 2, 18, 32, 38]))
    assert [row["mean_baseline_kmh"] for row in predictions] == [62.0] * 5


def test_regression_metrics_edge_cases():
    assert regression_metrics([50.0, 50.0], [50.0, 52.0])["r2"] is None            # zero variance
    zero = regression_metrics([0.0, 10.0], [1.0, 12.0])
    assert zero["mape_count"] == 1 and zero["mape_percent"] == pytest.approx(20.0)  # zero target skipped
    for bad_t, bad_p in (([], []), ([1.0], [1.0, 2.0]), ([1.0], [float("nan")]), ([float("inf")], [1.0])):
        with pytest.raises(ValueError):
            regression_metrics(bad_t, bad_p)


def test_grouped_mae_uses_absolute_errors_and_numeric_labels():
    rows = [{"camera_angle_deg": 30.0, "error_kmh": 4.0}, {"camera_angle_deg": 30.0, "error_kmh": -2.0},
            {"camera_angle_deg": 100.0, "error_kmh": -6.0}, {"camera_angle_deg": 9.0, "error_kmh": 1.0}]
    assert grouped_mae(rows, "camera_angle_deg") == {"9": 1.0, "30": 3.0, "100": 6.0}
    assert list(grouped_mae(rows, "camera_angle_deg")) == ["9", "30", "100"]


# ---------- checkpoint split membership ----------
def membership_for(tmp_path, models):
    rows = [pass_row(m, 30 + i, 30) for i, m in enumerate(models)]
    write_csv(tmp_path / f"{'_'.join(models)}.csv", rows)
    dataset = ds.SpeedDataset(tmp_path / f"{'_'.join(models)}.csv", tmp_path)
    return dataset


def checkpoint_with(tmp_path):
    train, val = membership_for(tmp_path, ["a"]), membership_for(tmp_path, ["b"])
    return {"split_membership": {"train": dataset_split_membership(train), "val": dataset_split_membership(val)}}


@pytest.mark.parametrize("split,models,expected", [
    ("test", ["c"], None), ("train", ["a"], None),
    ("test", ["a"], "train"), ("test", ["b"], "val"), ("val", ["a"], "train"),
    ("test", ["c", "a"], "train"), ("train", ["a", "c"], "train"),
])
def test_checkpoint_split_membership(tmp_path, split, models, expected):
    dataset, checkpoint = membership_for(tmp_path, models), checkpoint_with(tmp_path)
    if expected is None:
        validate_evaluation_split(dataset, split, checkpoint)
    else:
        with pytest.raises(ValueError, match=f"overlaps checkpoint {expected} cars"):
            validate_evaluation_split(dataset, split, checkpoint)


@pytest.mark.parametrize("checkpoint", [{}, {"split_membership": {"train": {}}}])
def test_evaluation_requires_checkpoint_membership(tmp_path, checkpoint):
    with pytest.raises(ValueError, match="no original split membership"):
        validate_evaluation_split(membership_for(tmp_path, ["c"]), "test", checkpoint)


def test_split_membership_is_case_normalized_and_resolved(tmp_path):
    dataset = membership_for(tmp_path, ["Car"])
    membership = dataset_split_membership(dataset)
    assert membership["model_names"] == [os.path.normcase("Car")]
    assert membership["model_dirs"] == [os.path.normcase(str((tmp_path / "Car").resolve()))]
    assert len(membership["pass_list_sha256"]) == 64
    other = membership_for(tmp_path, ["Truck"])
    assert dataset_split_membership(other)["pass_list_sha256"] != membership["pass_list_sha256"]


# ---------- plain training: removed options ----------
@pytest.mark.parametrize("flag", [["--freeze-backbone"], ["--no-freeze-backbone"],
                                  ["--backbone-lr", "1e-5"], ["--unfreeze-last-stage-epoch", "2"]])
def test_removed_fine_tuning_flags_are_rejected(flag, capsys):
    base = ["--model", "single_frame", "--epochs", "5"]
    assert parse_args(base).epochs == 5  # positive control: the base argv itself is valid
    with pytest.raises(SystemExit) as exc:
        parse_args([*base, *flag])
    assert exc.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_real_training_config_has_no_removed_keys():
    config = json.loads((Path(__file__).resolve().parents[1] / "configs" / "training_config.json")
                        .read_text(encoding="utf-8"))

    def keys(node):
        if isinstance(node, dict):
            for k, v in node.items():
                yield k
                yield from keys(v)
        elif isinstance(node, list):
            for item in node:
                yield from keys(item)

    removed = {"freeze_backbone", "unfreeze_last_stage_epoch", "backbone_lr", "batch_size_note"}
    assert not removed & set(keys(config))


@pytest.fixture
def fake_epochs(monkeypatch):
    """Training with a constant, non-improving validation MAE and no real data pass."""
    def fake(model, dataloader, criterion, device, optimizer=None, scaler=None, amp=False,
             target_normalization=None):
        return {"loss": 1.0, "mae_kmh": 10.0, "rmse_kmh": 10.0}

    monkeypatch.setattr(training_module, "run_epoch", fake)


def metrics_rows(run_dir):
    with (run_dir / "metrics.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize("extra,epochs,last,best", [
    (["--epochs", "8", "--patience", "2"], 3, 3, 1),
    (["--epochs", "2", "--patience", "5"], 2, 2, 1),
])
def test_patience_and_epoch_publication(tmp_path, fake_epochs, capsys, extra, epochs, last, best):
    build_pipeline_dataset(tmp_path)
    training_module.main(train_argv(tmp_path, extra=extra))
    run = tmp_path / "runs" / "control"
    rows, out = metrics_rows(run), capsys.readouterr().out
    assert len(rows) == epochs
    assert ("[Early stop]" in out) == (epochs > 2)
    assert list(rows[0]) == ["epoch", "train_loss", "val_loss", "val_mae_kmh", "val_rmse_kmh", "lr", "time"]
    assert {p.name for p in run.iterdir()} >= {"best_model.pt", "last_model.pt", "metrics.csv", "training_config.json"}
    checkpoints = [torch.load(run / name, map_location="cpu", weights_only=True)
                   for name in ("last_model.pt", "best_model.pt")]
    assert [item["epoch"] for item in checkpoints] == [last, best]
    assert checkpoints[0]["split_membership"]["train"]["model_names"] == [os.path.normcase("a")]


# ---------- sample fingerprint v4 covers every frame ----------


def bump_mtime(path, seconds=5):
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + seconds * 10 ** 9))


@pytest.mark.parametrize("change", [0, 1, 2, "identical", "missing", "swap"])
def test_fingerprint_covers_declared_frame_content_and_order(tmp_path, fp_rows, change):
    before = ds.sample_fingerprint(fp_rows, tmp_path)
    directory = tmp_path / fp_rows[0]["relative_pass_path"]
    first, second = directory / "frame_0000.png", directory / "frame_0001.png"
    if isinstance(change, int):
        frame = directory / f"frame_{change:04d}.png"
        frame.write_bytes(b"X" * frame.stat().st_size)
        bump_mtime(frame)
    elif change == "missing":
        first.unlink()
        with pytest.raises(FileNotFoundError):
            ds.sample_fingerprint(fp_rows, tmp_path)
        return
    elif change == "swap":
        a, b = first.read_bytes(), second.read_bytes()
        first.write_bytes(b)
        second.write_bytes(a)
        bump_mtime(first)
        bump_mtime(second)
    else:
        first.write_bytes(first.read_bytes())
        bump_mtime(first)
        (directory / "frame_0009.png").write_bytes(b"beyond frames_per_pass")
    assert (ds.sample_fingerprint(fp_rows, tmp_path) == before) == (change == "identical")


# ---------- real optical-flow loader ----------
FRAMES = 3


def textured_pass(root, shifts, model="a", speed=30, angle=30, seed=1):
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    base = cv2.normalize(cv2.GaussianBlur(noise, (0, 0), 3), None, 0, 255, cv2.NORM_MINMAX)
    directory = root / f"{model}/speed_{speed:03d}_angle_{angle:02d}"
    directory.mkdir(parents=True, exist_ok=True)
    for index, dx in enumerate(shifts):
        Image.fromarray(np.roll(base, dx, axis=1)).save(directory / f"frame_{index:04d}.png")
    return directory


@pytest.fixture
def flow_world(tmp_path, monkeypatch):
    root = tmp_path / "data"
    textured_pass(root, [0, 3, 6])
    csv_path = write_csv(tmp_path / "flow.csv", [sample(frames=FRAMES)])
    calls = []
    real = cv2.calcOpticalFlowFarneback

    def spy(prev, nxt, flow, *args, **kwargs):
        calls.append({"shape": prev.shape, "dtype": prev.dtype, "kwargs": dict(kwargs), "args": args})
        return real(prev, nxt, flow, *args, **kwargs)

    monkeypatch.setattr(ds.cv2, "calcOpticalFlowFarneback", spy)
    return type("World", (), {"root": root, "csv": csv_path, "calls": calls, "tmp": tmp_path})


def flow_dataset(world, spec=None, **kwargs):
    spec = spec or ds.make_preprocessing_spec("flow", "imagenet", FRAMES, 24)
    return ds.SpeedDataset(world.csv, world.root, preprocessing_spec=spec, **kwargs)


@pytest.mark.parametrize("custom", [False, True])
def test_flow_parameters_values_and_saved_scale(flow_world, custom):
    spec = ds.make_preprocessing_spec("flow", "imagenet", FRAMES, 24)
    if custom:
        spec["flow"]["parameters"].update(winsize=21, levels=2, iterations=2, poly_n=7, poly_sigma=1.5)
    item = flow_dataset(flow_world, spec)[0]
    assert len(flow_world.calls) == FRAMES - 1
    for call in flow_world.calls:
        assert call["kwargs"] == (spec["flow"]["parameters"] if custom else ds.FARNEBACK)
        assert call["shape"] == (256, 256) and call["dtype"] == np.uint8
    assert item["frames"].shape == (FRAMES - 1, 2, 256, 256) and item["frames"].dtype == torch.float32
    if not custom:
        center = item["frames"][:, :, 64:192, 64:192].numpy() * ds.FLOW_SCALE
        assert center[:, 0].mean() == pytest.approx(3.0, abs=0.6)
        assert abs(center[:, 1].mean()) < 0.3
    spec["flow"]["scale"] = 5.0
    scaled = flow_dataset(flow_world, spec)[0]["frames"]
    assert torch.allclose(scaled * 5.0, item["frames"] * ds.FLOW_SCALE, atol=1e-5)


def cache_files(world, folder="_flow_cache"):
    return sorted((world.root / folder).rglob("*.npy"))


@pytest.mark.parametrize("custom", [False, True])
def test_flow_cache_is_atomic_and_reused_by_a_fresh_dataset(flow_world, custom):
    cache_dir = flow_world.tmp / "elsewhere" if custom else flow_world.root / "_flow_cache"
    first = flow_dataset(flow_world, cache_dir=cache_dir)[0]["frames"]
    (cache,) = cache_dir.rglob("*.npy")
    assert cache.parent == cache_dir / "a" / "speed_030_angle_30"
    again = flow_dataset(flow_world, cache_dir=cache_dir)[0]["frames"]
    assert len(flow_world.calls) == FRAMES - 1
    assert torch.equal(first, again)
    assert [p.name for p in cache.parent.iterdir()] == [cache.name]
    if custom:
        assert not (flow_world.root / "_flow_cache").exists()


@pytest.mark.parametrize("change", ["frames", "parameters"])
def test_flow_cache_invalidation(flow_world, change):
    spec = ds.make_preprocessing_spec("flow", "imagenet", FRAMES, 24)
    first = flow_dataset(flow_world, spec)[0]["frames"]
    if change == "frames":
        textured_pass(flow_world.root, [0, 3, 9])
        bump_mtime(flow_world.root / "a/speed_030_angle_30/frame_0002.png")
    else:
        spec["flow"]["parameters"]["winsize"] = 25
    second = flow_dataset(flow_world, spec)[0]["frames"]
    assert len(flow_world.calls) == 2 * (FRAMES - 1)
    assert len(cache_files(flow_world)) == 2
    if change == "frames":
        assert not torch.equal(first, second)
    flow_dataset(flow_world, spec)[0]
    assert len(flow_world.calls) == 2 * (FRAMES - 1)


def damage(path, kind):
    if kind == "garbage":
        path.write_bytes(b"this is definitely not a numpy file")
    elif kind == "empty":
        path.write_bytes(b"")                                          # np.load -> EOFError
    elif kind == "truncated":
        data = path.read_bytes()
        path.write_bytes(data[: len(data) // 3])
    elif kind == "float64":
        np.save(path, np.load(path).astype(np.float64))
    elif kind == "wrong_shape":
        np.save(path, np.zeros((1, 2, 256, 256), dtype=np.float32))
    elif kind == "nan":
        array = np.load(path)
        array[0, 0, 0, 0] = np.nan
        np.save(path, array)
    elif kind == "pickle":
        np.save(path, np.array([{"payload": 1}], dtype=object), allow_pickle=True)
    else:
        raise AssertionError(kind)


@pytest.mark.parametrize("kind", ["garbage", "empty", "truncated", "float64", "wrong_shape", "nan", "pickle"])
def test_damaged_flow_cache_is_recomputed_and_replaced(flow_world, kind):
    reference = flow_dataset(flow_world)[0]["frames"].clone()
    (cache,) = cache_files(flow_world)
    damage(cache, kind)
    calls_before = len(flow_world.calls)
    recovered = flow_dataset(flow_world)[0]["frames"]
    assert len(flow_world.calls) == calls_before + FRAMES - 1           # recomputed exactly once
    assert torch.equal(recovered, reference)
    repaired = np.load(cache, allow_pickle=False)                       # the entry on disk is valid again
    assert repaired.dtype == np.float32 and repaired.shape == (FRAMES - 1, 2, 256, 256)
    assert np.isfinite(repaired).all()
    assert [p.name for p in cache.parent.iterdir()] == [cache.name]    # no temp files left behind
    flow_dataset(flow_world)[0]
    assert len(flow_world.calls) == calls_before + FRAMES - 1           # and it is cached again


@pytest.mark.parametrize("cache_dir", ["a/cache", "."])
def test_cache_dir_must_not_live_inside_pass_or_model_folders(flow_world, cache_dir):
    with pytest.raises(ValueError, match="Flow cache must be separate"):
        flow_dataset(flow_world, cache_dir=flow_world.root / cache_dir)


@pytest.mark.parametrize("mode,size", [("RGB", 128), ("L", 256)])
def test_flow_loader_rejects_wrong_image_size_and_mode(flow_world, mode, size):
    Image.new(mode, (size, size)).save(flow_world.root / "a/speed_030_angle_30/frame_0001.png")
    with pytest.raises(ValueError, match="Expected"):
        flow_dataset(flow_world)[0]


# ---------- comparison filters raw metadata before touching artifacts ----------
def write_evaluation(run, split="test", fingerprint="f" * 64, version=ds.SAMPLE_FINGERPRINT_VERSION, mae=4.0,
                     extra=None):
    data = {"model_name": "resnet18_gru", "checkpoint": str(run / "best_model.pt"), "checkpoint_sha256": "c" * 64,
            "checkpoint_epoch": 2, "split": split, "dataset_dir": "d", "split_csv": "s.csv",
            "train_mean_speed_kmh": 60.0, "mean_baseline_mae_kmh": 25.0, "count": 4, "mae_kmh": mae,
            "rmse_kmh": mae + 1, "mape_percent": 5.0, "r2": 0.9, "max_error_kmh": 9.0,
            "mae_per_camera_angle": {"30": mae}, "mae_per_speed": {"40": mae}, "mae_per_model_name": {"m": mae},
            "sample_fingerprint": fingerprint, "sample_fingerprint_version": version, "frame_selection": "all",
            "dataset_identity": {"source": "metadata.csv", "sha256": "0" * 64}}
    data.update(extra or {})
    (run / f"evaluation_{split}.json").write_text(json.dumps(data), encoding="utf-8")


def full_run(root, name, **kwargs):
    run = root / name
    run.mkdir(parents=True)
    write_evaluation(run, **kwargs)
    (run / "training_config.json").write_text(json.dumps(
        {"pretrained": True}))
    (run / "metrics.csv").write_text("epoch,val_mae_kmh\n1,5.0\n2,3.0\n3,4.0\n")
    return run


def test_compare_summarizes_only_eligible_runs_and_ignores_unreadable_others(tmp_path):
    full_run(tmp_path, "good", mae=4.0, extra={"frame_selection": "first"})
    full_run(tmp_path, "better", mae=2.0, extra={"frame_selection": "middle"})
    for name, kwargs in [("val_only", {"split": "val"}), ("nofp", {"fingerprint": None}),
                         ("oldversion", {"version": 1})]:
        run = tmp_path / name
        run.mkdir()
        write_evaluation(run, **kwargs)  # no config/metrics: ineligible artifacts must never be opened
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "evaluation_test.json").write_text("{not json")
    with pytest.warns(UserWarning):
        compare_main(["--output-root", str(tmp_path), "--split", "test"])
    rows = list(csv.DictReader((tmp_path / "model_comparison_test.csv").open(newline="", encoding="utf-8")))
    assert [Path(r["run_dir"]).name for r in rows] == ["better", "good"]            # sorted by test MAE
    assert [float(r["mae_kmh"]) for r in rows] == [2.0, 4.0]
    assert all(float(r["best_validation_mae_kmh"]) == 3.0 and float(r["final_validation_mae_kmh"]) == 4.0
               and r["epochs_completed"] == "3" for r in rows)
    summaries = json.loads((tmp_path / "model_comparison_test.json").read_text())
    assert [s["run_dir"].rsplit(os.sep, 1)[-1] for s in summaries] == ["better", "good"]


def test_compare_splits_groups_by_fingerprint_and_errors_when_nothing_is_eligible(tmp_path):
    full_run(tmp_path, "one", fingerprint="1" * 64)
    full_run(tmp_path, "two", fingerprint="2" * 64, mae=1.0)
    with pytest.warns(UserWarning, match="Sample fingerprints differ"):
        compare_main(["--output-root", str(tmp_path), "--split", "test"])
    assert (tmp_path / f"model_comparison_test_{'1' * 64}.csv").is_file()
    assert (tmp_path / f"model_comparison_test_{'2' * 64}.csv").is_file()
    with pytest.raises(SystemExit):
        compare_main(["--output-root", str(tmp_path), "--split", "train"])


# ---------- static input (motion removed) ----------
@pytest.mark.parametrize("frames_count,middle", [(5, 2), (4, 2)])
def test_static_rgb_repeats_the_middle_frame(frames_count, middle):
    frames = torch.arange(frames_count, dtype=torch.float32).view(1, -1, 1, 1, 1).expand(2, -1, 3, 2, 2) + 0.5
    out = static_frames(frames, "rgb")
    assert out.shape == frames.shape and out.dtype == frames.dtype
    for t in range(frames_count):
        assert torch.equal(out[:, t], frames[:, middle])


def test_static_flow_is_zero_with_same_shape_and_dtype():
    flow = torch.randn(2, 4, 2, 3, 3)
    out = static_frames(flow, "flow")
    assert out.shape == flow.shape and out.dtype == flow.dtype and not out.any()


def test_static_mode_must_be_known():
    with pytest.raises(ValueError, match="Unsupported static"):
        static_frames(torch.zeros(1, 2, 3, 2, 2), "other")


def test_evaluate_static_input_feeds_the_model_the_middle_frame(monkeypatch):
    seen = []

    class Recorder(nn.Module):
        def forward(self, frames, angle):
            seen.append(frames.clone())
            return frames.mean(dim=(1, 2, 3, 4))

    frames = torch.arange(3, dtype=torch.float32).view(1, 3, 1, 1, 1).expand(2, 3, 1, 2, 2)
    meta = {"speed_kmh": [1.0, 2.0], "relative_pass_path": ["p0", "p1"], "model_name": ["a", "b"],
            "camera_angle_deg": [30.0, 30.0]}
    batch = {"frames": frames, "angle": torch.zeros(2), "meta": meta}
    monkeypatch.setattr(evaluate_module, "inverse_target", lambda x, **_: x)
    metrics, _ = evaluate(Recorder(), [batch], torch.device("cpu"), {}, 1.0, static_input="rgb")
    assert torch.equal(seen[0], frames[:, 1:2].expand_as(frames))
    assert metrics["count"] == 2


def test_compute_flow_of_identical_images_is_near_zero():
    image = np.random.default_rng(0).integers(0, 255, (32, 32, 3), dtype=np.uint8)
    flow = ds.compute_flow([image, image.copy(), image.copy()])
    assert flow.shape == (2, 2, 32, 32)
    assert np.abs(flow).max() < 0.1  # sub-pixel numerical noise only


@pytest.mark.parametrize("name,static,expected", [
    ("best_model.pt", False, "test"), ("best_model.pt", True, "test_static"),
    ("last_model.pt", False, "test_last_model"), ("last_model.pt", True, "test_last_model_static"),
])
def test_evaluation_suffix(name, static, expected):
    assert evaluation_suffix("test", Path(name), static_input=static) == expected


@pytest.mark.parametrize("selection", ["first", "middle", "last"])
def test_main_rejects_static_input_for_single_frame_before_writing(tmp_path, monkeypatch, selection):
    checkpoint = {"training_config": {}, "preprocessing_spec": {"frame_selection": selection, "mode": "rgb",
                                                                 "versions": {}}}
    monkeypatch.setattr(evaluate_module, "load_model", lambda path, device: (None, checkpoint))
    with pytest.raises(ValueError, match="multi-frame"):
        evaluate_module.main(["--run-dir", str(tmp_path), "--static-input", "--device", "cpu"])
    assert list(tmp_path.iterdir()) == []


def test_compare_excludes_static_evaluations(tmp_path):
    run = reliable_run(tmp_path, "r", ERRORS["a"])
    compare_main(["--output-root", str(tmp_path), "--split", "test"])
    before = (tmp_path / "model_comparison_test.csv").read_bytes()
    (run / "evaluation_test_static.json").write_text(json.dumps(
        json.loads((run / "evaluation_test.json").read_text()) | {"input_check": "static", "mae_kmh": 1.0}))
    with pytest.warns(UserWarning, match="input_check=static"):
        compare_main(["--output-root", str(tmp_path), "--split", "test"])
    assert (tmp_path / "model_comparison_test.csv").read_bytes() == before


# ---------- reliability ----------
def write_predictions(run, errors, baseline_errors, suffix="test", paths=None):
    paths = paths or [f"car/pass_{i:02d}" for i in range(len(errors))]
    rows = [{"relative_pass_path": p, "error_kmh": e, "mean_baseline_error_kmh": b}
            for p, e, b in zip(paths, errors, baseline_errors)]
    write_csv(run / f"predictions_{suffix}.csv", rows)


def reliable_run(root, name, errors, seed=0, baseline=20.0, paths=None):
    mae = float(np.mean(np.abs(errors)))
    run = full_run(root, name, mae=mae, extra={"mean_baseline_mae_kmh": baseline})
    (run / "training_config.json").write_text(json.dumps({"pretrained": True, "seed": seed}))
    write_predictions(run, errors, [baseline] * len(errors), paths=paths)
    return run


def summaries_for(root, split="test"):
    return load_summaries(sorted(root.glob("*/evaluation_*.json")), split)


ERRORS = {"a": [1.0, -2.0, 3.0, -1.0, 2.0, 0.5], "b": [4.0, -3.0, 5.0, -6.0, 2.0, 4.5],
          "c": [8.0, -9.0, 7.0, -6.0, 10.0, 8.5]}


@pytest.fixture
def three_runs(tmp_path):
    for name, errors in ERRORS.items():
        reliable_run(tmp_path, name, errors)
    return tmp_path


def test_reliability_is_deterministic(three_runs):
    summaries = summaries_for(three_runs)
    assert reliability(summaries, "test") == reliability(summaries, "test")


def test_reliability_identical_copy_has_zero_pair_delta(tmp_path):
    reliable_run(tmp_path, "x", ERRORS["a"])
    reliable_run(tmp_path, "y", ERRORS["a"])
    report = reliability(summaries_for(tmp_path), "test")
    assert len(report["pairs"]) == 1
    assert report["pairs"][0]["delta_mae_kmh"] == 0
    assert report["pairs"][0]["delta_ci95"] == [0.0, 0.0]


def test_reliability_run_statistics(three_runs):
    report = reliability(summaries_for(three_runs), "test")
    assert report["count"] == 6 and report["bootstrap"]["seed"] == 0
    for run in report["runs"]:
        low, high = run["mae_ci95"]
        assert low <= run["mae_kmh"] <= high
        assert low < high
        assert run["mae_kmh"] == pytest.approx(np.mean(np.abs(ERRORS[run["run"]])))
        assert run["delta_vs_baseline_kmh"] == pytest.approx(run["mae_kmh"] - 20.0)


def test_reliability_pairs_are_ordered_better_to_worse(three_runs):
    report = reliability(summaries_for(three_runs), "test")
    assert [(p["better_run"], p["worse_run"]) for p in report["pairs"]] == [("a", "b"), ("a", "c"), ("b", "c")]
    assert all(p["delta_mae_kmh"] <= 0 for p in report["pairs"])


def test_reliability_rejects_stale_predictions(three_runs):
    write_predictions(three_runs / "b", [1.0] * 6, [20.0] * 6)
    with pytest.raises(ValueError, match="stale"):
        reliability(summaries_for(three_runs), "test")


def test_reliability_rejects_different_pass_sets(tmp_path):
    reliable_run(tmp_path, "a", ERRORS["a"])
    reliable_run(tmp_path, "b", ERRORS["b"], paths=[f"car/other_{i}" for i in range(6)])
    with pytest.raises(ValueError, match="different pass set"):
        reliability(summaries_for(tmp_path), "test")


@pytest.mark.parametrize("seeds", [[42], [42, 43, 44]])
def test_seed_summary_statistics(tmp_path, seeds):
    maes = []
    for seed in seeds:
        errors = [e + (seed - 42) for e in ERRORS["a"]]
        reliable_run(tmp_path, f"run_{seed}", errors, seed=seed)
        maes.append(np.mean(np.abs(errors)))
    entry, = reliability(summaries_for(tmp_path), "test")["seed_summary"]
    assert entry["n"] == len(seeds) and entry["seeds"] == seeds
    assert entry["test_mae_mean"] == pytest.approx(np.mean(maes))
    assert entry["test_mae_min"] == pytest.approx(min(maes))
    assert entry["test_mae_max"] == pytest.approx(max(maes))
    expected_std = None if len(seeds) == 1 else pytest.approx(np.std(maes, ddof=1))
    assert entry["test_mae_std"] == expected_std


def test_compare_writes_reliability_report(three_runs):
    compare_main(["--output-root", str(three_runs), "--split", "test"])
    report = json.loads((three_runs / "model_reliability_test.json").read_text())
    assert len(report["runs"]) == 3 and len(report["pairs"]) == 3


def test_compare_skips_stale_reliability_but_writes_comparison(three_runs):
    write_predictions(three_runs / "b", [1.0] * 6, [20.0] * 6)
    with pytest.warns(UserWarning, match="Reliability skipped"):
        compare_main(["--output-root", str(three_runs), "--split", "test"])
    assert not (three_runs / "model_reliability_test.json").exists()
    assert (three_runs / "model_comparison_test.csv").is_file()
    assert (three_runs / "model_comparison_test.json").is_file()


def test_compare_skips_reliability_when_predictions_are_missing(three_runs):
    (three_runs / "b" / "predictions_test.csv").unlink()
    with pytest.warns(UserWarning, match="Reliability skipped"):
        compare_main(["--output-root", str(three_runs), "--split", "test"])
    assert not (three_runs / "model_reliability_test.json").exists()
    assert (three_runs / "model_comparison_test.json").is_file()
