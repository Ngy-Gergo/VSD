import csv
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from conftest import (SPLIT_ROWS, build_pipeline_dataset, fake_manifest, pass_row, sample,
                      train_argv, write_frames, write_csv)

from src.training import dataset as ds
from src.training import evaluate as evaluation_module
from src.training import train as training_module
from src.training.compare_models import summarize_run
from src.training.evaluate import checkpoint_sha256, evaluation_suffix, load_model
from src.training.model import build_model, dataset_options
from src.training.train import (
    build_loader, build_optimizer, create_run_dir, parse_args, save_checkpoint, save_json,
    unfreeze_last_stage,
)


def test_dataset_timing_from_csv_and_config(tmp_path):
    path = write_csv(tmp_path / "train.csv", [sample()])
    dataset = ds.SpeedDataset(path, tmp_path)
    assert dataset.fps == 24 and dataset.frames_per_pass == 3
    assert len(dataset.frame_paths(dataset.rows[0])) == 3
    row = sample()
    del row["fps"], row["frames_per_pass"]
    path = write_csv(path, [row])
    with pytest.raises(ValueError, match="must provide fps"):
        ds.SpeedDataset(path, tmp_path)
    dataset = ds.SpeedDataset(path, tmp_path, fps=60, frames_per_pass=7)
    assert dataset.fps == 60 and len(dataset.frame_paths(dataset.rows[0])) == 7


@pytest.mark.parametrize("field,value", [("fps", 25), ("frames_per_pass", 4)])
def test_inconsistent_split_timing_rejected(tmp_path, field, value):
    first, second = sample(), sample(speed=40)
    second[field] = value
    path = write_csv(tmp_path / "train.csv", [first, second])
    with pytest.raises(ValueError, match=field):
        ds.SpeedDataset(path, tmp_path)


@pytest.mark.parametrize("selection,index", [("first", 0), ("middle", 1), ("last", 2)])
def test_saved_preprocessing_values_override_current_defaults(tmp_path, monkeypatch, selection, index):
    path = write_csv(tmp_path / "test.csv", [sample()])
    spec = ds.make_preprocessing_spec("rgb", "imagenet", 3, 24, selection)
    spec["rgb"].update(scale=128.0, mean=[0.25] * 3, std=[0.5] * 3)
    spec["angle"]["scale"] = 60.0
    monkeypatch.setattr(ds, "RGB_NORMALIZATION", {})
    dataset = ds.SpeedDataset(path, tmp_path, preprocessing_spec=spec)
    selected_frame = dataset.frame_paths(dataset.rows[0])[0]
    assert selected_frame.name == f"frame_{index:04d}.png"
    selected_frame.parent.mkdir(parents=True)
    Image.new("RGB", (256, 256), (128, 128, 128)).save(selected_frame)
    # Only the selected PNG exists: other frames must never be opened.
    item = dataset[0]
    assert item["frames"].shape == (1, 3, 256, 256)
    assert torch.allclose(item["frames"], torch.full_like(item["frames"], 1.5))
    assert item["angle"].item() == 0.5
    assert dataset.preprocessing_spec == spec
    with pytest.raises(ValueError, match="fps"):
        ds.SpeedDataset(write_csv(path, [sample(fps=30)]), tmp_path, preprocessing_spec=spec)


@pytest.mark.parametrize("frames,indices", [(1, (0, 0, 0)), (4, (0, 2, 3)), (5, (0, 2, 4))])
def test_single_frame_loader_selection_and_saved_spec(tmp_path, frames, indices):
    path = write_csv(tmp_path / "test.csv", [sample(frames=frames)])
    fingerprints = set()
    write_csv(tmp_path / "metadata.csv", [sample(frames=frames)])
    write_frames(tmp_path, [sample(frames=frames)])
    for selection, index in zip(("first", "middle", "last"), indices):
        loader = build_loader(tmp_path, path, "single_frame", 1, frame_selection=selection)
        dataset = loader.dataset
        assert dataset.preprocessing_spec["frame_selection"] == selection
        assert [p.name for p in dataset.frame_paths(dataset.rows[0])] == [f"frame_{index:04d}.png"]
        restored = build_loader(tmp_path, path, "single_frame", 1,
                                preprocessing_spec=dataset.preprocessing_spec).dataset
        assert restored.frame_paths(restored.rows[0]) == dataset.frame_paths(dataset.rows[0])
        fingerprints.add(ds.sample_fingerprint(dataset.rows, tmp_path))
    assert len(fingerprints) == 1  # Controls share the same rendered sample set.


@pytest.mark.parametrize("selection", ["first", "middle", "last"])
def test_flow_rejects_single_frame_selection(tmp_path, selection):
    path = write_csv(tmp_path / "test.csv", [sample()])
    with pytest.raises(ValueError, match="frame_selection=all"):
        ds.SpeedDataset(path, tmp_path, mode="flow", frame_selection=selection)


def test_last_stage_unfreezing_and_parameter_groups():
    model = build_model("single_frame", pretrained=False)
    args = SimpleNamespace(lr=1e-3, backbone_lr=1e-5, weight_decay=1e-4,
                           freeze_backbone=True, unfreeze_last_stage_epoch=2)
    optimizer = build_optimizer(model, args)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=3)
    assert [group["name"] for group in optimizer.param_groups] == ["head", "backbone_last_stage"]
    assert optimizer.param_groups[1]["lr"] == 0
    unfreeze_last_stage(model, optimizer, scheduler, args.backbone_lr)
    assert optimizer.param_groups[1]["lr"] == 1e-5
    assert scheduler.base_lrs[1] == 1e-5
    model.train()
    assert all(parameter.requires_grad for parameter in model.backbone.layer4.parameters())
    assert not any(parameter.requires_grad for parameter in model.backbone.layer3.parameters())
    assert not model.backbone.layer4[0].bn1.training
    head_ids = {id(parameter) for parameter in optimizer.param_groups[0]["params"]}
    stage_ids = {id(parameter) for parameter in optimizer.param_groups[1]["params"]}
    assert not head_ids & stage_ids
    assert stage_ids == {id(parameter) for parameter in model.backbone.layer4.parameters()}


def test_video_model_shape_and_default_backbone_freezing():
    model = build_model("r2plus1d_18", pretrained=False, frames_per_pass=3)
    model.train()
    assert not any(p.requires_grad for p in model.backbone.parameters())
    assert all(not m.training for m in model.backbone.modules()
               if isinstance(m, nn.modules.batchnorm._BatchNorm))
    assert all(p.requires_grad for p in model.head.parameters())
    model.eval()
    with torch.inference_mode():
        output = model(torch.zeros(2, 3, 3, 32, 32), torch.zeros(2, 1))
    assert output.shape == (2,) and torch.isfinite(output).all()


@pytest.mark.parametrize("name,kwargs,shape", [
    ("flow_cnn", {"frames_per_pass": 3}, (2, 2, 2, 32, 32)),
    ("single_frame", {}, (2, 1, 3, 32, 32)),
    ("resnet18_gru", {"frames_per_pass": 3}, (2, 3, 3, 32, 32)),
])
def test_model_freezing_and_checkpoint_round_trip(tmp_path, name, kwargs, shape):
    torch.manual_seed(3)
    model = build_model(name, pretrained=False, **kwargs)
    if hasattr(model, "backbone"):
        model.train()
        assert not any(p.requires_grad for p in model.backbone.parameters())
        assert all(not m.training for m in model.backbone.modules()
                   if isinstance(m, nn.modules.batchnorm._BatchNorm))
        assert all(p.requires_grad for p in model.head.parameters())
        if name == "resnet18_gru":
            assert all(p.requires_grad for p in model.gru.parameters())
    args = SimpleNamespace(lr=1e-3, backbone_lr=1e-5, weight_decay=1e-4,
                           freeze_backbone=False, unfreeze_last_stage_epoch=None)
    optimizer = build_optimizer(model, args)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    optimizer.step()
    scheduler.step()
    # Perturb every tensor (including BatchNorm running stats) so equality is not a default-init accident.
    with torch.no_grad():
        generator = torch.Generator().manual_seed(11)
        for tensor in model.state_dict().values():
            if tensor.is_floating_point():
                tensor.add_(torch.randn(tensor.shape, generator=generator) * 0.05)
    spec = ds.make_preprocessing_spec("flow" if name == "flow_cnn" else "rgb", "imagenet", 3, 24,
                                      "all" if name != "single_frame" else "first")
    spec["target_normalization"] = {"center": 70.0, "scale": 25.0}
    membership = {"train": {"model_names": ["a"], "model_dirs": ["x"], "pass_list_sha256": "0" * 64},
                  "val": {"model_names": ["b"], "model_dirs": ["y"], "pass_list_sha256": "1" * 64}}
    config = {"model": name, "preprocessing_spec": spec, "train_mean_speed_kmh": 72.5,
              "split_membership": membership}
    path = tmp_path / "last_model.pt"
    save_checkpoint(path, model, optimizer, scheduler, scaler, config, 4, 2.5)
    restored, checkpoint = load_model(path, torch.device("cpu"))
    assert checkpoint["preprocessing_spec"] == spec
    assert checkpoint["train_mean_speed_kmh"] == checkpoint["training_config"]["train_mean_speed_kmh"] == 72.5
    assert checkpoint["target_normalization"] == spec["target_normalization"]
    assert checkpoint["split_membership"] == membership
    assert checkpoint["epoch"] == 4 and checkpoint["val_mae_kmh"] == 2.5
    assert checkpoint["model_name"] == name
    assert checkpoint["scheduler_state_dict"]["last_epoch"] == 1
    assert checkpoint["optimizer_state_dict"]["param_groups"][0]["lr"] == optimizer.param_groups[0]["lr"]
    if name == "flow_cnn":
        assert restored.features[0].in_channels == 4
    original_state, restored_state = model.state_dict(), restored.state_dict()
    assert original_state.keys() == restored_state.keys()
    for key in original_state:
        assert torch.equal(original_state[key], restored_state[key]), key   # bit-for-bit, not allclose
    assert not restored.training
    generator = torch.Generator().manual_seed(5)
    frames, angle = torch.randn(shape, generator=generator), torch.rand(2, 1, generator=generator)
    model.eval()
    with torch.inference_mode():
        output = model(frames, angle)
        assert output.shape == (2,) and torch.isfinite(output).all()
        assert torch.equal(output, restored(frames, angle))


def test_legacy_checkpoint_without_preprocessing_is_rejected(tmp_path):
    path = tmp_path / "legacy.pt"
    torch.save({"model_name": "flow_cnn"}, path)
    with pytest.raises(ValueError, match="no versioned preprocessing spec"):
        load_model(path, torch.device("cpu"))


def test_fingerprint_independent_of_split_csv_order_and_numeric_format(tmp_path, fp_rows):
    rows = fp_rows
    fingerprint = ds.sample_fingerprint(rows, tmp_path)
    assert fingerprint == ds.sample_fingerprint(list(reversed(rows)), tmp_path)
    reformatted = [dict(row, **{key: f"{row[key]:.1f}" for key in
                               ("speed_kmh", "camera_angle_deg", "fps", "frames_per_pass")}) for row in rows]
    assert fingerprint == ds.sample_fingerprint(reformatted, tmp_path)


@pytest.mark.parametrize("field,value", [("speed_kmh", 31), ("relative_pass_path", "b/pass"),
                                        ("camera_angle_deg", 45), ("fps", 30), ("frames_per_pass", 5)])
def test_fingerprint_depends_on_all_sample_metadata(tmp_path, fp_rows, field, value):
    rows = fp_rows
    write_frames(tmp_path, [*rows, {"relative_pass_path": "b/pass", "frames_per_pass": 5},
                            {"relative_pass_path": "a/speed_030_angle_30", "frames_per_pass": 5}])
    changed = [dict(row) for row in rows]
    changed[0][field] = value
    assert ds.sample_fingerprint(rows, tmp_path) != ds.sample_fingerprint(changed, tmp_path)


def test_dataset_identity_falls_back_to_metadata_bytes(tmp_path, fp_rows):
    rows, metadata = fp_rows, tmp_path / "metadata.csv"
    assert ds.dataset_identity(tmp_path) == {
        "source": "metadata.csv", "sha256": hashlib.sha256(metadata.read_bytes()).hexdigest()}
    first = ds.sample_fingerprint(rows, tmp_path)
    metadata.write_bytes(metadata.read_bytes() + b"\n")
    assert ds.sample_fingerprint(rows, tmp_path) != first


def test_dataset_identity_prefers_manifest_and_is_canonical(tmp_path, fp_rows):
    rows, metadata = fp_rows, tmp_path / "metadata.csv"
    manifest_path = tmp_path / "generation_manifest.json"
    save_json(manifest_path, fake_manifest())
    identity = ds.dataset_identity(tmp_path, rows)
    assert identity["source"] == "generation_manifest.json"
    first = ds.sample_fingerprint(rows, tmp_path)
    # metadata bytes, manifest formatting/key order and unrelated bookkeeping do not matter
    metadata.write_bytes(metadata.read_bytes() + b"\n")
    manifest = fake_manifest()
    manifest["passage_phase"] = {"by_angle_deg": {"30": {"x": 1}}}
    manifest_path.write_text(json.dumps(dict(reversed(list(manifest.items()))), indent=4), encoding="utf-8")
    assert ds.sample_fingerprint(rows, tmp_path) == first
    metadata.unlink()
    assert ds.dataset_identity(tmp_path, rows)["source"] == "generation_manifest.json"


def test_dataset_identity_is_split_scoped(tmp_path):
    rows_a = [sample("a")]
    rows_b = [sample("b")]
    save_json(tmp_path / "generation_manifest.json", fake_manifest())
    id_a, id_b = ds.dataset_identity(tmp_path, rows_a), ds.dataset_identity(tmp_path, rows_b)
    assert id_a != id_b
    # changing a model outside the split leaves the split identity untouched
    changed = fake_manifest()
    changed["models"]["b"]["sha256"] = "f" * 64
    save_json(tmp_path / "generation_manifest.json", changed)
    assert ds.dataset_identity(tmp_path, rows_a) == id_a
    assert ds.dataset_identity(tmp_path, rows_b) != id_b
    # without rows the whole manifest model set is used
    assert ds.dataset_identity(tmp_path) != ds.dataset_identity(tmp_path, rows_a)


@pytest.mark.parametrize("path,value", [
    (("invariant_config", "fps"), 60), (("generator_version",), 4),
    (("models", "a", "sha256"), "e" * 64), (("models", "a", "model_yaw_deg"), 90),
    (("models", "a", "dependencies"), [{"file": "t.png", "sha256": "0" * 64}]),
])
def test_dataset_identity_tracks_render_provenance(tmp_path, path, value):
    save_json(tmp_path / "generation_manifest.json", fake_manifest())
    first = ds.dataset_identity(tmp_path, [sample()])
    manifest = fake_manifest()
    target = manifest
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    save_json(tmp_path / "generation_manifest.json", manifest)
    assert ds.dataset_identity(tmp_path, [sample()]) != first


def test_dataset_identity_requires_manifest_or_metadata(tmp_path):
    write_frames(tmp_path, [sample()])
    with pytest.raises(FileNotFoundError):
        ds.sample_fingerprint([sample()], tmp_path)


@pytest.mark.parametrize("change", ["phase", "first_position", "render_settings", "bytes_only", "missing"])
def test_fingerprint_binds_ground_truth_content_and_passage_position(tmp_path, fp_rows, change):
    rows = fp_rows
    truth_path = tmp_path / rows[0]["relative_pass_path"] / "ground_truth.json"
    truth = {"passage_phase": {"fraction": 0.2, "first_y_m": -10.0},
             "frames": [{"car_position_m": [1.75, -10.0, 0.0]}], "render_samples": 16}
    save_json(truth_path, truth)
    first = ds.sample_fingerprint(rows, tmp_path)
    if change == "phase":
        truth["passage_phase"]["fraction"] = 0.8
    elif change == "first_position":
        truth["frames"][0]["car_position_m"][1] = -12.0
    elif change == "render_settings":
        truth["render_samples"] = 32
    save_json(truth_path, truth)
    if change == "bytes_only":
        truth_path.write_bytes(truth_path.read_bytes() + b"\n")
    elif change == "missing":
        truth_path.unlink()
    assert ds.sample_fingerprint(rows, tmp_path) != first


def test_fingerprint_is_independent_of_dataset_location(tmp_path):
    rows = [sample()]
    fingerprints = []
    for name in ("original", "relocated"):
        root = tmp_path / name
        root.mkdir()
        write_csv(root / "metadata.csv", rows)
        write_frames(root, rows)
        truth_path = root / rows[0]["relative_pass_path"] / "ground_truth.json"
        save_json(truth_path, {"frames": [{"car_position_m": [1.75, -10.0, 0.0]}]})
        fingerprints.append(ds.sample_fingerprint(rows, root))
    assert fingerprints[0] == fingerprints[1]


def test_checkpoint_output_names_and_hash(tmp_path):
    assert evaluation_suffix("test", Path("best_model.pt")) == "test"
    assert evaluation_suffix("val", Path("best_model.pt")) == "val"
    assert evaluation_suffix("test", Path("last_model.pt")) == "test_last_model"
    path = tmp_path / "checkpoint.pt"
    path.write_bytes(b"abc")
    assert checkpoint_sha256(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(1, 1)

    def forward(self, frames, angle):
        assert frames.shape[1] == 1
        return self.head(angle).squeeze(-1)


@pytest.mark.parametrize("selection", ["first", "middle", "last"])
@pytest.mark.parametrize("provenance", ["generation_manifest.json", "metadata.csv"])
def test_single_frame_train_evaluate_records_provenance_and_selection(tmp_path, monkeypatch, selection, provenance):
    build_pipeline_dataset(tmp_path, provenance)
    monkeypatch.setattr(training_module, "build_model", lambda *args, **kwargs: TinyModel())
    monkeypatch.setattr(evaluation_module, "build_model", lambda *args, **kwargs: TinyModel())
    # Exercise the real CLI, loaders, epoch, checkpoint serialization and evaluation.
    training_module.main(train_argv(tmp_path, selection=selection))
    run_dir = tmp_path / "runs" / "control"  # explicit --run-name is used verbatim
    config = json.loads((run_dir / "training_config.json").read_text(encoding="utf-8"))
    spec = config["preprocessing_spec"]
    train_rows, test_rows = SPLIT_ROWS["train"], SPLIT_ROWS["test"]
    assert config["frame_selection"] == spec["frame_selection"] == selection
    assert config["dataset_options"]["frame_selection"] == selection
    assert config["dataset_identity"] == ds.dataset_identity(tmp_path, train_rows)
    assert config["sample_fingerprint_version"] == ds.SAMPLE_FINGERPRINT_VERSION == 4
    assert config["train_sample_fingerprint"] == ds.sample_fingerprint(train_rows, tmp_path)
    # the training mean is the mean of the TRAIN labels only (30, 50, 100), never val/test
    assert config["train_mean_speed_kmh"] == 60.0
    assert set(config["split_membership"]) == {"train", "val", "test"}
    assert config["split_membership"]["train"]["model_names"] == [os.path.normcase("a")]
    assert config["split_membership"]["test"]["model_names"] == [os.path.normcase("c")]
    evaluation_module.main(["--run-dir", str(run_dir), "--device", "cpu", "--batch-size", "1"])
    evaluation_path = run_dir / "evaluation_test.json"
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    assert evaluation["dataset_identity"] == ds.dataset_identity(tmp_path, test_rows)
    assert evaluation["sample_fingerprint_version"] == ds.SAMPLE_FINGERPRINT_VERSION == 4
    assert evaluation["sample_fingerprint"] == ds.sample_fingerprint(test_rows, tmp_path)
    assert evaluation["sample_fingerprint"] != config["train_sample_fingerprint"]
    assert evaluation["frame_selection"] == selection
    assert evaluation["preprocessing_spec"] == spec
    summary = summarize_run(evaluation_path)
    assert summary["dataset_identity"] == evaluation["dataset_identity"]
    assert summary["frame_selection"] == selection

    with (run_dir / "predictions_test.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    speeds = np.array([float(r["speed_kmh"]) for r in rows])
    predicted = np.array([float(r["predicted_kmh"]) for r in rows])
    errors = predicted - speeds
    assert sorted(speeds) == [120.0, 150.0]            # exactly the test split, nothing from train/val
    assert evaluation["count"] == 2
    assert evaluation["mae_kmh"] == pytest.approx(np.abs(errors).mean())
    assert evaluation["rmse_kmh"] == pytest.approx(np.sqrt((errors ** 2).mean()))
    assert evaluation["max_error_kmh"] == pytest.approx(np.abs(errors).max())
    assert evaluation["r2"] == pytest.approx(1 - (errors ** 2).sum() / ((speeds - speeds.mean()) ** 2).sum())
    assert evaluation["train_mean_speed_kmh"] == 60.0
    assert evaluation["mean_baseline_mae_kmh"] == pytest.approx(75.0)   # |60-120| and |60-150|
    assert all(float(r["mean_baseline_kmh"]) == 60.0 for r in rows)
    assert [float(r["mean_baseline_error_kmh"]) for r in rows] == [60.0 - s for s in speeds]
    by_speed = evaluation["mae_per_speed"]
    assert set(by_speed) == {"120", "150"}
    for row in rows:
        assert by_speed[f"{float(row['speed_kmh']):g}"] == pytest.approx(abs(float(row["error_kmh"])))
    assert set(evaluation["mae_per_camera_angle"]) == {"30", "60"}
    assert evaluation["mae_per_model_name"] == {"c": pytest.approx(np.abs(errors).mean())}
    # validation labels (200 km/h) must not have leaked into anything reported for test
    assert evaluation["split"] == "test" and evaluation["mean_baseline_mae_kmh"] != pytest.approx(
        np.mean([abs(np.mean([30, 50, 100, 200]) - s) for s in (120, 150)]))

    if provenance == "metadata.csv" and selection == "first":
        write_csv(tmp_path / "test.csv", [pass_row("a", 70, 30)])                # a car the checkpoint trained on
        with pytest.raises(ValueError, match="overlaps checkpoint train cars"):
            evaluation_module.main(["--run-dir", str(run_dir), "--device", "cpu"])
        write_csv(tmp_path / "test.csv", [pass_row("b", 70, 30)])                # a car it validated on
        with pytest.raises(ValueError, match="overlaps checkpoint val cars"):
            evaluation_module.main(["--run-dir", str(run_dir), "--device", "cpu"])


@pytest.mark.parametrize("source,target", [("train", "val"), ("train", "test"), ("val", "test")])
@pytest.mark.parametrize("kind", ["model", "pass"])
def test_cli_leakage_rejected_before_creating_a_run(tmp_path, monkeypatch, source, target, kind):
    splits = {name: [dict(row) for row in rows] for name, rows in SPLIT_ROWS.items()}
    row = splits[source][0]
    splits[target].append(pass_row(row["model_name"], 70, 30) if kind == "model" else dict(row))
    build_pipeline_dataset(tmp_path, splits=splits)
    monkeypatch.setattr(training_module, "build_model", lambda *args, **kwargs: TinyModel())
    key = "model_name" if kind == "model" else "relative_pass_path"
    with pytest.raises(ValueError, match=f"splits overlap on {key}"):
        training_module.main(train_argv(tmp_path))
    assert not (tmp_path / "runs").exists()


@pytest.mark.skipif(os.path.normcase("A") == "A", reason="case-insensitive file systems only")
@pytest.mark.parametrize("pair", [("train", "val"), ("train", "test"), ("val", "test")])
def test_case_variants_of_the_same_car_are_a_leak_on_case_insensitive_systems(tmp_path, monkeypatch, pair):
    splits = {name: [dict(r) for r in rows] for name, rows in SPLIT_ROWS.items()}
    first = splits[pair[0]][0]["model_name"]
    splits[pair[1]].append(pass_row(first.upper(), 77, 30))        # "A" vs "a"
    for rows in splits.values():
        for row in rows:
            (tmp_path / row["model_name"]).mkdir(exist_ok=True)
    for name, rows in splits.items():
        write_csv(tmp_path / f"{name}.csv", rows)
    monkeypatch.setattr(training_module, "build_model", lambda *args, **kwargs: TinyModel())
    with pytest.raises(ValueError, match="splits overlap on model_name"):
        training_module.main(train_argv(tmp_path))


@pytest.mark.parametrize("selection", ["first", "middle", "last"])
def test_single_frame_cli_and_run_names(tmp_path, selection):
    args = parse_args(["--model", "single_frame", "--frame-index", selection])
    assert args.frame_selection == selection
    assert dataset_options(args.model, args.frame_selection)["frame_selection"] == selection
    assert create_run_dir(tmp_path, args.model, frame_selection=selection).name == f"single_frame_{selection}_run_001"
    assert create_run_dir(tmp_path, args.model, frame_selection=selection).name == f"single_frame_{selection}_run_002"
    # an explicit run name is the final folder name; only auto names carry the selection
    assert create_run_dir(tmp_path, args.model, "control", selection).name == "control"
    with pytest.raises(FileExistsError):
        create_run_dir(tmp_path, args.model, "control", selection)


@pytest.mark.parametrize("argv", [["--model", "single_frame", "--frame-index", "all"],
                                 ["--model", "resnet18_gru", "--frame-index", "middle"],
                                 ["--model", "flow_cnn", "--frame-index", "first"]])
def test_invalid_frame_index_cli_rejected(argv):
    with pytest.raises(SystemExit):
        parse_args(argv)
