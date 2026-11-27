import argparse
import csv
import hashlib
import math
import importlib
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[1]
GEN_DIR = ROOT / "src" / "generation"
FAKE_MODULES = ("bpy", "mathutils", "bpy_extras", "bpy_extras.object_utils")
LOCAL_MODULES = ("generate_dataset", "blender_scene", "metadata_writer", "model_utils",
                 "normalization_utils", "normalize_models", "generation_config", "pass_sampling",
                 "dataset_manifest", "dataset_safety")


@pytest.fixture(scope="session")
def gen():
    """generate_dataset imported with a minimal fake bpy/mathutils/bpy_extras."""
    saved = {name: sys.modules.get(name) for name in FAKE_MODULES + LOCAL_MODULES}
    fake_bpy = MagicMock(name="bpy")
    fake_math = types.ModuleType("mathutils")
    fake_math.Vector = lambda *a: a[0] if len(a) == 1 else a
    fake_math.Euler = lambda values: tuple(values)

    class Matrix:
        @staticmethod
        def Rotation(angle, size, axis):
            import numpy as np
            c, s = np.cos(angle), np.sin(angle)
            return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    fake_math.Matrix = Matrix
    fake_extras = types.ModuleType("bpy_extras")
    fake_utils = types.ModuleType("bpy_extras.object_utils")
    fake_utils.world_to_camera_view = MagicMock()
    fake_extras.object_utils = fake_utils
    sys.modules.update({"bpy": fake_bpy, "mathutils": fake_math,
                        "bpy_extras": fake_extras, "bpy_extras.object_utils": fake_utils})
    for name in LOCAL_MODULES:
        sys.modules.pop(name, None)
    sys.path.insert(0, str(GEN_DIR))
    try:
        module = importlib.import_module("generate_dataset")
        module.fake_bpy = fake_bpy
        yield module
    finally:
        sys.path.remove(str(GEN_DIR))
        for name, mod in saved.items():
            if mod is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = mod


@pytest.fixture
def metadata_writer(gen):
    return sys.modules["metadata_writer"]


@pytest.fixture
def blender_scene(gen):
    return sys.modules["blender_scene"]


@pytest.fixture
def model_utils(gen):
    return sys.modules["model_utils"]


@pytest.fixture
def normalization_utils(gen):
    return importlib.import_module("normalization_utils")


@pytest.fixture
def normalize_models(gen):
    return importlib.import_module("normalize_models")


def make_pass(dataset, model, speed, angle, frames=5, fps=30, height=5.0,
              visible=True, extra=None, image_size=4):
    """Create one valid pass folder with real tiny PNGs and a consistent ground_truth.json."""
    pass_dir = Path(dataset) / model / f"speed_{speed:03d}_angle_{angle:02d}"
    pass_dir.mkdir(parents=True, exist_ok=True)
    step = speed / 3.6 / fps
    items = []
    for i in range(frames):
        (pass_dir / f"frame_{i:04d}.png").write_bytes(png_bytes(image_size))
        items.append({"file": f"frame_{i:04d}.png", "frame_index": i, "time_s": i / fps,
                      "car_position_m": [1.75, -10 + i * step, 0.0]})
    data = {"model_name": model, "speed_kmh": speed, "speed_mps": speed / 3.6,
            "camera_angle_deg": angle, "camera_height_m": height, "fps": fps,
            "frames_per_pass": frames, "frames": items, "fully_visible": visible,
            "image_size": image_size,
            "generation_config": {"fps": fps, "frames_per_pass": frames,
                                  "lane_offset_m": 1.75, "image_size": image_size}}
    if extra:
        data.update(extra)
    (pass_dir / "ground_truth.json").write_text(json.dumps(data), encoding="utf-8")
    return pass_dir, data


def model_record(model):
    """A manifest model entry accepted by dataset_common.read_manifest."""
    import hashlib
    sha = hashlib.sha256(model.encode()).hexdigest()
    return {"file": f"{model}.glb", "sha256": sha,
            "normalization": {"normalizer_version": 1, "source_sha256": hashlib.sha256(b"src" + model.encode()).hexdigest(),
                              "output_sha256": sha,
                              "normalization_config": {"car_length_m": 4.5, "cleanup": {"tiny_extent_m": 0.05}}}}


def write_manifest(dataset, models, version=6, frames=5, fps=30, image_size=4):
    manifest = {"generator": "VSD-generate_dataset", "generator_version": version,
                "invariant_config": {"fps": fps, "frames_per_pass": frames,
                                     "lane_offset_m": 1.75, "image_size": image_size},
                "models": {m: model_record(m) for m in sorted(models)}}
    (Path(dataset) / "generation_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def provenance(model, version=6):
    record = model_record(model)
    return {"generator_version": version, "model_sha256": record["sha256"],
            "normalization": record["normalization"]}


def write_metadata(dataset, rows):
    cols = ["relative_pass_path", "model_name", "speed_kmh", "camera_angle_deg",
            "camera_height_m", "fps", "frames_per_pass", "fully_visible"]
    with (Path(dataset) / "metadata.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def build_dataset(dataset, specs, manifest=False, **kw):
    """specs: iterable of (model, speed, angle[, visible]); writes passes and metadata.csv.

    With manifest=True a generation_manifest.json and matching provenance fields are written too.
    """
    rows = []
    specs = list(specs)
    if manifest:
        write_manifest(dataset, {spec[0] for spec in specs}, frames=kw.get("frames", 5),
                       fps=kw.get("fps", 30), image_size=kw.get("image_size", 4))
    for spec in specs:
        model, speed, angle = spec[:3]
        visible = spec[3] if len(spec) > 3 else True
        extra = provenance(model) if manifest else None
        make_pass(dataset, model, speed, angle, visible=visible, extra=extra, **kw)
        rows.append({"relative_pass_path": f"{model}/speed_{speed:03d}_angle_{angle:02d}",
                     "model_name": model, "speed_kmh": speed, "camera_angle_deg": angle,
                     "camera_height_m": 5.0, "fps": kw.get("fps", 30),
                     "frames_per_pass": kw.get("frames", 5),
                     "fully_visible": str(visible).lower()})
    write_metadata(dataset, rows)
    return rows


@pytest.fixture
def dataset(tmp_path):
    d = tmp_path / "ds"
    d.mkdir()
    return d


def make_glb(path, **fields):
    """Write a minimal VALID binary glTF (header + padded JSON chunk)."""
    import struct
    document = {"asset": {"version": "2.0"}}
    document.update(fields)
    payload = json.dumps(document, separators=(",", ":")).encode("utf-8")
    payload += b" " * (-len(payload) % 4)
    total = 20 + len(payload)
    Path(path).write_bytes(struct.pack("<4sIIII", b"glTF", 2, total, len(payload), 0x4E4F534A) + payload)
    return Path(path)


def make_alias(kind, link, target):
    """Real symlink or NTFS junction, skipping when the requested kind is unavailable."""
    import os
    import subprocess
    if kind == "symlink":
        try:
            os.symlink(target, link, target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip("symlink creation is not permitted here")
    else:
        if sys.platform != "win32":
            pytest.skip("junctions exist only on Windows")
        result = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True, text=True)
        if result.returncode:
            pytest.skip(f"mklink /J failed: {result.stdout}{result.stderr}")


def png_chunk(kind, data):
    import struct
    import zlib
    body = kind + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))


def png_custom(width, height=None, raw=None, color_type=2, bit_depth=8, interlace=0, idat_parts=1,
               extra_before_idat=(), after_iend=b"", filter_byte=0, compress=True):
    """Hand-built PNG with correct CRCs; `raw` is the uncompressed scanline stream (or generated)."""
    import struct
    import zlib
    height = width if height is None else height
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(color_type, 3)
    row_size = 1 + width * channels * max(1, bit_depth // 8)
    if raw is None:
        raw = (bytes([filter_byte]) + bytes([37]) * (row_size - 1)) * height
    stream = zlib.compress(raw) if compress else raw
    size = max(1, -(-len(stream) // idat_parts))
    parts = [stream[i:i + size] for i in range(0, len(stream), size)] or [b""]
    return (b"\x89PNG\r\n\x1a\n"
            + png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, interlace))
            + b"".join(extra_before_idat)
            + b"".join(png_chunk(b"IDAT", part) for part in parts)
            + png_chunk(b"IEND", b"") + after_iend)


def png_bytes(size=4, color_type=2, bit_depth=8):
    """A genuinely valid RGB PNG: correct signature, CRCs and an exactly sized scanline stream."""
    return png_custom(size, color_type=color_type, bit_depth=bit_depth)


ALIAS_KINDS = ["symlink", "junction"]


def edit_json(path, mutate):
    """Mutate an existing JSON document and publish it back to the same path."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    mutate(data)
    path.write_text(json.dumps(data), encoding="utf-8")
    return data


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


# Generation builders are shared by the logic and destructive-operation tests.
CLEANUP = {"planar_height_m": 0.02, "planar_area_m2": 0.5, "tiny_extent_m": 0.05,
           "ground_margin_m": 0.05, "detached_margin_m": 0.05}
# Per-quadrant wheel contact gaps that are all within the 15 mm on-ground tolerance.
GAPS_OK = {"rear_negative_x": 0.003, "rear_positive_x": -0.011, "front_negative_x": 0.0, "front_positive_x": 0.015}


def args(**over):
    base = dict(config=ROOT / "configs" / "generation_config.json", speeds=None, angles=None)
    base.update(over)
    return argparse.Namespace(**base)


@pytest.fixture
def cfg_file(tmp_path):
    def make(data):
        p = tmp_path / "cfg.json"
        p.write_text(json.dumps(data), encoding="utf-8")
        return p
    return make


@pytest.fixture
def base_config(gen):
    return gen.load_config(args())


def report_path(models_dir):
    return Path(models_dir) / "normalization_report.json"


def make_normalized_model(models_dir, name, extras=None, yaw=0, z_offset=0, cleanup=None,
                          source_sha="5" * 64, version=1):
    """Valid GLB plus a matching normalization_report.json entry (as normalize_models writes)."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    path = make_glb(models_dir / f"{name}.glb", extras={"n": name, **(extras or {})})
    target = report_path(models_dir)
    report = (json.loads(target.read_text(encoding="utf-8")) if target.exists()
              else {"normalizer_version": version, "models": {}})
    report["normalizer_version"] = version
    entry = {"source_file": f"{name}.fbx", "source_sha256": source_sha,
             "output_file": path.name, "output_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
             "normalizer_version": version,
             "normalization_config": {"car_length_m": 4.5,
                                      "yaw_overrides_deg": {name: yaw} if yaw else {},
                                      "z_offset_m": {name: z_offset} if z_offset else {},
                                      "cleanup": {**CLEANUP, **(cleanup or {})}},
             "overrides_used": {"yaw_deg": yaw, "z_offset_m": z_offset},
             "scale": 0.5, "wheel_meshes": ["Wheel"], "reimport_check": {"min_z_m": 0.0}}
    report["models"][name] = entry
    target.write_text(json.dumps(report), encoding="utf-8")
    return path


def edit_report(models_dir, name, mutate):
    target = report_path(models_dir)
    report = json.loads(target.read_text(encoding="utf-8"))
    mutate(report["models"][name], report)
    target.write_text(json.dumps(report), encoding="utf-8")


@pytest.fixture
def stub_import(gen, monkeypatch):
    """prepare_manifest preflights each asset through Blender; replace that with a recorder."""
    loaded = []

    def load(path, position=(0, 0, 0)):
        loaded.append(Path(path).stem)
        return None, []

    monkeypatch.setattr(gen, "load_normalized_model", load)
    monkeypatch.setattr(gen, "remove_model", lambda root, objects: None)
    return loaded


@pytest.fixture
def models_dir(tmp_path):
    d = tmp_path / "models_normalized"
    for name in ("a", "b"):
        make_normalized_model(d, name)
    return d


def model_paths(models_dir):
    return sorted(models_dir.glob("*.glb"))


def valid_truth(gen, config, manifest, model, speed, angle, visible=True, lens=35.0):
    """Ground truth that satisfies the strict v6 schema, built from the generator's own functions."""
    entry = manifest["models"][model]
    y_aim = 0.0 if angle == 90 else -config["camera_height_m"] / math.tan(math.radians(angle))
    phase = gen.sample_passage_phase(config, model, speed, angle, y_aim)
    step = speed / 3.6 / config["fps"]
    frames = [{"file": f"frame_{i:04d}.png", "frame_index": i, "time_s": i / config["fps"],
               "car_position_m": [config["lane_offset_m"], phase["first_y_m"] + i * step, 0.0]}
              for i in range(config["frames_per_pass"])]
    return {"model_name": model, "model_file": entry["file"], "model_sha256": entry["sha256"],
            "normalization": entry["normalization"], "generator_version": gen.GENERATOR_VERSION,
            "passage_phase": phase, "speed_kmh": speed, "speed_mps": speed / 3.6,
            "camera_angle_deg": angle, "camera_height_m": config["camera_height_m"],
            "camera_lens_mm": lens, "generation_config": config, "fps": config["fps"],
            "frames_per_pass": config["frames_per_pass"], "image_size": config["image_size"],
            "frames": frames, "fully_visible": visible}


def add_pass(gen, out, config, manifest, model, speed, angle, visible=True, lens=35.0):
    """Create a pass folder indistinguishable (for validation) from one the generator rendered."""
    pass_dir = Path(out) / model / f"speed_{speed:03d}_angle_{angle:02d}"
    pass_dir.mkdir(parents=True, exist_ok=True)
    for i in range(config["frames_per_pass"]):
        (pass_dir / f"frame_{i:04d}.png").write_bytes(png_bytes(4))
    truth = valid_truth(gen, config, manifest, model, speed, angle, visible, lens)
    (pass_dir / "ground_truth.json").write_text(json.dumps(truth, indent=2), encoding="utf-8")
    return pass_dir


def snapshot(path):
    return sorted(str(p.relative_to(path)) for p in Path(path).rglob("*"))


@pytest.fixture
def ctx(gen, base_config, models_dir, tmp_path, stub_import):
    out = tmp_path / "out"
    manifest = gen.prepare_manifest(out, base_config, model_paths(models_dir))
    return SimpleNamespace(out=out, manifest=manifest, config=base_config, models=models_dir)


# Training builders keep the unit and CLI checks on the same sample definitions.
def write_training_json(path, value):
    Path(path).write_text(json.dumps(value), encoding="utf-8")


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def write_frames(root, rows, image_size=None, seed=0):
    """Create every frame_NNNN.png of each pass; tiny byte blobs unless an image size is given."""
    from PIL import Image

    for row in rows:
        directory = Path(root) / row["relative_pass_path"]
        directory.mkdir(parents=True, exist_ok=True)
        for index in range(int(float(row["frames_per_pass"]))):
            path = directory / f"frame_{index:04d}.png"
            if image_size is None:
                path.write_bytes(f"{row['relative_pass_path']}#{index}#{seed}".encode())
            else:
                Image.new("RGB", (image_size, image_size), (40 + 30 * index, 90, 140)).save(path)


def fake_manifest(models=("a", "b"), **over):
    manifest = {"generator": "VSD-generate_dataset", "generator_version": 3,
                "invariant_config": {"fps": 30, "seed": 42, "fit_box_m": {"length": 4.5, "width": 2.0}},
                "models": {m: {"file": f"{m}.glb", "sha256": m * 64 if len(m) == 1 else m,
                               "dependencies": [], "model_yaw_deg": 0} for m in models},
                "passage_phase": {"by_angle_deg": {}}}
    manifest.update(over)
    return manifest


def pass_row(model, speed, angle, fps=24, frames=3):
    return {"relative_pass_path": f"{model}/speed_{speed:03d}_angle_{angle:02d}", "model_name": model,
            "speed_kmh": speed, "camera_angle_deg": angle, "fps": fps, "frames_per_pass": frames}


SPLIT_ROWS = {
    "train": [pass_row("a", 30, 30), pass_row("a", 50, 45), pass_row("a", 100, 60)],   # mean 60 km/h
    "val": [pass_row("b", 200, 30)],
    "test": [pass_row("c", 120, 30), pass_row("c", 150, 60)],
}


def build_pipeline_dataset(root, provenance="metadata.csv", splits=None):
    splits = splits or SPLIT_ROWS
    everything = [row for rows in splits.values() for row in rows]
    for split, rows in splits.items():
        write_csv(root / f"{split}.csv", rows)
    write_frames(root, everything, image_size=256)
    for row in everything:
        write_training_json(root / row["relative_pass_path"] / "ground_truth.json",
                  {"passage_phase": {"fraction": 0.25}, "frames": [{"car_position_m": [1.75, -10.0, 0.0]}]})
    if provenance == "metadata.csv":
        write_csv(root / provenance, everything)
    else:
        write_training_json(root / provenance, fake_manifest(("a", "b", "c")))
    return everything


def train_argv(root, run_name="control", selection="first", extra=()):
    return ["--model", "single_frame", "--frame-index", selection, "--dataset-dir", str(root),
            "--splits-dir", str(root), "--output-root", str(root / "runs"), "--run-name", run_name,
            "--epochs", "1", "--batch-size", "2", "--fps", "24", "--frames-per-pass", "3",
            "--no-pretrained", "--no-amp", "--device", "cpu", *extra]


def sample(model="a", speed=30, fps=24, frames=3):
    return pass_row(model, speed, 30, fps, frames)


@pytest.fixture
def fp_rows(tmp_path):
    rows = [sample(), sample(speed=40)]
    write_csv(tmp_path / "metadata.csv", rows)
    write_frames(tmp_path, rows)
    return rows


@pytest.fixture
def project(gen, tmp_path, monkeypatch):
    root = tmp_path.resolve() / "proj"
    for name in ("a", "b"):
        make_normalized_model(root / "assets" / "models_normalized", name)
    monkeypatch.setattr(gen, "PROJECT_ROOT", root)
    return root


@pytest.fixture
def project_models(project):
    return sorted((project / "assets" / "models_normalized").glob("*.glb"))


@pytest.fixture
def owned(gen, project, project_models, base_config):
    """A real generator-owned dataset: manifest, two models, three passes, metadata, log, preview."""
    out = project / "generated_dataset"
    manifest = gen.prepare_manifest(out, base_config, project_models)
    passes = [add_pass(gen, out, base_config, manifest, m, s, a)
              for m, s, a in (("a", 30, 30), ("a", 40, 90), ("b", 30, 30))]
    sys.modules["metadata_writer"].rebuild_metadata(out)
    (out / "generation.log").write_text("log")
    (out / "preview.blend").write_bytes(b"blend")
    return SimpleNamespace(out=out, passes=passes, manifest=manifest, config=base_config, models=project_models[0].parent, root=project)
