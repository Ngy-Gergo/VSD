"""Generation configuration, CLI flags, model discovery and safe model stems."""
import json
import sys
from pathlib import Path

import pytest

from conftest import args

pytestmark = pytest.mark.usefixtures("stub_import")


@pytest.fixture
def generation_config(gen):
    return sys.modules["generation_config"]

# ---------- integer validation ----------
@pytest.mark.parametrize("value,expected", [(5, 5), ("7", 7), (30.0, 30), ("40.0", 40)])
def test_integer_accepts_integral_values(generation_config, value, expected):
    assert generation_config.parse_integer(value, "x") == expected

@pytest.mark.parametrize("value", [30.5, "abc", None, True, float("nan"), float("inf"), "1e999"])
def test_integer_rejects_bad_values(generation_config, value):
    with pytest.raises(ValueError):
        generation_config.parse_integer(value, "x")

@pytest.mark.parametrize("text,expected", [("30, 40,50", [30, 40, 50]), ("30,30", None), ("30,45.5", None), ("", None)])
def test_int_list_parsing(generation_config, text, expected):
    if expected is None:
        with pytest.raises(ValueError):
            generation_config.parse_int_list(text, "--speeds")
    else:
        assert generation_config.parse_int_list(text, "--speeds") == expected

# ---------- config loading and CLI ----------
def test_config_defaults_precedence_and_cli(gen, generation_config, cfg_file, monkeypatch):
    before = json.dumps(generation_config.DEFAULT_CONFIG, sort_keys=True)
    config = generation_config.load_config(args())
    assert config["speeds_kmh"] == list(range(30, 131, 10))
    assert config["angles_deg"] == list(range(30, 91, 10))
    assert config["frames_per_pass"] == 5 and config["fps"] == 30
    path = cfg_file({"fps": 25, "image_size": 128, "fit_box_m": {"length": 5, "width": 2, "height": 2}})
    changed = generation_config.load_config(args(config=path, fps=60, speeds="130", angles="1,90", seed=7))
    assert changed["fps"] == 60 and changed["image_size"] == 128 and changed["seed"] == 7
    assert changed["speeds_kmh"] == [130] and changed["angles_deg"] == [1, 90]
    assert changed["render_samples"] == generation_config.DEFAULT_CONFIG["render_samples"]
    assert json.dumps(generation_config.DEFAULT_CONFIG, sort_keys=True) == before
    monkeypatch.setattr(sys, "argv", ["x", "--"])
    assert gen.parse_args().models_dir == Path("assets/models_normalized")

@pytest.mark.parametrize("override", [
    {"speeds_kmh": [30.5]}, {"speeds_kmh": [30, 30]}, {"speeds_kmh": []}, {"speeds_kmh": [0]},
    {"speeds_kmh": [-10]}, {"angles_deg": [0]}, {"angles_deg": [91]}, {"angles_deg": [45.5]},
    {"fps": 0}, {"fps": 30.5}, {"frames_per_pass": -1}, {"image_size": 0},
    {"camera_height_m": 0}, {"camera_height_m": float("nan")}, {"fit_margin": 0.9},
    {"camera_lens_mm": 0}, {"lane_offset_m": 3.5}, {"road_width_m": -1},
    {"phase_envelope_m": 0}, {"phase_envelope_m": -3.0}, {"seed": 1.5}, {"speeds_kmh": [131]},
    {"fit_box_m": {"length": 4.0, "width": 2, "height": 2}},
    {"fit_box_m": {"length": 4.5, "width": 0, "height": 2}},
])
def test_invalid_config_rejected(generation_config, cfg_file, override):
    with pytest.raises((ValueError, TypeError, KeyError)):
        generation_config.load_config(args(config=cfg_file(override)))

def test_reset_derived_requires_reset_on_cli(gen, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x", "--", "--reset-derived"])
    with pytest.raises(SystemExit):
        gen.parse_args()
    monkeypatch.setattr(sys, "argv", ["x", "--", "--reset", "--reset-derived"])
    args = gen.parse_args()
    assert args.reset and args.reset_derived

# ---------- find_models ----------
def test_find_models_discovers_only_canonical_glb(model_utils, tmp_path):
    for n in ("b.glb", "a.fbx", "c.txt", "b.tmp.glb", "bad name.glb", "_x.glb", "d.GLB"):
        (tmp_path / n).write_bytes(b"")
    assert [p.name for p in model_utils.find_models(tmp_path, None)] == ["b.glb"]
    assert [p.name for p in model_utils.find_models(tmp_path, "b")] == ["b.glb"]
    with pytest.raises(ValueError, match="Unknown"):
        model_utils.find_models(tmp_path, "zzz")
    with pytest.raises(FileNotFoundError):
        model_utils.find_models(tmp_path / "nope", None)

def test_find_models_source_discovery_is_opt_in(model_utils, tmp_path):
    for n in ("b.glb", "a.fbx", "c.txt"):
        (tmp_path / n).write_bytes(b"")
    names = [p.name for p in model_utils.find_models(tmp_path, None, canonical=False)]
    assert names == ["a.fbx", "b.glb"]

def test_find_models_rejects_duplicate_stems_and_empty(model_utils, tmp_path):
    (tmp_path / "a.glb").write_bytes(b"")
    (tmp_path / "a.obj").write_bytes(b"")
    with pytest.raises(ValueError, match="unique"):
        model_utils.find_models(tmp_path, None, canonical=False)
    assert [p.name for p in model_utils.find_models(tmp_path, None)] == ["a.glb"]
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="No supported"):
        model_utils.find_models(empty, None)

# ---------- model stems ----------
@pytest.mark.parametrize("stem", ["audi_a7", "BMW-E30", "a", "0day", "x_-y"])
def test_valid_model_stems(model_utils, stem):
    model_utils.validate_model_stem(stem)

@pytest.mark.parametrize("stem", ["", "_hidden", "-dash", "has space", "a.b", "..", "a/b", "a\\b",
                                  "café", "a:b", "a*"])
def test_unsafe_model_stems_rejected(model_utils, stem):
    with pytest.raises(ValueError, match="Unsafe model stem"):
        model_utils.validate_model_stem(stem)

def test_find_models_rejects_unsafe_stem(model_utils, tmp_path):
    (tmp_path / "good.glb").write_bytes(b"")
    (tmp_path / "bad name.obj").write_bytes(b"")
    assert [p.stem for p in model_utils.find_models(tmp_path, None)] == ["good"]  # never discovered as a canonical asset
    with pytest.raises(ValueError, match="Unsafe model stem"):
        model_utils.find_models(tmp_path, None, canonical=False)

# ---------- derived and invariant configuration ----------
def test_road_length_has_minimum_and_grows(generation_config):
    base = generation_config.load_config(args())
    assert generation_config.road_length(base) >= 2000.0
    base["camera_height_m"] = 5000.0
    assert generation_config.road_length(base) > 2000.0

def test_invariant_config_excludes_only_the_grid(generation_config, base_config):
    inv = generation_config.invariant_config(base_config)
    for key in ("speeds_kmh", "angles_deg"):
        assert key not in inv
    for key in ("fps", "seed", "phase_envelope_m", "fit_box_m", "camera_height_m"):
        assert key in inv
    narrow = generation_config.load_config(args(speeds="30", angles="90"))
    assert generation_config.invariant_config(narrow) == inv
    assert generation_config.invariant_config(generation_config.load_config(args(seed=1))) != inv
