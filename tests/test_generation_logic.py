import hashlib
import json
import math
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import (ALIAS_KINDS, ROOT, make_alias, make_glb, make_pass, CLEANUP, add_pass, args,
                      edit_json, edit_report, make_normalized_model, model_paths, report_path,
                      read_csv, snapshot)

pytestmark = pytest.mark.usefixtures("stub_import")

# ---------- integer validation ----------
@pytest.mark.parametrize("value,expected", [(5, 5), ("7", 7), (30.0, 30), ("40.0", 40)])
def test_integer_accepts_integral_values(gen, value, expected):
    assert gen._integer(value, "x") == expected

@pytest.mark.parametrize("value", [30.5, "abc", None, True, float("nan"), float("inf"), "1e999"])
def test_integer_rejects_bad_values(gen, value):
    with pytest.raises(ValueError):
        gen._integer(value, "x")

@pytest.mark.parametrize("text,expected", [("30, 40,50", [30, 40, 50]), ("30,30", None), ("30,45.5", None), ("", None)])
def test_int_list_parsing(gen, text, expected):
    if expected is None:
        with pytest.raises(ValueError):
            gen._int_list(text, "--speeds")
    else:
        assert gen._int_list(text, "--speeds") == expected

# ---------- config loading ----------
def test_config_defaults_precedence_and_cli(gen, cfg_file, monkeypatch):
    before = json.dumps(gen.DEFAULT_CONFIG, sort_keys=True)
    config = gen.load_config(args())
    assert config["speeds_kmh"] == list(range(30, 131, 10))
    assert config["angles_deg"] == list(range(30, 91, 10))
    assert config["frames_per_pass"] == 5 and config["fps"] == 30
    path = cfg_file({"fps": 25, "image_size": 128, "fit_box_m": {"length": 5, "width": 2, "height": 2}})
    changed = gen.load_config(args(config=path, fps=60, speeds="130", angles="1,90", seed=7))
    assert changed["fps"] == 60 and changed["image_size"] == 128 and changed["seed"] == 7
    assert changed["speeds_kmh"] == [130] and changed["angles_deg"] == [1, 90]
    assert changed["render_samples"] == gen.DEFAULT_CONFIG["render_samples"]
    assert json.dumps(gen.DEFAULT_CONFIG, sort_keys=True) == before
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
def test_invalid_config_rejected(gen, cfg_file, override):
    with pytest.raises((ValueError, TypeError, KeyError)):
        gen.load_config(args(config=cfg_file(override)))

# ---------- find_models ----------
def test_find_models_discovers_only_canonical_glb(gen, tmp_path):
    for n in ("b.glb", "a.fbx", "c.txt", "b.tmp.glb", "bad name.glb", "_x.glb", "d.GLB"):
        (tmp_path / n).write_bytes(b"")
    assert [p.name for p in gen.find_models(tmp_path, None)] == ["b.glb"]
    assert [p.name for p in gen.find_models(tmp_path, "b")] == ["b.glb"]
    with pytest.raises(ValueError, match="Unknown"):
        gen.find_models(tmp_path, "zzz")
    with pytest.raises(FileNotFoundError):
        gen.find_models(tmp_path / "nope", None)

def test_find_models_source_discovery_is_opt_in(gen, tmp_path):
    for n in ("b.glb", "a.fbx", "c.txt"):
        (tmp_path / n).write_bytes(b"")
    names = [p.name for p in gen.find_models(tmp_path, None, canonical=False)]
    assert names == ["a.fbx", "b.glb"]

def test_find_models_rejects_duplicate_stems_and_empty(gen, tmp_path):
    (tmp_path / "a.glb").write_bytes(b"")
    (tmp_path / "a.obj").write_bytes(b"")
    with pytest.raises(ValueError, match="unique"):
        gen.find_models(tmp_path, None, canonical=False)
    assert [p.name for p in gen.find_models(tmp_path, None)] == ["a.glb"]
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="No supported"):
        gen.find_models(empty, None)

# ---------- geometry / motion ----------
@pytest.mark.parametrize("angle", [30, 45, 60, 90])
def test_y_aim_formula(gen, blender_scene, angle):
    camera = SimpleNamespace(rotation_euler=None)
    y_aim = blender_scene.set_camera_angle(camera, angle, 5.0)
    expected = 0.0 if angle == 90 else -5.0 / math.tan(math.radians(angle))
    assert y_aim == pytest.approx(expected)
    assert y_aim <= 0
    assert camera.rotation_euler[0] == pytest.approx(math.radians(90 - angle))
    assert camera.rotation_euler[2] == pytest.approx(math.pi)

class FakeRoot:
    def __init__(self):
        self.location = None
        self.keys = []
        self.animation_data = SimpleNamespace(action=SimpleNamespace(layers=[]))

    def animation_data_clear(self):
        pass

    def keyframe_insert(self, data_path, frame):
        assert data_path == "location"
        self.keys.append((frame, tuple(self.location)))

@pytest.mark.parametrize("speed,fps,count,first_y", [(130, 30, 5, -8.66), (30, 30, 5, -5.0),
                                                     (90, 25, 4, 0.0), (50, 30, 1, -3.0)])
def test_animate_pass_motion_is_first_y_plus_i_step(gen, speed, fps, count, first_y):
    gen.fake_bpy.data.actions = []
    root = FakeRoot()
    config = {"frames_per_pass": count, "fps": fps, "lane_offset_m": 1.75}
    gen.animate_pass(root, config, speed, first_y)
    assert [f for f, _ in root.keys] == list(range(1, count + 1))
    step = speed / 3.6 / fps
    for i, (_, loc) in enumerate(root.keys):
        assert loc[0] == 1.75 and loc[2] == 0
        assert loc[1] == pytest.approx(first_y + i * step)
    assert root.keys[0][1][1] == pytest.approx(first_y)  # not centered on the aim point
    ys = [loc[1] for _, loc in root.keys]
    for a, b in zip(ys, ys[1:]):
        assert b - a == pytest.approx(step) and b > a  # +Y travel

def test_road_length_has_minimum_and_grows(gen):
    base = gen.load_config(args())
    assert gen._road_length(base) >= 2000.0
    base["camera_height_m"] = 5000.0
    assert gen._road_length(base) > 2000.0

# ---------- passage phase ----------
def phase_for(gen, config, model, speed, angle):
    y_aim = 0.0 if angle == 90 else -config["camera_height_m"] / math.tan(math.radians(angle))
    return gen.sample_passage_phase(config, model, speed, angle, y_aim), y_aim

def test_phase_matches_sha256_seeding_recipe(gen, base_config):
    import random
    phase, _ = phase_for(gen, base_config, "audi_a7", 80, 60)
    identity = json.dumps([42, "audi_a7", 80, 60], ensure_ascii=False, separators=(",", ":"))
    seed = int.from_bytes(hashlib.sha256(identity.encode("utf-8")).digest(), "big")
    assert phase["fraction"] == random.Random(seed).random()

def test_phase_depends_on_seed_model_speed_and_angle(gen, base_config):
    ref = phase_for(gen, base_config, "audi_a7", 80, 60)[0]["fraction"]
    other_seed = dict(base_config, seed=43)
    assert phase_for(gen, other_seed, "audi_a7", 80, 60)[0]["fraction"] != ref
    assert phase_for(gen, base_config, "bmw_e30", 80, 60)[0]["fraction"] != ref
    assert phase_for(gen, base_config, "audi_a7", 90, 60)[0]["fraction"] != ref
    assert phase_for(gen, base_config, "audi_a7", 80, 50)[0]["fraction"] != ref

def test_phase_is_independent_of_grid_selection(gen, base_config):
    narrow = gen.load_config(args(speeds="80", angles="60"))
    assert phase_for(gen, narrow, "audi_a7", 80, 60)[0] == phase_for(gen, base_config, "audi_a7", 80, 60)[0]

def fit_travel(config):
    return (config["frames_per_pass"] - 1) * config["lens_fit_speed_kmh"] / 3.6 / config["fps"]

@pytest.mark.parametrize("angle", [30, 60, 90])
def test_phase_motion_and_speed_independent_support(gen, base_config, angle):
    supports, envelopes = set(), set()
    for model in ("audi_a7", "bmw_e30"):
        for speed in (30, 80, 130):
            phase, aim = phase_for(gen, base_config, model, speed, angle)
            assert phase == phase_for(gen, base_config, model, speed, angle)[0]
            lo, hi = phase["envelope_y_m"]
            m_lo, m_hi = phase["middle_frame_support_y_m"]
            travel = 4 * speed / 3.6 / base_config["fps"]
            assert 0 <= phase["fraction"] < 1
            assert hi - lo == pytest.approx(base_config["phase_envelope_m"] + fit_travel(base_config))
            assert phase["travel_m"] == pytest.approx(travel)
            assert phase["first_y_m"] >= lo - 1e-9
            assert phase["first_y_m"] + travel <= hi + 1e-9
            assert m_hi - m_lo == pytest.approx(base_config["phase_envelope_m"])
            assert lo + fit_travel(base_config) / 2 == pytest.approx(m_lo)
            assert phase["first_frame_support_y_m"] == pytest.approx([m_lo - travel / 2, m_hi - travel / 2])
            assert phase["middle_y_m"] == pytest.approx(m_lo + phase["fraction"] * (m_hi - m_lo))
            assert phase["first_y_m"] == pytest.approx(phase["middle_y_m"] - travel / 2)
            assert phase["offset_m"] == pytest.approx(phase["middle_y_m"] - aim)
            assert phase["middle_frame_index"] == (base_config["frames_per_pass"] - 1) / 2
            assert phase["middle_frame_position_speed_independent"] is True
            assert phase["middle_frame_distribution"] == "uniform"
            supports.add((m_lo, m_hi))
            envelopes.add((lo, hi))
    assert len(supports) == len(envelopes) == 1

def test_middle_position_distribution_is_the_same_for_slow_and_fast_passes(gen, base_config):
    def middles(speed):
        return [phase_for(gen, base_config, f"m{i}", speed, 60)[0]["middle_y_m"] for i in range(60)]
    lo, hi = phase_for(gen, base_config, "m", 30, 60)[0]["middle_frame_support_y_m"]
    for speed in (30, 130):
        values = middles(speed)
        assert all(lo <= v <= hi for v in values)
        assert min(values) < lo + 0.25 * (hi - lo) and max(values) > lo + 0.75 * (hi - lo)

# ---------- normalized models, fingerprints and manifest ----------

def test_invariant_config_excludes_only_the_grid(gen, base_config):
    inv = gen._invariant_config(base_config)
    for key in ("speeds_kmh", "angles_deg"):
        assert key not in inv
    for key in ("fps", "seed", "phase_envelope_m", "fit_box_m", "camera_height_m"):
        assert key in inv
    narrow = gen.load_config(args(speeds="30", angles="90"))
    assert gen._invariant_config(narrow) == inv
    assert gen._invariant_config(gen.load_config(args(seed=1))) != inv

# ---------- fingerprints ----------
def test_fingerprint_shape_contains_only_stable_fields(gen, models_dir):
    fp = gen._model_fingerprint(models_dir / "a.glb")
    assert set(fp) == {"file", "sha256", "normalization"}
    assert fp["file"] == "a.glb"
    assert fp["sha256"] == hashlib.sha256((models_dir / "a.glb").read_bytes()).hexdigest()
    norm = fp["normalization"]
    assert set(norm) == {"output_sha256", "source_sha256", "normalizer_version", "normalization_config"}
    assert norm["output_sha256"] == fp["sha256"] and norm["normalizer_version"] == 1
    assert norm["normalization_config"] == {"car_length_m": 4.5, "cleanup": CLEANUP,
                                            "yaw_overrides_deg": {"a": 0}, "z_offset_m": {"a": 0}}

def test_fingerprint_ignores_diagnostics(gen, models_dir):
    before = gen._model_fingerprint(models_dir / "a.glb")

    def refresh(entry, report):
        entry.update(scale=0.123, wheel_meshes=["x", "y"], removed_objects=[{"name": "n"}],
                     reimport_check={"min_z_m": 0.0005, "dimensions_m": {"x": 1}},
                     dimensions_m={"x": 9}, material_count=7, embedded_image_count=3,
                     method="wheels", source_ground_z=1.0, auto_yaw_deg=90,
                     wheel_min_z_m={"w": 0.0}, lowest_wheel_z_m=0.0,
                     wheel_contact_gaps_m=GAPS_OK, final_scale_correction=1.0000001,
                     final_grounding_correction_m=1e-7, visual_inspection={"wheels_on_ground": True})
    edit_report(models_dir, "a", refresh)
    assert gen._model_fingerprint(models_dir / "a.glb") == before

def test_fingerprint_ignores_other_models_overrides_in_the_shared_config(gen, models_dir):
    before = gen._model_fingerprint(models_dir / "b.glb")
    edit_report(models_dir, "b", lambda e, r: e["normalization_config"]["yaw_overrides_deg"].update(zzz=33.0))
    edit_report(models_dir, "b", lambda e, r: e["normalization_config"]["z_offset_m"].update(zzz=0.5))
    assert gen._model_fingerprint(models_dir / "b.glb") == before

@pytest.mark.parametrize("change", [
    {"yaw": 90}, {"z_offset": 0.01}, {"cleanup": {"tiny_extent_m": 0.1}},
    {"source_sha": "6" * 64}, {"version": 2}, {"extras": {"changed": True}},
])
def test_fingerprint_changes_with_asset_or_applied_config(gen, models_dir, change):
    before = gen._model_fingerprint(models_dir / "a.glb")
    make_normalized_model(models_dir, "a", **change)
    after = gen._model_fingerprint(models_dir / "a.glb")
    assert after != before
    if "extras" in change:
        assert after["sha256"] != before["sha256"] and after["normalization"] != before["normalization"]

@pytest.mark.parametrize("case", ["stale", "missing", "absent_model"])
def test_fingerprint_requires_a_current_report(gen, models_dir, case):
    model = "c" if case == "absent_model" else "a"
    if case == "missing":
        report_path(models_dir).unlink()
    else:
        make_glb(models_dir / f"{model}.glb", extras={"edited": True})
    with pytest.raises(ValueError, match="Missing/stale normalization report") as exc:
        gen._model_fingerprint(models_dir / f"{model}.glb")
    assert "normalize_models.py" in str(exc.value)

@pytest.mark.parametrize("mutate", [
    lambda e, r: e.update(output_sha256="xyz"),
    lambda e, r: e.update(source_sha256=None),
    lambda e, r: e.update(output_file="other.glb"),
    lambda e, r: e.update(normalizer_version=0),
    lambda e, r: r.update(normalizer_version=7),
    lambda e, r: e["normalization_config"].update(car_length_m=4.0),
    lambda e, r: e["normalization_config"]["cleanup"].update(tiny_extent_m=-1),
    lambda e, r: e["normalization_config"]["cleanup"].pop("planar_area_m2"),
    lambda e, r: e["overrides_used"].update(yaw_deg=45),
    lambda e, r: e["normalization_config"]["z_offset_m"].update(a=float("nan")),
    lambda e, r: e.pop("normalization_config"),
])
def test_fingerprint_rejects_malformed_normalization_entries(gen, models_dir, mutate):
    edit_report(models_dir, "a", mutate)
    with pytest.raises(ValueError, match="Missing/stale normalization report"):
        gen._model_fingerprint(models_dir / "a.glb")

# ---------- manifest ----------
def test_fresh_manifest_contents(gen, base_config, models_dir, tmp_path, stub_import):
    out = tmp_path / "out"
    manifest = gen.prepare_manifest(out, base_config, model_paths(models_dir))
    on_disk = json.loads((out / "generation_manifest.json").read_text(encoding="utf-8"))
    assert on_disk == json.loads(json.dumps(manifest))
    assert on_disk["generator"] == "VSD-generate_dataset"
    assert on_disk["generator_version"] == gen.GENERATOR_VERSION == 6
    assert on_disk["invariant_config"] == json.loads(json.dumps(gen._invariant_config(base_config)))
    assert set(on_disk["models"]) == {"a", "b"}
    for name, entry in on_disk["models"].items():
        assert set(entry) == {"file", "sha256", "normalization"}
        assert entry["normalization"]["output_sha256"] == entry["sha256"]
    assert sorted(stub_import) == ["a", "b"]  # every asset passes the canonical check
    phase = on_disk["passage_phase"]
    assert phase["envelope_m"] == base_config["phase_envelope_m"]
    assert set(phase["by_angle_deg"]) == {str(a) for a in base_config["angles_deg"]}
    assert not list(out.glob("*.tmp"))

def test_manifest_resume_same_config_and_other_grid_is_fine(gen, base_config, models_dir, tmp_path):
    out = tmp_path / "out"
    first = gen.prepare_manifest(out, base_config, model_paths(models_dir))
    narrow = gen.load_config(args(speeds="30", angles="90"))
    second = gen.prepare_manifest(out, narrow, model_paths(models_dir))
    assert second["models"] == first["models"]
    assert "30" in second["passage_phase"]["by_angle_deg"]

def test_canonical_failure_aborts_before_anything_is_written(gen, base_config, models_dir, tmp_path, monkeypatch):
    out = tmp_path / "out"

    def reject(path, position=(0, 0, 0)):
        if Path(path).stem == "b":
            raise ValueError("Non-canonical model b.glb: Y length 9.0 m")
        return None, []

    monkeypatch.setattr(gen, "load_normalized_model", reject)
    with pytest.raises(ValueError, match="Non-canonical model"):
        gen.prepare_manifest(out, base_config, model_paths(models_dir))
    assert not out.exists()

@pytest.mark.parametrize("reset", [False, True])
def test_canonical_failure_deletes_nothing(gen, base_config, models_dir, tmp_path, monkeypatch, reset):
    project = tmp_path.resolve() / "proj"
    project.mkdir()
    monkeypatch.setattr(gen, "PROJECT_ROOT", project)
    out = project / "generated_dataset"
    manifest = gen.prepare_manifest(out, base_config, model_paths(models_dir))
    add_pass(gen, out, base_config, manifest, "a", 30, 30)
    make_normalized_model(models_dir, "a", extras={"v": 2})
    before = snapshot(out)

    def reject(path, position=(0, 0, 0)):
        raise ValueError("Non-canonical model")

    monkeypatch.setattr(gen, "load_normalized_model", reject)
    with pytest.raises(ValueError, match="Non-canonical"):
        gen.prepare_manifest(out, base_config, model_paths(models_dir), reset=reset)
    assert snapshot(out) == before

@pytest.mark.parametrize("change", [{"extras": {"changed": True}}, {"yaw": 90}])
def test_changed_model_invalidates_only_its_passes_and_rebuilds_metadata(gen, ctx, metadata_writer, change):
    gone = [add_pass(gen, ctx.out, ctx.config, ctx.manifest, "a", speed, 30) for speed in (30, 40)]
    keep = add_pass(gen, ctx.out, ctx.config, ctx.manifest, "b", 30, 30)
    metadata_writer.rebuild_metadata(ctx.out)
    make_normalized_model(ctx.models, "a", **change)
    new = gen.prepare_manifest(ctx.out, ctx.config, model_paths(ctx.models))
    assert new["models"]["a"] != ctx.manifest["models"]["a"]
    if "yaw" in change:
        assert new["models"]["a"]["normalization"]["normalization_config"]["yaw_overrides_deg"] == {"a": 90}
    else:
        assert new["models"]["a"]["sha256"] != ctx.manifest["models"]["a"]["sha256"]
    assert new["models"]["b"] == ctx.manifest["models"]["b"]
    assert not any(p.exists() for p in gone) and not (ctx.out / "a").exists() and keep.exists()
    assert [r["relative_pass_path"] for r in read_csv(ctx.out / "metadata.csv")[1]] == ["b/speed_030_angle_30"]

@pytest.mark.parametrize("where", ["report", "truth", "unchanged"])
def test_resume_ignores_diagnostics_and_keeps_passes(gen, ctx, where):
    passes = [add_pass(gen, ctx.out, ctx.config, ctx.manifest, model, 30, 30) for model in ("a", "b")]
    if where == "report":
        edit_report(ctx.models, "a", lambda e, r: e.update(
            reimport_check={"min_z_m": 0.001}, scale=9.9, wheel_meshes=["new"], removed_objects=[]))
    elif where == "truth":
        edit_json(passes[0] / "ground_truth.json", lambda d: d["normalization"].update(scale=123))
    new = gen.prepare_manifest(ctx.out, ctx.config, model_paths(ctx.models))
    assert all(p.exists() for p in passes) and new["models"] == ctx.manifest["models"]

# ---------- preflight before any deletion ----------
@pytest.fixture
def invalidation_setup(gen, base_config, models_dir, tmp_path):
    out = tmp_path / "out"
    manifest = gen.prepare_manifest(out, base_config, model_paths(models_dir))
    a_passes = [add_pass(gen, out, base_config, manifest, "a", s, 30) for s in (30, 40, 50)]
    b_pass = add_pass(gen, out, base_config, manifest, "b", 30, 30)
    return SimpleNamespace(out=out, a=a_passes, b=b_pass, manifest=manifest)

@pytest.mark.parametrize("foreign", ["notes.txt", "frame_0009.png", None])
def test_invalidation_preflight_deletes_nothing(gen, base_config, models_dir, invalidation_setup, foreign):
    state = invalidation_setup
    if foreign:
        (state.a[1] / foreign).write_text("precious")
    else:
        edit_json(state.a[1] / "ground_truth.json", lambda d: d.update(model_sha256="0" * 64))
    make_normalized_model(models_dir, "a", extras={"v": 2})
    before = snapshot(state.out)
    with pytest.raises(SystemExit, match="nothing deleted"):
        gen.prepare_manifest(state.out, base_config, model_paths(models_dir))
    assert snapshot(state.out) == before
    if foreign:
        assert (state.a[1] / foreign).read_text() == "precious"

@pytest.mark.parametrize("kind", ALIAS_KINDS)
def test_invalidation_preflight_refuses_alias_inside_a_pass(gen, base_config, models_dir, invalidation_setup,
                                                           tmp_path, kind):
    s = invalidation_setup
    precious = tmp_path / "precious"
    precious.mkdir()
    (precious / "x.txt").write_text("x")
    make_alias(kind, s.a[1] / "link", precious)
    make_normalized_model(models_dir, "a", extras={"v": 2})
    with pytest.raises(SystemExit, match="symlink/junction"):
        gen.prepare_manifest(s.out, base_config, model_paths(models_dir))
    assert all(p.exists() for p in s.a) and (precious / "x.txt").read_text() == "x"
    assert [p.name for p in precious.iterdir()] == ["x.txt"]

@pytest.mark.parametrize("stale", ["a", "b"])
def test_stale_report_aborts_before_deleting_or_rewriting_manifest(gen, base_config, models_dir, invalidation_setup, stale):
    state = invalidation_setup
    original = (state.out / "generation_manifest.json").read_text()
    if stale == "b":
        make_normalized_model(models_dir, "a", extras={"v": 2})
    make_glb(models_dir / f"{stale}.glb", extras={"edited": True})
    before = snapshot(state.out)
    with pytest.raises(ValueError, match="Missing/stale normalization report"):
        gen.prepare_manifest(state.out, base_config, model_paths(models_dir))
    assert snapshot(state.out) == before
    assert (state.out / "generation_manifest.json").read_text() == original

# ---------- refusals ----------
@pytest.mark.parametrize("override", [{"fps": 60}, {"seed": 1}, {"camera_height_m": 6.0},
                                      {"phase_envelope_m": 12.0}, {"image_size": 128}])
def test_calibration_change_refused_without_reset(gen, base_config, models_dir, tmp_path, override):
    out = tmp_path / "out"
    gen.prepare_manifest(out, base_config, model_paths(models_dir))
    with pytest.raises(SystemExit, match="--reset"):
        gen.prepare_manifest(out, dict(base_config, **override), model_paths(models_dir))

@pytest.mark.parametrize("case", ["version", "corrupt", "missing"])
def test_resume_refuses_missing_or_invalid_manifest(gen, ctx, case):
    path = ctx.out / "generation_manifest.json"
    if case == "version":
        edit_json(path, lambda d: d.update(generator_version=gen.GENERATOR_VERSION - 1))
    elif case == "corrupt":
        path.write_text("{broken")
    else:
        path.unlink()
        make_pass(ctx.out, "a", 30, 30)
    before = snapshot(ctx.out)
    with pytest.raises(SystemExit, match="no generation manifest" if case == "missing" else "--reset"):
        gen.prepare_manifest(ctx.out, ctx.config, model_paths(ctx.models))
    assert snapshot(ctx.out) == before

# ---------- canonical contract (model_utils) ----------
class FakeObj:
    def __init__(self, points=None, kind="MESH", parent=None, location=(0, 0, 0), name="obj"):
        self.type = kind
        self.name = name
        self.points = np.array(points if points is not None else [[0, 0, 0]], dtype=float)
        self.parent = parent
        self.location = location
        self.matrix_world = np.eye(4)

def box(lo, hi):
    return [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]

CANON = box((-1, -2.25, 0), (1, 2.25, 1.5))

@pytest.fixture
def canon(model_utils, monkeypatch):
    monkeypatch.setattr(model_utils, "world_vertices", lambda obj, depsgraph=None: obj.points)
    return model_utils

def test_canonical_model_passes_and_reports_metrics(canon):
    metrics = canon.validate_normalized_model([FakeObj(CANON)], "car.glb")
    assert metrics["dimensions_m"] == pytest.approx({"x": 2.0, "y": 4.5, "z": 1.5})
    assert metrics["min_z_m"] == 0 and metrics["center_xy_m"] == [0.0, 0.0]

@pytest.mark.parametrize("points,fragment", [
    (box((-1, -2, 0), (1, 2, 1.5)), "Y length"),          # 4.0 m long
    (box((-2.25, -1, 0), (2.25, 1, 1.5)), "Y length"),    # lying along X
    (box((-1, -2.25, 0.01), (1, 2.25, 1.5)), "minimum Z"),
    (box((-1, -2.25, -0.01), (1, 2.25, 1.5)), "minimum Z"),
    (box((-0.9, -2.25, 0), (1.2, 2.25, 1.5)), "XY bbox center"),
    (box((-1, -2.2, 0), (1, 2.3, 1.5)), "XY bbox center"),
    (box((-1, -2.5, 0), (1, 2.5, 1.5)), "Y length"),      # 5 m
])
def test_non_canonical_geometry_rejected_with_clear_message(canon, points, fragment):
    with pytest.raises(ValueError) as exc:
        canon.validate_normalized_model([FakeObj(points)], "raw.glb")
    text = str(exc.value)
    assert "Non-canonical model raw.glb" in text and fragment in text
    assert "normalize_models.py" in text  # actionable instruction

def test_canonical_tolerances_are_inclusive_of_the_documented_bounds(canon):
    ok = box((-1, -2.2699, 0.0019), (1, 2.2699, 1.5))  # 4.54 m, 1.9 mm above ground
    canon.validate_normalized_model([FakeObj(ok)], "x")
    with pytest.raises(ValueError):
        canon.validate_normalized_model([FakeObj(box((-1, -2.2801, 0), (1, 2.2801, 1.5)))], "x")  # 4.56 m

def test_root_and_object_type_rules(canon):
    root = FakeObj(CANON, name="root")
    child = FakeObj(CANON, parent=root, name="child")
    canon.validate_normalized_model([root, child], "ok")  # one root with a child
    with pytest.raises(ValueError, match="one model root"):
        canon.validate_normalized_model([FakeObj(CANON), FakeObj(CANON)], "two")
    moved = FakeObj(CANON, location=(0, 0.5, 0))
    with pytest.raises(ValueError, match="root origin"):
        canon.validate_normalized_model([moved], "moved")
    scaled = FakeObj(CANON)
    scaled.matrix_world = np.diag([2.0, 1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="rotation/scale"):
        canon.validate_normalized_model([scaled], "scaled")
    with pytest.raises(ValueError, match="non-vehicle"):
        canon.validate_normalized_model([FakeObj(CANON), FakeObj(kind="CAMERA", parent=None)], "cam")

def test_model_without_mesh_vertices_rejected(canon):
    with pytest.raises(ValueError, match="no mesh vertices"):
        canon.validate_normalized_model([FakeObj(kind="EMPTY")], "empty")

def test_load_normalized_model_validates_then_only_translates_root(canon, monkeypatch):
    root = FakeObj(CANON)
    monkeypatch.setattr(canon, "import_model", lambda path: [root])
    got_root, objects = canon.load_normalized_model("car.glb", (1.75, 0, 0))
    assert got_root is root and objects == [root] and root.location == (1.75, 0, 0)
    bad = FakeObj(box((-1, -3, 0), (1, 3, 1)))
    monkeypatch.setattr(canon, "import_model", lambda path: [bad])
    with pytest.raises(ValueError, match="Non-canonical model car.glb"):
        canon.load_normalized_model("car.glb")
    assert bad.location == (0, 0, 0)  # untouched when rejected

# ---------- normalization math (fake bpy) ----------
class FakeMesh(FakeObj):
    def __init__(self, name, lo, hi, materials=(), faces=True):
        super().__init__(box(lo, hi), name=name)
        self.data = SimpleNamespace(name=name + "_mesh", materials=[SimpleNamespace(name=m) for m in materials])
        self.children = []
        self.faces = faces

    def evaluated_get(self, depsgraph):
        return SimpleNamespace(data=SimpleNamespace(polygons=[1] if self.faces else []))

def other(kind, name, children=()):
    obj = FakeObj(kind=kind, name=name)
    obj.data = SimpleNamespace(name=name, materials=[])
    obj.children = list(children)
    for child in children:
        child.parent = obj
    return obj

@pytest.fixture
def norm(gen, normalization_utils, monkeypatch):
    created = []

    def new(name, data):
        obj = SimpleNamespace(name=name, type="EMPTY", parent=None, scale=None, location=None,
                              rotation_euler=SimpleNamespace(z=0.0), matrix_world=np.eye(4), children=[])
        created.append(obj)
        return obj

    monkeypatch.setattr(gen.fake_bpy.data.objects, "new", new)
    monkeypatch.setattr(normalization_utils, "world_vertices", lambda obj, depsgraph=None: obj.points)

    def run(objects, yaw=0, z_offset=0, cleanup=None):
        created.clear()
        imported = list(objects)
        report = {}
        root = normalization_utils.normalize_model(imported, 4.5, yaw, z_offset, report, cleanup)
        return SimpleNamespace(root=root, geometry=created[1], imported=imported, report=report)

    return run

def final_points(result, obj):
    geometry = result.geometry
    c, s = math.cos(geometry.rotation_euler.z), math.sin(geometry.rotation_euler.z)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return (obj.points * geometry.scale[0]) @ rotation.T + np.asarray(geometry.location)

def final_bounds(result, objects):
    pts = np.vstack([final_points(result, o) for o in objects])
    return pts.min(axis=0), pts.max(axis=0)

def sedan(shift=(0, 0, 0), along="y"):
    dx, dy, dz = shift
    long_half, wide_half = 5.0, 1.0
    half = (wide_half, long_half) if along == "y" else (long_half, wide_half)

    def at(lo, hi):
        return ((lo[0] + dx, lo[1] + dy, lo[2] + dz), (hi[0] + dx, hi[1] + dy, hi[2] + dz))
    body = FakeMesh("Body", *at((-half[0], -half[1], 0.3), (half[0], half[1], 2.0)))
    if along == "y":
        wheel = FakeMesh("Wheel_FL", *at((0.8, 2.0, 0.0), (1.0, 3.0, 0.6)))
    else:
        wheel = FakeMesh("Wheel_FL", *at((2.0, 0.8, 0.0), (3.0, 1.0, 0.6)))
    return body, wheel

def assert_canonical(result, objects, ground_part=None):
    lo, hi = final_bounds(result, objects)
    assert hi[1] - lo[1] == pytest.approx(4.5, abs=1e-9)
    assert (lo[0] + hi[0]) / 2 == pytest.approx(0, abs=1e-9)
    assert (lo[1] + hi[1]) / 2 == pytest.approx(0, abs=1e-9)
    if ground_part is not None:
        assert final_points(result, ground_part)[:, 2].min() == pytest.approx(0, abs=1e-9)

@pytest.mark.parametrize("along,shift,yaw,auto", [
    ("y", (0, 0, 0), 0, 0), ("x", (0, 0, 0), 0, 90),
    ("x", (30, -12, 7.5), 0, 90), ("y", (0, 0, 0), 90, 90), ("x", (0, 0, 0), 90, 0),
])
def test_normalization_alignment_scale_and_grounding(norm, along, shift, yaw, auto):
    body, wheel = sedan(shift=shift, along=along)
    result = norm([body, wheel], yaw=yaw)
    assert result.report["auto_yaw_deg"] == auto
    assert result.report["yaw_override_deg"] == yaw
    assert result.report["scale"] == pytest.approx(0.45)
    assert result.geometry.scale == pytest.approx((0.45,) * 3)
    assert result.geometry.rotation_euler.z == pytest.approx(math.radians(yaw + auto))
    assert result.report["source_ground_z"] == pytest.approx(shift[2])
    assert_canonical(result, [body, wheel], ground_part=wheel)

def test_grounding_uses_wheel_vertices_not_lowest_body_part(norm):
    body = FakeMesh("Body", (-1, -5, -0.4), (1, 5, 2.0))  # sills hang below the tires
    wheel = FakeMesh("Tire_RL", (0.8, 2.0, 0.0), (1.0, 3.0, 0.6))
    result = norm([body, wheel])
    assert result.report["method"] == "wheels" and result.report["wheel_meshes"] == ["Tire_RL"]
    assert final_points(result, wheel)[:, 2].min() == pytest.approx(0, abs=1e-9)
    assert final_points(result, body)[:, 2].min() == pytest.approx(-0.4 * 0.45)

def test_without_wheels_lowest_vertex_is_grounded(norm):
    body = FakeMesh("Body", (-1, -5, 0.8), (1, 5, 2.0))
    result = norm([body])
    assert result.report["method"] == "non-ignored vertices" and result.report["wheel_meshes"] == []
    assert final_points(result, body)[:, 2].min() == pytest.approx(0, abs=1e-9)

def test_z_offset_is_a_final_world_metre_correction(norm):
    body, wheel = sedan()
    result = norm([body, wheel], z_offset=0.01)
    assert final_points(result, wheel)[:, 2].min() == pytest.approx(0.01, abs=1e-9)  # not scaled
    assert result.report["z_offset_m"] == 0.01
    result = norm(list(sedan()), z_offset=-0.02)
    assert result.geometry.location[2] == pytest.approx(-0.02)

def test_ground_plane_and_environment_planes_removed(norm, gen):
    body, wheel = sedan()
    ground = FakeMesh("Ground", (-50, -50, -0.001), (50, 50, 0.0))
    shadow = FakeMesh("Plane", (-3, -3, 0.6), (3, 3, 0.6001), materials=("Shadow_catcher",))
    result = norm([body, wheel, ground, shadow])
    removed = {item["name"]: item["reason"] for item in result.report["removed_objects"]}
    assert removed == {"Ground": "ground/shadow plane", "Plane": "ground/shadow plane"}
    assert ground not in result.imported and shadow not in result.imported
    assert result.report["scale"] == pytest.approx(0.45)  # the 100 m plane never defines the scale
    assert_canonical(result, [body, wheel], ground_part=wheel)

def test_flat_body_panel_is_kept_but_ignored_for_bounds(norm):
    body, wheel = sedan()
    panel = FakeMesh("RoofPanel", (-2, -4, 1.9), (2, 4, 1.9001))  # big, flat, high: not a ground plane
    result = norm([body, wheel, panel])
    assert panel in result.imported
    assert result.report["ignored_meshes"] == ["RoofPanel"]
    assert result.report["scale"] == pytest.approx(0.45)

def test_tiny_detached_outlier_removed_but_tiny_badge_kept(norm):
    body, wheel = sedan()
    stray = FakeMesh("Screw", (50, 50, 50), (50.01, 50.01, 50.01))
    badge = FakeMesh("Badge", (-0.05, 5.0, 1.0), (0.05, 5.02, 1.05))
    result = norm([body, wheel, stray, badge])
    removed = {item["name"]: item["reason"] for item in result.report["removed_objects"]}
    assert removed == {"Screw": "detached tiny outlier"}
    assert badge in result.imported and stray not in result.imported
    assert "Badge" in result.report["ignored_meshes"]

def test_non_mesh_empty_and_faceless_junk_removed(norm):
    body, wheel = sedan()
    camera = other("CAMERA", "Camera")
    lamp = other("LIGHT", "Sun")
    dangling = other("EMPTY", "Dangling")
    holder_child = FakeMesh("Trim", (-0.5, -0.5, 1.0), (0.5, 0.5, 1.5))
    holder = other("EMPTY", "Holder", children=[holder_child])
    nofaces = FakeMesh("Points", (0, 0, 0), (1, 1, 1), faces=False)
    result = norm([body, wheel, camera, lamp, dangling, holder, holder_child, nofaces])
    removed = {item["name"]: item["reason"] for item in result.report["removed_objects"]}
    assert removed["Camera"] == "camera" and removed["Sun"] == "light"
    assert removed["Dangling"] == "empty without children"
    assert removed["Points"] == "empty or faceless mesh"
    assert "Holder" not in removed and holder in result.imported and holder_child in result.imported

def test_removing_junk_keeps_its_children(norm):
    body, wheel = sedan()
    child = FakeMesh("Mirror", (0.9, 1.0, 1.0), (1.2, 1.4, 1.3))
    camera = other("CAMERA", "Camera", children=[child])
    result = norm([body, wheel, camera, child])
    assert camera not in result.imported and child in result.imported  # the child survives
    assert child.parent is result.geometry  # re-parented to the vehicle, not deleted

def test_model_with_only_planes_or_nothing_is_rejected(norm):
    with pytest.raises(ValueError, match="no substantial non-planar"):
        norm([FakeMesh("Ground", (-50, -50, 0), (50, 50, 0.001))])
    with pytest.raises(ValueError, match="no surface mesh vertices"):
        norm([other("EMPTY", "Only")])

def test_cleanup_thresholds_come_from_config(norm):
    body, wheel = sedan()
    def removed_names(cleanup):
        body, wheel = sedan()
        part = FakeMesh("Part", (50, 50, 50), (50.2, 50.2, 50.2))  # ~9 cm after scaling, far away
        result = norm([body, wheel, part], cleanup=cleanup)
        return {item["name"] for item in result.report["removed_objects"]}

    assert "Part" not in removed_names(None)  # above the default 5 cm tiny threshold
    assert "Part" in removed_names({"tiny_extent_m": 0.2})

@pytest.mark.parametrize("name,material,is_wheel", [
    ("Wheel_FL", None, True), ("tire.001", None, True), ("RimFront", None, True),
    ("WheelHub", None, True), ("Reifen_vorn", None, True), ("Plane.002", "Tire_rubber", True),
    ("Trim", None, False), ("Radiator", None, False), ("SteeringWheel", None, False),
    ("Body", "Rubber", False), ("WheelArch", None, False),
])
def test_wheel_detection_by_object_and_material_names(normalization_utils, name, material, is_wheel):
    obj = FakeMesh(name, (0, 0, 0), (1, 1, 1), materials=(material,) if material else ())
    assert (obj in normalization_utils.wheel_meshes([obj])) is is_wheel

# ---------- normalize_models (pure helpers) ----------
def test_normalizer_config_loading_and_validation(normalize_models, tmp_path):
    repo = normalize_models.load_config(ROOT / "configs" / "normalization_config.json")
    assert repo["car_length_m"] == 4.5 and set(repo["cleanup"]) == set(CLEANUP)

    def cfg(data):
        p = tmp_path / "n.json"
        p.write_text(json.dumps(data))
        return p

    merged = normalize_models.load_config(cfg({"cleanup": {"tiny_extent_m": 0.1},
                                               "yaw_overrides_deg": {"a": 90}, "z_offset_m": {"a": 0.01}}))
    assert merged["cleanup"]["tiny_extent_m"] == 0.1 and merged["cleanup"]["planar_height_m"] == 0.02
    assert merged["yaw_overrides_deg"] == {"a": 90.0} and merged["z_offset_m"] == {"a": 0.01}
    for bad in ({"car_length_m": 4.0}, {"cleanup": {"tiny_extent_m": 0}}, {"cleanup": {"tiny_extent_m": -1}},
                {"yaw_overrides_deg": [1]}, {"z_offset_m": {"a": float("nan")}}):
        with pytest.raises(ValueError):
            normalize_models.load_config(cfg(bad))


def test_normalizer_hash_and_atomic_report(normalize_models, tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    assert normalize_models.file_sha256(f) == hashlib.sha256(b"abc").hexdigest()
    target = tmp_path / "normalization_report.json"
    normalize_models.write_report(target, {"models": {"é": 1}})
    assert json.loads(target.read_text(encoding="utf-8")) == {"models": {"é": 1}}
    assert not list(tmp_path.glob("*.tmp"))

GAPS_OK = {"rear_negative_x": 0.003, "rear_positive_x": -0.011, "front_negative_x": 0.0, "front_positive_x": 0.015}

@pytest.mark.parametrize("gaps,on_ground", [
    (GAPS_OK, True),                                                      # |gap| == 15 mm is still on the ground
    ({**GAPS_OK, "front_positive_x": 0.0151}, False),
    ({**GAPS_OK, "rear_negative_x": -0.0151}, False),
    ({k: v for k, v in GAPS_OK.items() if k != "rear_positive_x"}, False),  # a wheel quadrant was not measured
    ({}, False),
])
def test_per_wheel_contact_gaps_use_a_15_mm_tolerance(normalize_models, tmp_path, gaps, on_ground):
    entry = {"wheel_contact_gaps_m": dict(gaps), "visual_inspection": {"reviewed_by": "someone"}}
    normalize_models.report_wheel_contacts(entry, tmp_path)
    inspection = entry["visual_inspection"]
    assert inspection["wheels_on_ground"] is on_ground
    assert inspection["wheel_contact_tolerance_m"] == 0.015
    assert inspection["wheel_contact_gaps_m"] == gaps
    assert inspection["reviewed_by"] == "someone"                          # existing notes are preserved
    assert "15 mm" in inspection["wheels_on_ground_definition"]
    assert entry["wheel_contact_gaps_m"] == gaps                           # measurements themselves are not edited

def test_legacy_contact_measurement_refuses_a_changed_source(normalize_models, tmp_path):
    source = tmp_path / "car.fbx"
    source.write_bytes(b"edited after normalization")
    entry = {"source_file": "car.fbx", "source_sha256": "0" * 64}
    with pytest.raises(ValueError, match="changed source"):
        normalize_models.report_wheel_contacts(entry, tmp_path)
    assert "wheel_contact_gaps_m" not in entry

# ---------- model stems / pass paths ----------
@pytest.mark.parametrize("stem", ["audi_a7", "BMW-E30", "a", "0day", "x_-y"])
def test_valid_model_stems(gen, stem):
    gen._validate_model_stem(stem)

@pytest.mark.parametrize("stem", ["", "_hidden", "-dash", "has space", "a.b", "..", "a/b", "a\\b",
                                  "café", "a:b", "a*"])
def test_unsafe_model_stems_rejected(gen, stem):
    with pytest.raises(ValueError, match="Unsafe model stem"):
        gen._validate_model_stem(stem)

def test_find_models_rejects_unsafe_stem(gen, tmp_path):
    (tmp_path / "good.glb").write_bytes(b"")
    (tmp_path / "bad name.obj").write_bytes(b"")
    assert [p.stem for p in gen.find_models(tmp_path, None)] == ["good"]  # never discovered as a canonical asset
    with pytest.raises(ValueError, match="Unsafe model stem"):
        gen.find_models(tmp_path, None, canonical=False)

def test_pass_path_canonical_and_inside_output(gen, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    assert gen.pass_path(out, "audi_a7", 30, 5) == out.resolve() / "audi_a7" / "speed_030_angle_05"
    for bad in ("../x", "..", "a/b", ""):
        with pytest.raises(ValueError):
            gen.pass_path(out, bad, 30, 30)

@pytest.mark.parametrize("kind", ALIAS_KINDS)
def test_pass_path_refuses_model_dir_that_is_a_link_to_outside(gen, tmp_path, kind):
    out = tmp_path / "out"
    out.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("precious")
    make_alias(kind, out / "evil", outside)
    with pytest.raises(ValueError, match="symlink/junction"):
        gen.pass_path(out, "evil", 30, 30)
    assert (outside / "keep.txt").read_text() == "precious" and list(outside.iterdir()) == [outside / "keep.txt"]

# ---------- --reset guard ----------
GEN_NAME = "VSD-generate_dataset"


def refuses_and_keeps(gen, owned, models, **kwargs):
    before = snapshot(owned.out)
    # An off-schema truth surfaces as ValueError, everything else as a SystemExit refusal.
    with pytest.raises((SystemExit, ValueError)):
        gen._reset_output(owned.out, models, **kwargs)
    assert snapshot(owned.out) == before  # nothing deleted, not even owned items

def test_reset_deletes_only_owned_items_and_keeps_models(gen, owned, project_models):
    gen._reset_output(owned.out, project_models)
    assert owned.out.is_dir() and list(owned.out.iterdir()) == []
    assert all(p.is_file() for p in project_models)
    assert report_path(project_models[0].parent).is_file()

def test_reset_empty_directory_ok_and_missing_directory_noop(gen, project, project_models):
    empty = project / "generated_dataset"
    empty.mkdir()
    gen._reset_output(empty, project_models)
    assert empty.is_dir()
    gen._reset_output(project / "never_created", project_models)
    assert not (project / "never_created").exists()

def test_reset_relative_path_resolved_from_project_root(gen, owned, project_models):
    gen._reset_output(Path("generated_dataset"), project_models)
    assert list(owned.out.iterdir()) == []

@pytest.mark.parametrize("unknown", ["verification", "notes.txt", "other_model", "thesis.docx"])
@pytest.mark.parametrize("mode", ["reset", "derived", "prepare"])
def test_reset_refuses_foreign_top_level_content(gen, owned, project_models, unknown, mode):
    target = owned.out / unknown
    if "." in unknown:
        target.write_text("precious")
    else:
        target.mkdir()
        (target / "important.txt").write_text("precious")
    if mode == "derived":
        (owned.out / "_splits").mkdir()
    if mode == "prepare":
        before = snapshot(owned.out)
        with pytest.raises(SystemExit):
            gen.prepare_manifest(owned.out, dict(owned.config, fps=60), project_models, reset=True)
        assert snapshot(owned.out) == before
    else:
        refuses_and_keeps(gen, owned, project_models, reset_derived=mode == "derived")

@pytest.mark.parametrize("case", ["verification", "diagnostics", "interrupted", "empty_model"])
def test_reset_accepts_owned_variants(gen, owned, project_models, case):
    if case == "verification":
        (owned.out / "verification_report.json").write_text("{}")
    elif case == "diagnostics":
        edit_json(owned.passes[2] / "ground_truth.json", lambda d: d["normalization"].update(scale=0.3))
    elif case == "interrupted":
        (owned.passes[2] / "ground_truth.json").unlink()
    else:
        shutil.rmtree(owned.passes[2])
        assert list((owned.out / "b").iterdir()) == []
    gen._reset_output(owned.out, project_models)
    assert list(owned.out.iterdir()) == []

@pytest.mark.parametrize("case", ["notes.txt", "frame_0007.png", "sub/", "model_dir", "interrupted", "misnamed"])
def test_reset_refuses_foreign_pass_content(gen, owned, project_models, case):
    target = owned.passes[0]
    if case == "misnamed":
        owned.passes[2].rename(owned.out / "b" / "speed_030_angle_31")
    elif case == "model_dir":
        (owned.out / "a" / "keep_me").mkdir()
    elif case.endswith("/"):
        (target / case).mkdir()
    else:
        if case == "interrupted":
            (target / "ground_truth.json").unlink()
            case = "my_notes.txt"
        (target / case).write_text("precious")
    refuses_and_keeps(gen, owned, project_models)
    if case in ("notes.txt", "frame_0007.png", "my_notes.txt"):
        assert (target / case).read_text() == "precious"

def test_reset_refuses_unknown_blend_but_allows_manifest_declared_preview(gen, owned, project_models):
    (owned.out / "my_work.blend").write_bytes(b"precious")
    refuses_and_keeps(gen, owned, project_models)
    (owned.out / "my_work.blend").unlink()
    manifest_path = owned.out / "generation_manifest.json"
    data = json.loads(manifest_path.read_text())
    (owned.out / "custom.blend").write_bytes(b"b")
    data["preview_blend"] = "custom.blend"
    manifest_path.write_text(json.dumps(data))
    gen._reset_output(owned.out, project_models)
    assert list(owned.out.iterdir()) == []

@pytest.mark.parametrize("name", ["_flow_cache", "_splits", "_runs"])
@pytest.mark.parametrize("through_prepare", [False, True])
def test_reset_derived_dirs_require_explicit_flag(gen, owned, project_models, name, through_prepare):
    derived = owned.out / name / "deep"
    derived.mkdir(parents=True)
    (derived / "x.bin").write_bytes(b"x")
    def reset(allow=False):
        if through_prepare:
            return gen.prepare_manifest(owned.out, owned.config, project_models, reset=True, reset_derived=allow)
        return gen._reset_output(owned.out, project_models, reset_derived=allow)
    before = snapshot(owned.out)
    with pytest.raises(SystemExit, match="--reset-derived") as exc:
        reset()
    assert name in str(exc.value) and snapshot(owned.out) == before
    reset(True)
    assert not (owned.out / name).exists()
    assert not any(p.exists() for p in owned.passes)
    assert through_prepare or list(owned.out.iterdir()) == []

@pytest.mark.parametrize("mutate", [
    lambda m: m.pop("generator"),
    lambda m: m.update(generator="someone-else"),
    lambda m: m.update(generator_version=4),
    lambda m: m.update(generator_version="5"),
    lambda m: m.update(models={}),
    lambda m: m.pop("invariant_config"),
    lambda m: m["models"]["a"].update(sha256="xyz"),
    lambda m: m["models"]["a"].pop("normalization"),
    lambda m: m["models"]["a"]["normalization"].update(output_sha256="0" * 64),
    lambda m: m["models"].update({"bad name": m["models"]["a"]}),
])
def test_reset_requires_valid_owned_manifest(gen, owned, project_models, mutate):
    path = owned.out / "generation_manifest.json"
    data = json.loads(path.read_text())
    mutate(data)
    path.write_text(json.dumps(data))
    refuses_and_keeps(gen, owned, project_models)

def test_reset_refuses_missing_or_corrupt_manifest_in_nonempty_dir(gen, owned, project_models):
    manifest = owned.out / "generation_manifest.json"
    manifest.write_text("{broken")
    refuses_and_keeps(gen, owned, project_models)
    manifest.unlink()
    refuses_and_keeps(gen, owned, project_models)

def test_reset_refuses_dir_with_only_metadata_csv(gen, project, project_models):
    d = project / "legacy"
    d.mkdir()
    (d / "metadata.csv").write_text("x")
    with pytest.raises(SystemExit):
        gen._reset_output(d, project_models)
    assert (d / "metadata.csv").exists()

@pytest.mark.parametrize("case", ["volume", "project", "parent", "grandparent", "models", "outside", "mixed", "file"])
def test_reset_refuses_unsafe_targets(gen, project, project_models, tmp_path, case):
    paths = {"volume": Path(project.anchor), "project": project, "parent": project.parent,
             "grandparent": project.parent.parent, "models": project_models[0].parent,
             "outside": tmp_path / "elsewhere", "mixed": project / "mixed", "file": project / "afile"}
    target, inputs = paths[case], project_models
    if case == "file":
        target.write_text("precious")
    elif case in ("outside", "mixed"):
        target.mkdir()
        (target / "metadata.csv").write_text("precious")
        if case == "mixed":
            inputs = [target / "a.glb"]
    before = snapshot(project)
    with pytest.raises(SystemExit):
        gen._reset_output(target, inputs)
    assert snapshot(project) == before and all(p.exists() for p in project_models)
    if case == "outside":
        assert (target / "metadata.csv").read_text() == "precious"
    elif case == "file":
        assert target.read_text() == "precious"

@pytest.mark.parametrize("name", ["src", "configs", "assets", "tests", "docs", "splits",
                                  "training_runs", "presentation", ".git", ".venv"])
def test_reset_refuses_protected_folders_and_their_children(gen, project, project_models, name):
    (project / name / "sub").mkdir(parents=True, exist_ok=True)
    for path in (project / name, project / name / "sub"):
        with pytest.raises(SystemExit):
            gen._reset_output(path, project_models)
    assert (project / name / "sub").exists()

@pytest.mark.parametrize("kind", ALIAS_KINDS)
def test_reset_refuses_symlink_or_junction_target(gen, owned, project, project_models, kind):
    link = project / "link_dataset"
    make_alias(kind, link, owned.out)
    before = snapshot(owned.out)
    with pytest.raises(SystemExit, match="symlink/junction"):
        gen._reset_output(link, project_models)
    assert snapshot(owned.out) == before and (owned.out / "metadata.csv").exists()

@pytest.mark.parametrize("kind", ALIAS_KINDS)
@pytest.mark.parametrize("where", ["_runs", "pass_dir", "model_dir"])
def test_reset_refuses_alias_inside_dataset(gen, owned, project_models, tmp_path, kind, where):
    precious = tmp_path.resolve() / "precious"
    precious.mkdir()
    (precious / "x.txt").write_text("x")
    if where == "_runs":
        make_alias(kind, owned.out / "_runs", precious)
    elif where == "pass_dir":
        make_alias(kind, owned.out / "b" / "speed_040_angle_30", precious)
    else:
        make_alias(kind, owned.out / "zzz_model", precious)
    refuses_and_keeps(gen, owned, project_models, reset_derived=True)
    assert [p.name for p in precious.iterdir()] == ["x.txt"] and (precious / "x.txt").read_text() == "x"

def test_reset_refuses_dotdot_path(gen, owned, project, project_models):
    with pytest.raises(SystemExit):
        gen._reset_output(project / "generated_dataset" / ".." / "generated_dataset", project_models)
    assert (owned.out / "metadata.csv").exists()

def test_prepare_manifest_reset_regenerates_clean_manifest(gen, owned, project_models):
    changed = dict(owned.config, fps=60)
    with pytest.raises(SystemExit, match="--reset"):
        gen.prepare_manifest(owned.out, changed, project_models)
    new = gen.prepare_manifest(owned.out, changed, project_models, reset=True)
    assert not any(p.exists() for p in owned.passes)
    assert new["invariant_config"]["fps"] == 60 and new["generator"] == GEN_NAME
    assert not (owned.out / "metadata.csv").exists()

def test_reset_derived_requires_reset_on_cli(gen, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x", "--", "--reset-derived"])
    with pytest.raises(SystemExit):
        gen.parse_args()
    monkeypatch.setattr(sys, "argv", ["x", "--", "--reset", "--reset-derived"])
    args = gen.parse_args()
    assert args.reset and args.reset_derived

# ---------- render settings ----------
@pytest.mark.parametrize("camera_present", [False, True])
def test_render_settings_disable_motion_blur_and_dof(gen, blender_scene, monkeypatch, base_config, camera_present):
    bpy = gen.fake_bpy
    bpy.app.version = (5, 0, 0)
    scene = bpy.context.scene
    if not camera_present:
        monkeypatch.setattr(scene, "camera", None)
    blender_scene.setup_render_settings(base_config)
    assert scene.render.use_motion_blur is False and scene.render.motion_blur_shutter == 0
    assert scene.eevee.motion_blur_max == 0 and scene.eevee.motion_blur_steps == 1
    if camera_present:
        assert scene.camera.data.dof.use_dof is False
    assert scene.render.resolution_x == base_config["image_size"] == scene.render.resolution_y
    assert scene.render.image_settings.file_format == "PNG" and scene.render.fps_base == 1
    view = scene.view_settings
    assert view.view_transform == "Standard" and view.look == "None"
    assert view.exposure == 0 and view.gamma == 1
    assert view.use_curve_mapping is False and view.use_white_balance is False
    assert scene.display_settings.display_device == "sRGB" and scene.eevee.shadow_resolution_scale == 0.5
    blender_scene.setup_camera(base_config)
    assert bpy.data.cameras.new.return_value.dof.use_dof is False

# ---------- camera lens calibration ----------
class FakeMatrix:
    def __init__(self, matrix):
        self.matrix = matrix

    def inverted(self):
        return FakeMatrix(np.linalg.inv(self.matrix))

    def __matmul__(self, vector):
        point = self.matrix @ np.array([*vector, 1.0])
        return SimpleNamespace(x=point[0], y=point[1], z=point[2])

class LensCamera:
    """Camera whose world matrix follows rotation_euler like Blender's XYZ Euler order."""

    def __init__(self, height):
        self.location = (0.0, 0.0, height)
        self.rotation_euler = (0.0, 0.0, 0.0)
        self.data = SimpleNamespace(lens=35.0, sensor_width=36.0)

    @property
    def matrix_world(self):
        rx, ry, rz = self.rotation_euler
        cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
        rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        matrix = np.eye(4)
        matrix[:3, :3] = rot_z @ rot_y @ rot_x
        matrix[:3, 3] = self.location
        return FakeMatrix(matrix)

def lens_for(blender_scene, config, angle):
    camera = LensCamera(config["camera_height_m"])
    y_aim = blender_scene.set_camera_angle(camera, angle, config["camera_height_m"])
    return blender_scene.fit_camera_lens(camera, config, y_aim), camera, y_aim

def test_lens_is_identical_across_speeds_and_grid_subsets_at_the_same_angle(gen, blender_scene, base_config):
    for angle in base_config["angles_deg"]:
        reference, _, _ = lens_for(blender_scene, base_config, angle)
        assert reference > 0
        variants = [
            gen.load_config(args(speeds="30", angles=str(angle))),
            gen.load_config(args(speeds="130", angles=str(angle))),
            gen.load_config(args(speeds="70,30,130", angles=",".join(map(str, sorted({angle, 90}))))),
            gen.load_config(args(speeds="50,60", angles="90,30,60")),
        ]
        for config in variants:
            if angle in config["angles_deg"]:
                assert lens_for(blender_scene, config, angle)[0] == reference  # exactly equal, not approx
        # repeated calls (a different call order) cannot change it either
        assert lens_for(blender_scene, base_config, angle)[0] == reference

def test_lens_differs_between_angles_but_follows_only_the_fit_speed(gen, blender_scene, base_config):
    lenses = {angle: lens_for(blender_scene, base_config, angle)[0] for angle in base_config["angles_deg"]}
    assert len(set(lenses.values())) > 1
    faster = dict(base_config, lens_fit_speed_kmh=100.0)
    assert lens_for(blender_scene, faster, 30)[0] != lenses[30]  # the reference speed defines the lens

def test_fixed_lens_override_is_used_for_every_angle(blender_scene, base_config):
    config = dict(base_config, camera_lens_mm=50.0)
    assert {lens_for(blender_scene, config, a)[0] for a in (30, 60, 90)} == {50.0}

@pytest.mark.parametrize("angle", [30, 60, 90])
@pytest.mark.parametrize("fraction", [0.0, 1.0])
def test_fitted_lens_keeps_the_car_in_view_at_both_envelope_endpoints(gen, blender_scene, base_config, angle, fraction):
    lens, camera, y_aim = lens_for(blender_scene, base_config, angle)
    inverse = camera.matrix_world.inverted()
    tan_half = camera.data.sensor_width / (2 * lens)
    box = base_config["fit_box_m"]
    support = gen.passage_phase_support
    for speed in base_config["speeds_kmh"]:
        sup = support(base_config, speed, y_aim)
        lo, hi = sup["middle_frame_support_y_m"]
        middle = lo + fraction * (hi - lo)  # an extreme phase: the middle frame at either interval end
        first = middle - sup["travel_m"] / 2
        step = speed / 3.6 / base_config["fps"]
        for index in range(base_config["frames_per_pass"]):
            center = first + index * step
            for x in (-box["width"] / 2, box["width"] / 2):
                for y in (-box["length"] / 2, box["length"] / 2):
                    for z in (0, box["height"]):
                        point = inverse @ (base_config["lane_offset_m"] + x, center + y, z)
                        assert point.z < 0
                        assert abs(point.x / point.z) <= tan_half + 1e-9
                        assert abs(point.y / point.z) <= tan_half + 1e-9

# ---------- metadata_writer ----------

def test_write_ground_truth_atomic_no_tmp_left(metadata_writer, tmp_path):
    pass_dir = tmp_path / "out" / "m" / "speed_030_angle_30"
    pass_dir.mkdir(parents=True)
    metadata_writer.write_ground_truth(pass_dir, {"a": "é"})
    assert json.loads((pass_dir / "ground_truth.json").read_text(encoding="utf-8")) == {"a": "é"}
    assert [p.name for p in pass_dir.iterdir()] == ["ground_truth.json"]  # no hidden temp files either

@pytest.mark.parametrize("name", ["ground_truth.json", "metadata.csv"])
def test_failed_publish_preserves_previous_file_and_cleans_temp(ctx, metadata_writer, monkeypatch, name):
    target = ctx.out / name
    target.write_text("previous content\n")
    def fail(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(metadata_writer, "os", SimpleNamespace(replace=fail))
    with pytest.raises(OSError, match="disk full"):
        if name.endswith("json"):
            metadata_writer.write_ground_truth(ctx.out, {"new": True})
        else:
            metadata_writer.rebuild_metadata(ctx.out, ctx.manifest)
    assert target.read_text() == "previous content\n"
    assert not list(ctx.out.glob("*.tmp"))

@pytest.mark.parametrize("kind", ALIAS_KINDS)
def test_writers_refuse_to_write_through_links_and_leave_the_target_untouched(metadata_writer, tmp_path, kind):
    out = tmp_path / "out"
    out.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "sentinel.txt").write_text("precious")
    make_alias(kind, out / "m", outside)
    pass_dir = out / "m" / "speed_030_angle_30"
    with pytest.raises(ValueError, match="symlink/junction"):
        metadata_writer.write_ground_truth(pass_dir, {"x": 1})
    assert [p.name for p in outside.iterdir()] == ["sentinel.txt"]
    assert (outside / "sentinel.txt").read_text() == "precious"

def test_metadata_target_that_is_a_file_symlink_is_refused(ctx, metadata_writer, tmp_path):
    victim = tmp_path / "victim.csv"
    victim.write_text("precious")
    try:
        (ctx.out / "metadata.csv").symlink_to(victim)
    except (OSError, NotImplementedError):
        pytest.skip("file symlinks are not permitted here")
    with pytest.raises(ValueError, match="symlink/junction"):
        metadata_writer.rebuild_metadata(ctx.out, ctx.manifest)
    assert victim.read_text() == "precious"

@pytest.mark.parametrize("damage", ["empty", "missing"])
def test_incomplete_frames_are_skipped_and_index_rebuild_is_idempotent(gen, ctx, metadata_writer, damage):
    good = add_pass(gen, ctx.out, ctx.config, ctx.manifest, "a", 30, 30)
    bad = add_pass(gen, ctx.out, ctx.config, ctx.manifest, "a", 40, 30)
    assert metadata_writer.read_ground_truth(good)["speed_kmh"] == 30
    complete = metadata_writer.read_complete_ground_truth(bad, ctx.manifest)
    assert complete["model_name"] == "a" and complete["fully_visible"] is True
    frame = bad / "frame_0002.png"
    frame.write_bytes(b"") if damage == "empty" else frame.unlink()
    assert metadata_writer.read_complete_ground_truth(bad, ctx.manifest) is None
    assert metadata_writer.rebuild_metadata(ctx.out, ctx.manifest) == 1
    first = (ctx.out / "metadata.csv").read_text()
    assert metadata_writer.rebuild_metadata(ctx.out, ctx.manifest) == 1
    assert (ctx.out / "metadata.csv").read_text() == first
    assert not list(ctx.out.glob("*.tmp"))

def test_missing_truth_means_a_partial_pass_but_malformed_truth_is_always_refused(gen, ctx, metadata_writer):
    pass_dir = add_pass(gen, ctx.out, ctx.config, ctx.manifest, "a", 30, 30)
    gt = pass_dir / "ground_truth.json"
    good = gt.read_text()
    gt.unlink()
    assert metadata_writer.read_ground_truth(pass_dir, ctx.manifest) is None
    assert metadata_writer.read_complete_ground_truth(pass_dir, ctx.manifest) is None
    for broken in ("{not json", "[]", json.dumps({"frames": [], "frames_per_pass": 0})):
        gt.write_text(broken)
        with pytest.raises(ValueError):
            metadata_writer.read_complete_ground_truth(pass_dir, ctx.manifest)
    gt.write_text(good)
    assert metadata_writer.read_complete_ground_truth(pass_dir, ctx.manifest) is not None

@pytest.mark.parametrize("mutate", [
    lambda d: d.update(model_name="b"),
    lambda d: d.update(model_file="b.glb"),
    lambda d: d.update(model_sha256="0" * 64),
    lambda d: d.update(generator_version=4),
    lambda d: d.update(generator_version=5),
    lambda d: d.update(normalization=None),
    lambda d: d["normalization"]["normalization_config"]["cleanup"].update(tiny_extent_m=9.0),
    lambda d: d.update(generator_version="6"),
    lambda d: d["generation_config"].update(fps=99),
    lambda d: d.update(fps=60),
    lambda d: d.update(frames_per_pass=4),
    lambda d: d.update(image_size=128),
    lambda d: d.update(speed_kmh=31),
    lambda d: d.update(speed_kmh=30.0),
    lambda d: d.update(camera_angle_deg=91),
    lambda d: d.update(camera_angle_deg=45),
    lambda d: d.update(speed_mps=9.0),
    lambda d: d.update(camera_height_m=6.0),
    lambda d: d.update(camera_lens_mm=0),
    lambda d: d.update(camera_lens_mm=float("nan")),
    lambda d: d.update(fully_visible="true"),
    lambda d: d.pop("fully_visible"),
    lambda d: d["frames"].pop(),
    lambda d: d["frames"][1].update(file="frame_0009.png"),
    lambda d: d["frames"][1].update(frame_index=7),
    lambda d: d["frames"][1].update(time_s=0.5),
    lambda d: d["frames"][2]["car_position_m"].__setitem__(1, d["frames"][2]["car_position_m"][1] + 0.01),
    lambda d: d["frames"][2]["car_position_m"].__setitem__(0, 0.0),
    lambda d: d["frames"][2]["car_position_m"].__setitem__(2, 0.2),
    lambda d: d["passage_phase"].update(fraction=1.0),
    lambda d: d["passage_phase"].update(fraction=-0.1),
    lambda d: d["passage_phase"].update(middle_y_m=d["passage_phase"]["middle_y_m"] + 0.5),
    lambda d: d["passage_phase"].pop("middle_frame_support_y_m"),
    lambda d: d["passage_phase"].update(middle_frame_support_y_m=[0.0, 1.0]),
    lambda d: d["passage_phase"].update(middle_frame_position_speed_independent=False),
    lambda d: d["passage_phase"].update(middle_frame_distribution="normal"),
    lambda d: d["passage_phase"].update(middle_frame_index=1),
    lambda d: d["passage_phase"].update(envelope_y_m=[0.0, 1.0]),
    lambda d: d["passage_phase"].update(first_frame_support_y_m=[0.0, 1.0]),
    lambda d: d["passage_phase"].update(travel_m=1.0),
    lambda d: d["passage_phase"].update(envelope_m=5.0),
    lambda d: d["normalization"].update(output_sha256="f" * 64),
], ids=lambda f: "")
def test_truth_schema_gates_validation_resume_indexing_and_deletion(gen, owned, project_models, metadata_writer, mutate):
    target = owned.passes[0]
    truth = json.loads((target / "ground_truth.json").read_text())
    metadata_writer.validate_ground_truth(truth, target, owned.manifest)  # valid control
    mutate(truth)
    (target / "ground_truth.json").write_text(json.dumps(truth))
    before = snapshot(owned.out)
    for consume in (
        lambda: metadata_writer.validate_ground_truth(truth, target, owned.manifest),
        lambda: metadata_writer.read_complete_ground_truth(target, owned.manifest),
        lambda: metadata_writer.rebuild_metadata(owned.out, owned.manifest),
        lambda: gen._owned_pass_files(target, "a", owned.manifest),
        lambda: gen.prepare_manifest(owned.out, owned.config, project_models),
        lambda: gen._reset_output(owned.out, project_models),
    ):
        with pytest.raises((ValueError, SystemExit), match="Invalid ground truth or manifest mismatch"):
            consume()
        assert snapshot(owned.out) == before

def test_rebuild_metadata_rows_columns_and_posix_paths(gen, ctx, metadata_writer):
    add_pass(gen, ctx.out, ctx.config, ctx.manifest, "b", 130, 90)
    add_pass(gen, ctx.out, ctx.config, ctx.manifest, "a", 30, 30, visible=False)
    add_pass(gen, ctx.out, ctx.config, ctx.manifest, "a", 40, 30)
    assert metadata_writer.rebuild_metadata(ctx.out, ctx.manifest) == 3
    rows = read_csv(ctx.out / "metadata.csv")[1]
    assert list(rows[0].keys()) == list(metadata_writer.METADATA_COLUMNS)
    assert [r["relative_pass_path"] for r in rows] == [
        "a/speed_030_angle_30", "a/speed_040_angle_30", "b/speed_130_angle_90"]
    assert all("\\" not in r["relative_pass_path"] and not Path(r["relative_pass_path"]).is_absolute()
               for r in rows)
    assert rows[0]["fully_visible"] == "false" and rows[1]["fully_visible"] == "true"
    assert rows[2] == {"relative_pass_path": "b/speed_130_angle_90", "model_name": "b", "speed_kmh": "130",
                       "camera_angle_deg": "90", "camera_height_m": "5.0", "fps": "30",
                       "frames_per_pass": "5", "fully_visible": "true"}

def test_rebuild_empty_dir_writes_header_only(metadata_writer, tmp_path):
    assert metadata_writer.rebuild_metadata(tmp_path) == 0
    lines = (tmp_path / "metadata.csv").read_text().strip().splitlines()
    assert lines == [",".join(metadata_writer.METADATA_COLUMNS)]
