"""Model fingerprints and generation-manifest preparation: resume, invalidation, refusals."""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import (ALIAS_KINDS, CLEANUP, GAPS_OK, add_pass, args, edit_json, edit_report, make_alias,
                      make_glb, make_normalized_model, make_pass, model_paths, read_csv, report_path, snapshot)

pytestmark = pytest.mark.usefixtures("stub_import")


@pytest.fixture
def dataset_manifest(gen):
    return sys.modules["dataset_manifest"]


# ---------- fingerprints ----------
def test_fingerprint_shape_contains_only_stable_fields(dataset_manifest, models_dir):
    fp = dataset_manifest.model_fingerprint(models_dir / "a.glb")
    assert set(fp) == {"file", "sha256", "normalization"}
    assert fp["file"] == "a.glb"
    assert fp["sha256"] == hashlib.sha256((models_dir / "a.glb").read_bytes()).hexdigest()
    norm = fp["normalization"]
    assert set(norm) == {"output_sha256", "source_sha256", "normalizer_version", "normalization_config"}
    assert norm["output_sha256"] == fp["sha256"] and norm["normalizer_version"] == 1
    assert norm["normalization_config"] == {"car_length_m": 4.5, "cleanup": CLEANUP,
                                            "yaw_overrides_deg": {"a": 0}, "z_offset_m": {"a": 0}}

def test_fingerprint_ignores_diagnostics(dataset_manifest, models_dir):
    before = dataset_manifest.model_fingerprint(models_dir / "a.glb")

    def refresh(entry, report):
        entry.update(scale=0.123, wheel_meshes=["x", "y"], removed_objects=[{"name": "n"}],
                     reimport_check={"min_z_m": 0.0005, "dimensions_m": {"x": 1}},
                     dimensions_m={"x": 9}, material_count=7, embedded_image_count=3,
                     method="wheels", source_ground_z=1.0, auto_yaw_deg=90,
                     wheel_min_z_m={"w": 0.0}, lowest_wheel_z_m=0.0,
                     wheel_contact_gaps_m=GAPS_OK, final_scale_correction=1.0000001,
                     final_grounding_correction_m=1e-7, visual_inspection={"wheels_on_ground": True})
    edit_report(models_dir, "a", refresh)
    assert dataset_manifest.model_fingerprint(models_dir / "a.glb") == before

def test_fingerprint_ignores_other_models_overrides_in_the_shared_config(dataset_manifest, models_dir):
    before = dataset_manifest.model_fingerprint(models_dir / "b.glb")
    edit_report(models_dir, "b", lambda e, r: e["normalization_config"]["yaw_overrides_deg"].update(zzz=33.0))
    edit_report(models_dir, "b", lambda e, r: e["normalization_config"]["z_offset_m"].update(zzz=0.5))
    assert dataset_manifest.model_fingerprint(models_dir / "b.glb") == before

@pytest.mark.parametrize("change", [
    {"yaw": 90}, {"z_offset": 0.01}, {"cleanup": {"tiny_extent_m": 0.1}},
    {"source_sha": "6" * 64}, {"version": 2}, {"extras": {"changed": True}},
])
def test_fingerprint_changes_with_asset_or_applied_config(dataset_manifest, models_dir, change):
    before = dataset_manifest.model_fingerprint(models_dir / "a.glb")
    make_normalized_model(models_dir, "a", **change)
    after = dataset_manifest.model_fingerprint(models_dir / "a.glb")
    assert after != before
    if "extras" in change:
        assert after["sha256"] != before["sha256"] and after["normalization"] != before["normalization"]

@pytest.mark.parametrize("case", ["stale", "missing", "absent_model"])
def test_fingerprint_requires_a_current_report(dataset_manifest, models_dir, case):
    model = "c" if case == "absent_model" else "a"
    if case == "missing":
        report_path(models_dir).unlink()
    else:
        make_glb(models_dir / f"{model}.glb", extras={"edited": True})
    with pytest.raises(ValueError, match="Missing/stale normalization report") as exc:
        dataset_manifest.model_fingerprint(models_dir / f"{model}.glb")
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
def test_fingerprint_rejects_malformed_normalization_entries(dataset_manifest, models_dir, mutate):
    edit_report(models_dir, "a", mutate)
    with pytest.raises(ValueError, match="Missing/stale normalization report"):
        dataset_manifest.model_fingerprint(models_dir / "a.glb")

# ---------- manifest ----------
def test_fresh_manifest_contents(gen, base_config, models_dir, tmp_path, stub_import):
    out = tmp_path / "out"
    manifest = gen.prepare_manifest(out, base_config, model_paths(models_dir))
    on_disk = json.loads((out / "generation_manifest.json").read_text(encoding="utf-8"))
    assert on_disk == json.loads(json.dumps(manifest))
    assert on_disk["generator"] == "VSD-generate_dataset"
    assert on_disk["generator_version"] == gen.GENERATOR_VERSION == 6
    assert on_disk["invariant_config"] == json.loads(json.dumps(gen.invariant_config(base_config)))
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
