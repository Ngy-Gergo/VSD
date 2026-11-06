import argparse
import csv
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from conftest import ROOT

BLENDER = Path(r"E:\Blender\blender.exe")
SOURCE = ROOT / "assets" / "models" / "audi_a7.glb"
GEN_SCRIPT = ROOT / "src" / "generation" / "generate_dataset.py"
NORM_SCRIPT = ROOT / "src" / "generation" / "normalize_models.py"

pytestmark = [
    pytest.mark.blender,
    pytest.mark.skipif(not BLENDER.is_file(), reason="Blender not installed"),
    pytest.mark.skipif(not SOURCE.is_file(), reason="audi_a7.glb missing"),
]


def blender(script, *argv, timeout=900):
    cmd = [str(BLENDER), "--background", "--python-exit-code", "1", "--python", str(script), "--", *map(str, argv)]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=str(ROOT))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------- normalizer ----------
@pytest.fixture(scope="module")
def normalized(tmp_path_factory):
    norm = tmp_path_factory.mktemp("norm_out")
    result = blender(NORM_SCRIPT, "--input-dir", SOURCE.parent, "--output-dir", norm, "--models", "audi_a7")
    return norm, result


def snapshot_assets(norm):
    return {"asset": (norm / "audi_a7.glb").read_bytes(),
            "report": json.loads((norm / "normalization_report.json").read_text(encoding="utf-8"))}


@pytest.fixture(scope="module")
def verified(normalized):
    norm, _ = normalized
    before = snapshot_assets(norm)           # bytes captured before verify-only gets a chance to touch anything
    result = blender(NORM_SCRIPT, "--output-dir", norm, "--models", "audi_a7", "--verify-only")
    return norm, result, before


def test_normalizer_publishes_canonical_asset_report_and_visual_checks(normalized):
    norm, result = normalized
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    assert "[Normalized] audi_a7" in result.stdout
    asset = norm / "audi_a7.glb"
    assert asset.is_file() and asset.read_bytes()[:4] == b"glTF"
    assert not list(norm.glob("*.tmp.glb"))
    assert [p.name for p in norm.glob("*.glb")] == ["audi_a7.glb"]          # only the canonical asset is published
    staging = norm / "_tmp"
    assert not staging.exists() or not list(staging.iterdir())              # staged files are always cleaned up
    assert sha(SOURCE) != sha(asset)  # a new asset; the source is preserved
    assert SOURCE.is_file()

    report = json.loads((norm / "normalization_report.json").read_text(encoding="utf-8"))
    assert report["normalizer_version"] == 1
    entry = report["models"]["audi_a7"]
    assert entry["output_sha256"] == sha(norm / "audi_a7.glb")
    assert entry["source_sha256"] == sha(SOURCE)
    assert entry["normalizer_version"] == 1 and entry["output_file"] == "audi_a7.glb"
    assert entry["normalization_config"]["car_length_m"] == 4.5
    check = entry["reimport_check"]
    assert check["dimensions_m"]["y"] == pytest.approx(4.5, rel=0.01)
    assert abs(check["min_z_m"]) <= 0.002
    assert all(abs(v) <= 0.01 for v in check["center_xy_m"])
    assert entry["embedded_image_count"] >= 0 and entry["wheel_meshes"]
    gaps = entry["wheel_contact_gaps_m"]
    assert set(gaps) == {"rear_negative_x", "rear_positive_x", "front_negative_x", "front_positive_x"}
    assert all(abs(gap) <= 0.015 for gap in gaps.values()), gaps
    inspection = entry["visual_inspection"]
    assert inspection["wheels_on_ground"] is True and inspection["wheel_contact_tolerance_m"] == 0.015
    assert inspection["wheel_contact_gaps_m"] == gaps
    assert min(abs(g) for g in gaps.values()) <= 0.002        # at least one wheel touches the road plane
    for view in ("side", "top"):
        png = norm / "_checks" / f"audi_a7_{view}.png"
        assert png.is_file() and png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_verify_only_refreshes_checks_and_preserves_asset_and_provenance(verified, metadata_writer):
    norm, result, before = verified
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    assert "[Verified] audi_a7" in result.stdout
    checks = json.loads((norm / "_checks" / "canonical_checks.json").read_text(encoding="utf-8"))
    assert set(checks) == {"audi_a7"}
    item = checks["audi_a7"]
    assert item["sha256"] == sha(norm / "audi_a7.glb")
    assert item["dimensions_m"]["y"] == pytest.approx(4.5, rel=0.01)
    assert abs(item["min_z_m"]) <= 0.002 and item["wheel_meshes"]

    assert (norm / "audi_a7.glb").read_bytes() == before["asset"]            # byte-identical asset
    after = snapshot_assets(norm)
    old, new = before["report"]["models"]["audi_a7"], after["report"]["models"]["audi_a7"]
    assert after["report"]["normalizer_version"] == before["report"]["normalizer_version"]
    refreshed = {"reimport_check"}                                           # the only block verify may refresh
    assert {k: v for k, v in new.items() if k not in refreshed} == {k: v for k, v in old.items() if k not in refreshed}
    assert new["output_sha256"] == old["output_sha256"] == sha(norm / "audi_a7.glb")
    assert new["reimport_check"]["dimensions_m"] == pytest.approx(old["reimport_check"]["dimensions_m"])
    assert [p.name for p in norm.glob("*.glb")] == ["audi_a7.glb"]
    assert (metadata_writer._normalization_fingerprint(old, "audi_a7")
            == metadata_writer._normalization_fingerprint(new, "audi_a7"))      # passes stay valid


def test_verify_only_rejects_tampered_report(normalized, tmp_path):
    norm, _ = normalized
    copy = tmp_path / "norm"
    shutil.copytree(norm, copy)
    report_file = copy / "normalization_report.json"
    report = json.loads(report_file.read_text(encoding="utf-8"))
    report["models"]["audi_a7"]["output_sha256"] = "0" * 64
    report_file.write_text(json.dumps(report), encoding="utf-8")
    result = blender(NORM_SCRIPT, "--output-dir", copy, "--models", "audi_a7", "--verify-only")
    assert result.returncode != 0
    assert "Stale" in result.stdout + result.stderr or "stale" in result.stdout + result.stderr


# ---------- generator ----------
def generate(models, out, *extra, speeds="130", angles="90", model="audi_a7"):
    return blender(GEN_SCRIPT, "--models-dir", models, "--models", model, "--speeds", speeds, "--angles", angles,
                   "--output-dir", out, "--render-samples", "1", "--image-size", "64", *extra)


@pytest.fixture(scope="module")
def generated(normalized, tmp_path_factory):
    norm, norm_result = normalized
    assert norm_result.returncode == 0, "normalizer fixture failed"
    out = tmp_path_factory.mktemp("blender_out")
    return out, generate(norm, out), norm


def truth_of(out, folder="speed_130_angle_90"):
    return json.loads((out / "audi_a7" / folder / "ground_truth.json").read_text(encoding="utf-8"))


def test_generator_publishes_complete_pngs_accepted_by_the_inspector(generated):
    from src.dataset_tools.inspect_dataset import inspect_dataset

    out, result, _ = generated
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    assert "[Done] 1 complete passes" in result.stdout
    pass_dir = out / "audi_a7" / "speed_130_angle_90"
    pngs = sorted(p.name for p in pass_dir.glob("*.png"))
    assert pngs == [f"frame_{i:04d}.png" for i in range(5)]
    assert all((pass_dir / n).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" for n in pngs)
    assert sorted(p.name for p in pass_dir.iterdir()) == sorted(pngs + ["ground_truth.json"])   # nothing stray
    report = inspect_dataset(out, require_manifest=True)
    assert report["valid"], report["critical_issues"]      # includes fully_visible=true and PNG decoding
    assert report["fully_visible_false"] == [] and report["warnings"] == []


def test_generator_ground_truth(generated, gen):
    out, _, norm = generated
    data = truth_of(out)
    assert data["model_name"] == "audi_a7"
    assert data["speed_kmh"] == 130 and data["camera_angle_deg"] == 90
    assert data["frames_per_pass"] == 5 and len(data["frames"]) == 5
    assert data["speed_mps"] == pytest.approx(130 / 3.6)
    assert data["generator_version"] == 6
    assert data["fully_visible"] is True                       # the car is fully inside the frame
    assert data["model_sha256"] == sha(norm / "audi_a7.glb")
    assert data["normalization"]["output_sha256"] == data["model_sha256"]
    assert "car_length_m" not in data["generation_config"]
    step = 130 / 3.6 / data["fps"]
    positions = [f["car_position_m"] for f in data["frames"]]
    assert all(p[0] == pytest.approx(1.75) and p[2] == pytest.approx(0.0) for p in positions)  # lane, on the ground
    ys = [p[1] for p in positions]
    phase = data["passage_phase"]
    assert ys[0] == pytest.approx(phase["first_y_m"], abs=1e-4)
    lo, hi = phase["envelope_y_m"]
    assert lo - 1e-4 <= ys[0] and ys[-1] <= hi + 1e-4
    assert phase["travel_m"] == pytest.approx(4 * step, abs=1e-4)
    for a, b in zip(ys, ys[1:]):
        assert b - a == pytest.approx(step, abs=1e-4)
    expected = gen.sample_passage_phase(gen.load_config(argparse.Namespace(
        config=ROOT / "configs" / "generation_config.json", speeds=None, angles=None)),
        "audi_a7", 130, 90, 0.0)
    assert phase["fraction"] == pytest.approx(expected["fraction"])
    # the middle frame is what is sampled from the speed-independent interval
    assert phase["middle_y_m"] == pytest.approx(ys[2], abs=1e-4)
    m_lo, m_hi = phase["middle_frame_support_y_m"]
    assert m_lo <= phase["middle_y_m"] <= m_hi
    assert phase["middle_y_m"] == pytest.approx(m_lo + phase["fraction"] * (m_hi - m_lo), abs=1e-6)
    assert phase["middle_frame_position_speed_independent"] is True


def test_generator_indexes_pass_metadata_and_provenance(generated):
    out, _, norm = generated
    with (out / "metadata.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows == [{"relative_pass_path": "audi_a7/speed_130_angle_90", "model_name": "audi_a7",
                     "speed_kmh": "130", "camera_angle_deg": "90", "camera_height_m": "5.0", "fps": "30",
                     "frames_per_pass": "5", "fully_visible": "true"}]
    assert not [p for p in out.iterdir() if p.name.endswith(".tmp")]
    manifest = json.loads((out / "generation_manifest.json").read_text(encoding="utf-8"))
    assert manifest["generator"] == "VSD-generate_dataset" and manifest["generator_version"] == 6
    assert set(manifest["models"]) == {"audi_a7"}
    entry = manifest["models"]["audi_a7"]
    assert entry["sha256"] == sha(norm / "audi_a7.glb") and entry["normalization"]["normalizer_version"] == 1
    support = manifest["passage_phase"]["by_angle_deg"]["90"]
    assert support["middle_frame_support_y_m"][0] < support["middle_frame_support_y_m"][1]
    assert manifest["passage_phase"]["middle_frame_position_speed_independent"] is True


def test_generator_resume_skips_complete_pass(generated):
    out, _, norm = generated
    before = (out / "audi_a7" / "speed_130_angle_90" / "ground_truth.json").read_bytes()
    again = generate(norm, out)
    assert again.returncode == 0, again.stdout[-1500:] + again.stderr[-1500:]
    assert "[Skip] audi_a7" in again.stdout
    assert (out / "audi_a7" / "speed_130_angle_90" / "ground_truth.json").read_bytes() == before


@pytest.fixture
def dataset_copy(generated, tmp_path):
    out, _, norm = generated
    copy = tmp_path / "copy"
    shutil.copytree(out, copy)
    return copy, norm


def tree_bytes(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.mark.parametrize("interrupted", [True, False], ids=["resume-partial", "overwrite-complete"])
def test_rerender_preserves_deterministic_truth(dataset_copy, interrupted):
    out, norm = dataset_copy
    pass_dir = out / "audi_a7" / "speed_130_angle_90"
    original = json.loads((pass_dir / "ground_truth.json").read_text())
    if interrupted:
        (pass_dir / "ground_truth.json").unlink()                  # a crash before truth publication
        (pass_dir / "frame_0003.png").unlink()
        (pass_dir / "frame_0004.png").write_bytes(b"")             # half-written last frame
    result = generate(norm, out, *([] if interrupted else ["--overwrite"]))
    assert result.returncode == 0, result.stdout[-1500:] + result.stderr[-1500:]
    assert "[Pass] audi_a7" in result.stdout and "[Skip]" not in result.stdout     # re-rendered, not skipped
    assert sorted(p.name for p in pass_dir.glob("*.png")) == [f"frame_{i:04d}.png" for i in range(5)]
    assert all((pass_dir / f"frame_{i:04d}.png").stat().st_size > 100 for i in range(5))
    assert json.loads((pass_dir / "ground_truth.json").read_text()) == original   # deterministic result
    with (out / "metadata.csv").open(newline="", encoding="utf-8") as f:
        assert [r["relative_pass_path"] for r in csv.DictReader(f)] == ["audi_a7/speed_130_angle_90"]


@pytest.mark.parametrize("overwrite", [False, True])
@pytest.mark.parametrize("foreign", ["notes.txt", "frame_0009.png"])
def test_foreign_file_in_a_pass_directory_is_preserved_and_blocks_generation(dataset_copy, overwrite, foreign):
    out, norm = dataset_copy
    pass_dir = out / "audi_a7" / "speed_130_angle_90"
    (pass_dir / foreign).write_text("my own data")
    before = tree_bytes(out)
    result = generate(norm, out, *(["--overwrite"] if overwrite else []))
    assert result.returncode != 0
    assert "nothing deleted" in result.stdout + result.stderr
    assert tree_bytes(out) == before                               # foreign file AND every frame untouched
    assert (pass_dir / foreign).read_text() == "my own data"


def test_foreign_file_next_to_the_dataset_models_is_not_touched_by_overwrite(dataset_copy):
    out, norm = dataset_copy
    (out / "README_mine.txt").write_text("keep me")
    result = generate(norm, out, "--overwrite")
    assert result.returncode == 0, result.stdout[-1500:] + result.stderr[-1500:]
    assert (out / "README_mine.txt").read_text() == "keep me"


@pytest.mark.parametrize("option,fragment", [("--reset", "Refusing --reset"), ("--save-blend", ".blend")])
def test_invalid_output_options_leave_the_dataset_intact(dataset_copy, tmp_path, option, fragment):
    out, norm = dataset_copy
    before = tree_bytes(out)
    preview = tmp_path / "preview.txt"
    result = generate(norm, out, option, *([preview] if option == "--save-blend" else []))
    assert result.returncode != 0 and fragment in result.stdout + result.stderr
    assert tree_bytes(out) == before
    assert not preview.exists()


def test_preview_blend_is_saved_without_backup_files(dataset_copy, tmp_path):
    out, norm = dataset_copy
    preview = tmp_path / "previews" / "scene.blend"
    for _ in range(2):                                             # the second save would normally create .blend1
        result = generate(norm, out, "--save-blend", preview)
        assert result.returncode == 0, result.stdout[-1500:] + result.stderr[-1500:]
        assert "[Saved]" in result.stdout
    assert sorted(p.name for p in preview.parent.iterdir()) == ["scene.blend"]
    head = preview.read_bytes()[:7]
    assert head == b"BLENDER" or head[:4] == bytes([0x28, 0xB5, 0x2F, 0xFD])      # plain or zstd .blend
    assert preview.stat().st_size > 1000


# ---------- every camera/phase extreme stays fully visible ----------
def find_seed(gen, want_high):
    config = gen.load_config(argparse.Namespace(
        config=ROOT / "configs" / "generation_config.json", speeds=None, angles=None))
    y_aim = -config["camera_height_m"] / __import__("math").tan(__import__("math").radians(30))
    for seed in range(20000):
        fraction = gen.sample_passage_phase(dict(config, seed=seed), "audi_a7", 130, 30, y_aim)["fraction"]
        if (fraction > 0.995) if want_high else (fraction < 0.005):
            return seed
    raise AssertionError("no extreme seed found")


@pytest.mark.parametrize("end", ["low", "high"])
def test_fastest_closest_pass_at_each_envelope_endpoint_is_fully_visible(normalized, gen, tmp_path, end):
    norm, _ = normalized
    seed = find_seed(gen, end == "high")
    out = tmp_path / end
    result = generate(norm, out, "--seed", seed, speeds="130", angles="30")
    assert result.returncode == 0, result.stdout[-1500:] + result.stderr[-1500:]
    assert "WARNING" not in result.stdout                           # no frame left the camera view
    data = truth_of(out, "speed_130_angle_30")
    assert data["fully_visible"] is True
    phase = data["passage_phase"]
    m_lo, m_hi = phase["middle_frame_support_y_m"]
    assert (phase["middle_y_m"] - m_lo < 0.005 * (m_hi - m_lo)) if end == "low" else (m_hi - phase["middle_y_m"] < 0.005 * (m_hi - m_lo))
    ys = [f["car_position_m"][1] for f in data["frames"]]
    lo, hi = phase["envelope_y_m"]
    assert ys[0] >= lo - 1e-6 and ys[-1] <= hi + 1e-6              # the whole pass lies inside the fitted envelope
    if end == "low":
        assert ys[0] == pytest.approx(lo, abs=0.05 * (hi - lo))    # starts at the near edge of the envelope
    else:
        assert ys[-1] == pytest.approx(hi, abs=0.05 * (hi - lo))   # ends at the far edge
    from src.dataset_tools.inspect_dataset import inspect_dataset
    assert inspect_dataset(out, require_manifest=True)["valid"]


# ---------- strict canonical check ----------
def forge_report(models_dir, name, asset):
    entry = {"source_file": asset.name, "source_sha256": "1" * 64, "output_file": asset.name,
             "output_sha256": sha(asset), "normalizer_version": 1,
             "normalization_config": {"car_length_m": 4.5, "yaw_overrides_deg": {}, "z_offset_m": {},
                                      "cleanup": {"planar_height_m": 0.02, "planar_area_m2": 0.5,
                                                  "tiny_extent_m": 0.05, "ground_margin_m": 0.05,
                                                  "detached_margin_m": 0.05}},
             "overrides_used": {"yaw_deg": 0, "z_offset_m": 0}}
    (models_dir / "normalization_report.json").write_text(
        json.dumps({"normalizer_version": 1, "models": {name: entry}}), encoding="utf-8")


def test_generator_rejects_non_normalized_glb_with_clear_message(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    raw = models / "audi_a7.glb"
    shutil.copyfile(SOURCE, raw)
    forge_report(models, "audi_a7", raw)  # report matches the bytes, geometry is still raw
    out = tmp_path / "out"
    result = blender(GEN_SCRIPT, "--models-dir", models, "--models", "audi_a7", "--speeds", "30",
                     "--angles", "90", "--output-dir", out, "--render-samples", "1", "--image-size", "64")
    text = result.stdout + result.stderr
    assert result.returncode != 0
    assert "Non-canonical model audi_a7.glb" in text
    assert "normalize_models.py" in text
    assert not list(out.glob("*/*/frame_*.png")) and not (out / "generation_manifest.json").exists()


def test_generator_rejects_asset_without_normalization_report(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    shutil.copyfile(SOURCE, models / "audi_a7.glb")
    out = tmp_path / "out"
    result = blender(GEN_SCRIPT, "--models-dir", models, "--models", "audi_a7", "--speeds", "30",
                     "--angles", "90", "--output-dir", out)
    text = result.stdout + result.stderr
    assert result.returncode != 0
    assert "Missing/stale normalization report" in text and "normalize_models.py" in text
    assert not out.exists() or not list(out.glob("*/*/frame_*.png"))
