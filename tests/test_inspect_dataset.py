import json
import shutil
import struct
import sys
import zlib

import pytest

from conftest import (ROOT, build_dataset, edit_json, make_pass, png_bytes, png_chunk,
                      png_custom, read_csv, write_metadata)
from src.dataset_tools import dataset_common as dc
from src.dataset_tools import inspect_dataset as insp

PASS = "a/speed_030_angle_30"
SPECS = [("a", 30, 30), ("a", 40, 30), ("b", 30, 90)]


def run(monkeypatch, ds, *extra):
    monkeypatch.setattr(sys, "argv", ["inspect_dataset.py", "--dataset-dir", str(ds), *extra])
    return insp.main()


@pytest.fixture
def valid(dataset):
    build_dataset(dataset, SPECS)
    return dataset


@pytest.fixture
def with_manifest(dataset):
    build_dataset(dataset, SPECS, manifest=True)
    return dataset


def frame_path(ds, index=1):
    return ds / PASS / f"frame_{index:04d}.png"


def edit_truth(ds, mutate):
    return edit_json(ds / PASS / "ground_truth.json", mutate)


def transform_positions(data, axis, offset=0, scale=1, start=0, stop=None):
    for frame in data["frames"][start:stop]:
        position = frame["car_position_m"]
        position[axis] = position[axis] * scale + offset


def grid_file(tmp_path, speeds, angles):
    path = tmp_path / "grid.json"
    path.write_text(json.dumps({"speeds_kmh": speeds, "angles_deg": angles}))
    return path


def test_valid_dataset_report_and_missing_manifest_policy(monkeypatch, valid, tmp_path, capsys):
    out = tmp_path / "report.json"
    assert run(monkeypatch, valid, "--json-out", str(out)) == 0
    stdout = capsys.readouterr().out
    assert "Result: VALID" in stdout and "Missing generation_manifest.json" in stdout
    report = json.loads(out.read_text())
    assert report["valid"] and report["critical_issues"] == []
    assert report["total_passes"] == 3 and report["total_frames"] == 15
    assert report["per_model"] == {"a": 2, "b": 1} and report["coverage"]["30"]["30"] == 1
    assert any("Missing generation_manifest.json" in w for w in report["warnings"])
    strict = insp.inspect_dataset(valid, require_manifest=True)
    assert not strict["valid"] and any("--require-manifest" in i for i in strict["critical_issues"])
    assert run(monkeypatch, valid, "--require-manifest") == 1


@pytest.mark.parametrize("damage,fragment", [
    ("missing_frame", "Missing PNG: frame_0002.png"), ("extra_frame", "Unexpected PNG: frame_0009.png"),
    ("missing_truth", "Could not validate ground_truth.json"),
])
def test_incomplete_passes_are_invalid(monkeypatch, valid, capsys, damage, fragment):
    if damage == "missing_frame":
        frame_path(valid, 2).unlink()
    elif damage == "extra_frame":
        frame_path(valid, 9).write_bytes(b"x")
    else:
        (valid / PASS / "ground_truth.json").unlink()
    report = insp.inspect_dataset(valid)
    assert not report["valid"] and PASS in report["incomplete_passes"]
    assert any(fragment in i for i in report["critical_issues"])
    assert run(monkeypatch, valid) == 1
    assert "INVALID" in capsys.readouterr().out


@pytest.mark.parametrize("mutate,fragments,excluded", [
    (lambda d: transform_positions(d, 1, offset=.5, start=3, stop=4),
     ("car_position dy",), ()),
    (lambda d: transform_positions(d, 0, offset=.5),
     ("car_position x != lane_offset_m",), ("car_position dy",)),
    (lambda d: transform_positions(d, 1, scale=-1),
     ("car must move in +Y (dy > 0)", "car_position dy"), ()),
    (lambda d: d.update(speed_mps=5.0), ("speed_mps != speed_kmh / 3.6",), ()),
    (lambda d: d.update(camera_angle_deg=80), ("camera_angle_deg",), ()),
    (lambda d: transform_positions(d, 2, offset=.01, start=2, stop=3), ("|dx| and |dz| must be < 1e-3 m",), ()),
])
def test_motion_and_metadata_checks(valid, mutate, fragments, excluded):
    edit_truth(valid, mutate)
    report = insp.inspect_dataset(valid)
    assert not report["valid"]
    assert all(any(fragment in i for i in report["critical_issues"]) for fragment in fragments)
    assert all(not any(fragment in i for i in report["critical_issues"]) for fragment in excluded)


@pytest.mark.parametrize("delta,start,stop,flagged", [
    (1e-5, 1, 2, False), (.01, 2, None, True), (-.01, 2, None, True), (.0005, 2, None, False),
])
def test_spacing_tolerance_in_both_directions(valid, delta, start, stop, flagged):
    edit_truth(valid, lambda d: transform_positions(d, 1, offset=delta, start=start, stop=stop))
    report = insp.inspect_dataset(valid)
    assert any("car_position dy" in i for i in report["critical_issues"]) is flagged
    assert report["valid"] is not flagged


@pytest.mark.parametrize("kind", ["invisible", "orphan", "empty", "missing_metadata", "missing_directory"])
def test_invalid_dataset_reports_and_json_output(monkeypatch, dataset, tmp_path, kind):
    if kind == "invisible":
        build_dataset(dataset, [("a", 30, 30, False)])
    elif kind == "orphan":
        build_dataset(dataset, SPECS)
        make_pass(dataset, "c", 50, 50)
    elif kind == "empty":
        write_metadata(dataset, [])
    elif kind == "missing_directory":
        dataset = tmp_path / "missing"
    out = tmp_path / "sub" / "report.json"
    assert run(monkeypatch, dataset, "--json-out", str(out)) == 1
    report = json.loads(out.read_text())
    assert report["valid"] is False
    if kind == "invisible":
        assert report["fully_visible_false"] == [PASS]
    elif kind == "orphan":
        assert report["orphan_passes"] == ["c/speed_050_angle_50"]
    elif kind == "empty":
        assert any("zero metadata rows" in i for i in report["critical_issues"])


@pytest.mark.parametrize("bad", ["../x/speed_030_angle_30", "/abs/a/b", "C:/a/b", "a", "a/b/c", ""])
def test_unsafe_relative_paths_rejected(dataset, bad):
    with pytest.raises(ValueError):
        dc.relative_pass_path(dataset, bad)


def test_relative_pass_path_normalizes_backslashes(dataset):
    assert dc.relative_pass_path(dataset, "a\\speed_030_angle_30") == PASS


@pytest.mark.parametrize("updates,fragment", [
    ({"model_name": "other"}, "mismatch"), ({"fully_visible": "maybe"}, "fully_visible"),
    ({"frames_per_pass": "5.5"}, None),
])
def test_metadata_bad_values(dataset, updates, fragment):
    rows = build_dataset(dataset, [("a", 30, 30)])
    rows[0].update(updates)
    write_metadata(dataset, rows)
    with pytest.raises(ValueError, match=fragment):
        dc.read_metadata(dataset)


def test_metadata_missing_columns(dataset):
    (dataset / "metadata.csv").write_text("relative_pass_path,model_name\na/b,a\n")
    with pytest.raises(ValueError, match="missing columns"):
        dc.read_metadata(dataset)


def test_duplicate_model_speed_angle_flagged(dataset):
    rows = build_dataset(dataset, [("a", 30, 30)])
    shutil.copytree(dataset / PASS, dataset / "a/speed_30_angle_30")
    write_metadata(dataset, [rows[0], dict(rows[0], relative_pass_path="a/speed_30_angle_30")])
    assert any("Duplicate model/speed/angle" in i for i in insp.inspect_dataset(dataset)["critical_issues"])


def test_grid_missing_and_unexpected_passes(valid, tmp_path):
    report = insp.inspect_dataset(valid, grid_file(tmp_path, [999], [30]))
    assert not report["valid"] and report["missing_passes"]
    assert all(m["speed_kmh"] == 999 and m["camera_angle_deg"] == 30 for m in report["missing_passes"])
    assert sorted(report["unexpected_passes"]) == sorted(f"{m}/speed_{s:03d}_angle_{a:02d}" for m, s, a in SPECS)
    assert report["expected_passes"] == len(report["missing_passes"])


def test_grid_missing_pass_vs_full_grid(monkeypatch, dataset, tmp_path):
    models = sorted(p.stem for p in (ROOT / "assets/models").glob("*.glb"))
    if not models:
        pytest.skip("no models available to define the expected grid")
    build_dataset(dataset, [(m, 30, 30) for m in models])
    grid = grid_file(tmp_path, [30], [30])
    assert insp.inspect_dataset(dataset, grid)["valid"]
    assert run(monkeypatch, dataset, "--expected-grid", str(grid)) == 0
    victim = models[0]
    write_metadata(dataset, [r for r in read_csv(dataset / "metadata.csv")[1] if r["model_name"] != victim])
    shutil.rmtree(dataset / victim)
    report = insp.inspect_dataset(dataset, grid)
    assert not report["valid"]
    assert report["missing_passes"] == [{"model_name": victim, "speed_kmh": 30.0, "camera_angle_deg": 30.0}]
    assert run(monkeypatch, dataset, "--expected-grid", str(grid)) == 1


@pytest.mark.parametrize("content", [{"speeds_kmh": [], "angles_deg": [30]},
    {"speeds_kmh": [30, 30], "angles_deg": [30]}, {"speeds_kmh": [30]}, [1, 2]])
def test_bad_expected_grid_reported(valid, tmp_path, content):
    path = tmp_path / "grid.json"
    path.write_text(json.dumps(content))
    report = insp.inspect_dataset(valid, path)
    assert not report["valid"] and any("Could not read expected grid" in i for i in report["critical_issues"])


def png_without_data(truncated=False):
    ihdr = png_chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 4, 8, 2, 0, 0, 0))
    image = png_chunk(b"IDAT", zlib.compress((b"\x00" + b"\x25" * 12) * 4)[:-6]) if truncated else b""
    return b"\x89PNG\r\n\x1a\n" + ihdr + image + png_chunk(b"IEND", b"")


@pytest.mark.parametrize("build,fragment", [
    (lambda d: b"X" + d[1:], "invalid PNG signature"), (lambda d: b"", "invalid PNG signature"),
    (lambda d: d[:-10], "truncated"), (lambda d: d[:-12], "truncated"),
    (lambda d: d[:20] + bytes([d[20] ^ 0xFF]) + d[21:], "checksum"),
    (lambda d: d + b"junk", "after PNG IEND"), (lambda d: png_bytes(8), "dimensions 8x8 != image_size 4"),
    (lambda d: png_custom(4, raw=b"\x00" * 10), "decompressed size"),
    (lambda d: png_custom(4, raw=(b"\x00" + b"\x25" * 12) * 4 + b"\x00"), "decompressed size"),
    (lambda d: png_custom(4, filter_byte=5), "scanline filter"),
    (lambda d: png_custom(4, filter_byte=255), "scanline filter"),
    (lambda d: png_custom(4, raw=b"this is not a zlib stream", compress=False), "compressed data"),
    (lambda d: png_custom(4, interlace=1), "interlaced"),
    (lambda d: png_custom(4, after_iend=b"\x00"), "after PNG IEND"),
    (lambda d: png_without_data(), "missing image data"),
    (lambda d: png_without_data(True), "incomplete PNG zlib stream"),
] + [(lambda d, c=c, b=b: png_bytes(4, color_type=c, bit_depth=b), "RGB or RGBA with 8- or 16-bit depth")
     for c, b in [(0, 8), (3, 8), (4, 8), (2, 4), (2, 1)]])
def test_invalid_png_reports_only_the_damaged_frame(valid, build, fragment):
    path = frame_path(valid)
    path.write_bytes(build(path.read_bytes()))
    report = insp.inspect_dataset(valid)
    assert not report["valid"]
    issues = report["incomplete_passes"][PASS]
    assert any("Invalid PNG frame_0001.png" in i and fragment in i for i in issues), issues
    assert not any("frame_0000.png" in i or "frame_0002.png" in i for i in issues)


@pytest.mark.parametrize("options", [{"color_type": c, "bit_depth": b} for c in (2, 6) for b in (8, 16)] + [{"idat_parts": 5}])
def test_valid_png_formats_and_optional_size_check(valid, options):
    path = frame_path(valid)
    path.write_bytes(png_custom(4, **options))
    assert insp.inspect_dataset(valid)["valid"]
    dc.validate_png(path, 4)
    dc.validate_png(path, None)
    with pytest.raises(ValueError, match="dimensions"):
        dc.validate_png(path, 6)


def test_valid_manifest_and_legacy_extra_metrics(with_manifest):
    report = insp.inspect_dataset(with_manifest)
    assert report["valid"] and report["warnings"] == []
    edit_truth(with_manifest, lambda d: d["normalization"].update(scale=.4, reimport_check={"x": 1}))
    assert insp.inspect_dataset(with_manifest)["valid"]


@pytest.mark.parametrize("mutate,fragment", [
    (lambda d: d.update(generator_version=5), "generator_version != generation_manifest.json"),
    (lambda d: d.pop("generator_version"), "generator_version != generation_manifest.json"),
    (lambda d: d.update(model_sha256="0" * 64), "model_sha256 != manifest model sha256"),
    (lambda d: d["normalization"].update(normalizer_version=9), "normalization != manifest normalization"),
    (lambda d: d.update(normalization=None), "normalization != manifest normalization"),
    (lambda d: d["generation_config"].update(fps=24), "invariant config != generation_manifest.json"),
])
def test_truth_manifest_disagreement(with_manifest, mutate, fragment):
    edit_truth(with_manifest, mutate)
    report = insp.inspect_dataset(with_manifest)
    assert not report["valid"] and any(fragment in i for i in report["incomplete_passes"][PASS])


def test_model_absent_from_manifest(with_manifest):
    edit_json(with_manifest / "generation_manifest.json", lambda d: d["models"].pop("b"))
    assert any("Model is missing from generation_manifest.json" in i for i in insp.inspect_dataset(with_manifest)["critical_issues"])


@pytest.mark.parametrize("mutate", [
    lambda m: m.pop("generator_version"), lambda m: m.update(generator_version=0),
    lambda m: m.update(generator_version="6"), lambda m: m.update(generator_version=True),
    lambda m: m.update(invariant_config={}), lambda m: m.update(models={}),
    lambda m: m["models"]["a"].pop("normalization"),
    lambda m: m["models"]["a"]["normalization"].update(normalizer_version=0),
    lambda m: m["models"]["a"]["normalization"].pop("normalization_config"),
    lambda m: m["models"]["a"].update(sha256="A" * 64), lambda m: m["models"]["a"].update(sha256="ab"),
    lambda m: m["models"]["a"]["normalization"].update(output_sha256="0" * 64),
    lambda m: m["models"]["a"]["normalization"].update(source_sha256=None),
    "[]", "{broken",
])
def test_malformed_manifest_reported_without_crashing(with_manifest, mutate):
    path = with_manifest / "generation_manifest.json"
    if isinstance(mutate, str):
        path.write_text(mutate)
    else:
        edit_json(path, mutate)
    report = insp.inspect_dataset(with_manifest)
    assert not report["valid"] and any("Could not read generation_manifest.json" in i for i in report["critical_issues"])


@pytest.mark.parametrize("name", ["report.json", "sub/report.json"])
def test_json_out_inside_dataset_refused(monkeypatch, valid, capsys, name):
    target = valid / name
    assert run(monkeypatch, valid, "--json-out", str(target)) == 1
    assert "outside the dataset" in capsys.readouterr().err and not target.exists()


@pytest.mark.parametrize("supported", [True, False])
def test_models_dir_defines_expected_models(monkeypatch, valid, tmp_path, supported):
    models = tmp_path / "models"
    models.mkdir()
    for name in (("a.glb", "b.glb", "ignored.txt") if supported else ("readme.txt",)):
        (models / name).write_bytes(b"")
    grid = grid_file(tmp_path, [30, 40], [30, 90])
    report = insp.inspect_dataset(valid, grid, models)
    if supported:
        expected = {(m, s, a) for m in "ab" for s in (30, 40) for a in (30, 90)}
        assert report["expected_passes"] == len(expected) == 8
        got = {(i["model_name"], i["speed_kmh"], i["camera_angle_deg"]) for i in report["missing_passes"]}
        assert got == {(m, float(s), float(a)) for m, s, a in expected - set(SPECS)}
        assert run(monkeypatch, valid, "--expected-grid", str(grid), "--models-dir", str(models)) == 1
    else:
        assert any("No supported models" in i for i in report["critical_issues"])
