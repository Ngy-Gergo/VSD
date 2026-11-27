"""Atomic ground-truth/metadata publication, partial passes and the metadata index."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import src.common.files as common_files
from conftest import ALIAS_KINDS, add_pass, make_alias, read_csv

pytestmark = pytest.mark.usefixtures("stub_import")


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
    # Both writers publish through the shared atomic_output; fail its final os.replace.
    monkeypatch.setattr(common_files, "os", SimpleNamespace(replace=fail))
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
