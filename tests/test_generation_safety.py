"""Generator safety: scheduled-pass preflight, foreign files, --save-blend, reset order, scene helpers."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import ALIAS_KINDS, add_pass, args, make_alias, make_normalized_model, model_paths, snapshot

pytestmark = pytest.mark.usefixtures("stub_import")

def prepare(gen, ds, **kwargs):
    return gen.prepare_manifest(ds.out, ds.config, model_paths(ds.models), **kwargs)

# ---------- scheduled passes are preflighted (also with --overwrite and partial resume) ----------
def test_interrupted_pass_with_frames_but_no_truth_is_owned_and_resumable(gen, ctx):
    partial = add_pass(gen, ctx.out, ctx.config, ctx.manifest, "a", 30, 30)
    (partial / "ground_truth.json").unlink()
    (partial / "frame_0004.png").unlink()  # render stopped halfway
    before = snapshot(ctx.out)
    prepare(gen, ctx)  # accepted: nothing to refuse, nothing deleted
    assert set(before) <= set(snapshot(ctx.out))  # nothing was deleted
    assert (partial / "frame_0000.png").exists()

@pytest.mark.parametrize("foreign,mode", [
    ("notes.txt", "partial"), ("frame_0009.png", "partial"), ("ground_truth.json.bak", "partial"),
    ("sub/deep.txt", "partial"), ("my_render.exr", "complete"), ("keep.txt", "unselected"),
    ("thesis.docx", "empty"),
])
def test_foreign_scheduled_content_blocks_without_deletion(gen, ctx, foreign, mode):
    if mode == "empty":
        target = ctx.out / "a" / "speed_030_angle_30"
        target.mkdir(parents=True)
    else:
        target = add_pass(gen, ctx.out, ctx.config, ctx.manifest, "b" if mode == "unselected" else "a", 30, 30)
        if mode == "partial":
            (target / "ground_truth.json").unlink()
    victim = target / foreign
    victim.parent.mkdir(parents=True, exist_ok=True)
    victim.write_text("precious")
    before = snapshot(ctx.out)
    options = {"selected_models": [model_paths(ctx.models)[0]]} if mode == "unselected" else {}
    with pytest.raises(SystemExit, match="nothing deleted"):
        prepare(gen, ctx, **options)
    assert snapshot(ctx.out) == before and victim.read_text() == "precious"

@pytest.mark.parametrize("kind", ALIAS_KINDS)
@pytest.mark.parametrize("where", ["inside", "pass"])
def test_scheduled_alias_is_refused_with_target_untouched(gen, ctx, tmp_path, kind, where):
    precious = tmp_path / "precious"
    precious.mkdir()
    (precious / "x.txt").write_text("x")
    if where == "inside":
        target = add_pass(gen, ctx.out, ctx.config, ctx.manifest, "a", 30, 30) / "link"
    else:
        (ctx.out / "a").mkdir()
        target = ctx.out / "a" / "speed_030_angle_30"
    make_alias(kind, target, precious)
    with pytest.raises((SystemExit, ValueError), match="symlink/junction"):
        prepare(gen, ctx)
    assert list(precious.iterdir()) == [precious / "x.txt"] and (precious / "x.txt").read_text() == "x"

@pytest.mark.parametrize("selected", ["a", "b"])
def test_changed_model_requires_selection_before_invalidation(gen, ctx, selected):
    target = add_pass(gen, ctx.out, ctx.config, ctx.manifest, "a", 30, 30)
    make_normalized_model(ctx.models, "a", extras={"v": 2})
    only = [p for p in model_paths(ctx.models) if p.stem == selected]
    if selected == "b":
        before = snapshot(ctx.out)
        with pytest.raises(SystemExit, match="model a changed; regenerate it with --models a"):
            prepare(gen, ctx, selected_models=only)
        assert snapshot(ctx.out) == before and target.exists()
        prepare(gen, ctx)
    else:
        prepare(gen, ctx, selected_models=only)
    assert not target.exists()

# ---------- --save-blend ----------

@pytest.mark.parametrize("name", ["preview.txt", "preview", "preview.blend1", "preview.json", "preview.glb"])
def test_save_blend_must_end_in_blend(gen, ctx, name):
    with pytest.raises(ValueError, match=r"\.blend"):
        gen.validate_save_blend(ctx.out / name, ctx.out, model_paths(ctx.models))

def test_save_blend_must_not_collide_with_inputs(gen, ctx, tmp_path):
    asset = tmp_path / "scene.blend"
    asset.write_bytes(b"input")
    with pytest.raises(ValueError, match="collides with an input"):
        gen.validate_save_blend(asset, ctx.out, [asset])
    link_to_asset = tmp_path / "also.blend"
    try:
        link_to_asset.symlink_to(asset)
    except (OSError, NotImplementedError):
        pytest.skip("file symlinks are not permitted here")
    with pytest.raises(ValueError, match="collides with an input"):
        gen.validate_save_blend(link_to_asset, ctx.out, [asset])
    assert asset.read_bytes() == b"input"

def test_save_blend_location_rules(gen, ctx, tmp_path):
    gen.validate_save_blend(ctx.out / "preview.blend", ctx.out, [])          # directly in the ctx
    gen.validate_save_blend(tmp_path / "elsewhere" / "p.blend", ctx.out, [])     # or outside it
    with pytest.raises(ValueError, match="directly in the output directory"):
        gen.validate_save_blend(ctx.out / "a" / "preview.blend", ctx.out, [])
    (tmp_path / "dir.blend").mkdir()
    with pytest.raises(ValueError, match="not a file"):
        gen.validate_save_blend(tmp_path / "dir.blend", ctx.out, [])

@pytest.mark.parametrize("kind", ALIAS_KINDS)
def test_save_blend_through_a_link_is_refused(gen, ctx, tmp_path, kind):
    real = tmp_path / "real"
    real.mkdir()
    make_alias(kind, tmp_path / "linked", real)
    with pytest.raises(ValueError, match="symlink/junction"):
        gen.validate_save_blend(tmp_path / "linked" / "p.blend", ctx.out, [])
    assert list(real.iterdir()) == []

def test_invalid_save_blend_blocks_before_anything_is_deleted(gen, ctx):
    keep = add_pass(gen, ctx.out, ctx.config, ctx.manifest, "a", 30, 30)
    make_normalized_model(ctx.models, "a", extras={"v": 2})  # would invalidate pass a
    before = snapshot(ctx.out)
    with pytest.raises(ValueError, match=r"\.blend"):
        prepare(gen, ctx, save_blend=ctx.out / "preview.txt")
    assert snapshot(ctx.out) == before and keep.exists()

@pytest.mark.parametrize("mode", ["success", "failure", "disabled"])
def test_preview_save_restores_preferences_and_disables_backups(gen, ctx, mode):
    bpy = gen.fake_bpy
    paths = bpy.context.preferences.filepaths
    paths.save_version = 3
    save = bpy.ops.wm.save_as_mainfile
    save.reset_mock()
    def perform(filepath):
        assert paths.save_version == 0
        assert filepath == str(ctx.out / "preview.blend")
        if mode == "failure":
            raise RuntimeError("disk full")
    save.side_effect = perform
    try:
        if mode == "failure":
            with pytest.raises(RuntimeError, match="disk full"):
                gen.save_preview(ctx.out / "preview.blend", ctx.out / "a" / "speed_030_angle_30")
        else:
            gen.save_preview(None if mode == "disabled" else ctx.out / "preview.blend",
                             ctx.out / "a" / "speed_030_angle_30")
            if mode == "disabled":
                save.assert_not_called()
            else:
                save.assert_called_once()
    finally:
        save.side_effect = None
    assert paths.save_version == 3

# ---------- reset ordering and inputs ----------

def test_reset_deletes_passes_first_and_keeps_the_ownership_record_until_the_end(gen, owned, monkeypatch):
    removed = []
    real = gen._remove_tree

    def spy(directory):
        removed.append(directory.name)
        real(directory)

    monkeypatch.setattr(gen, "_remove_tree", spy)
    gen._reset_output(owned.out, model_paths(owned.models))
    assert removed == ["a", "b"] and list(owned.out.iterdir()) == []

def test_interrupted_reset_leaves_a_manifest_so_it_can_simply_be_rerun(gen, owned, monkeypatch):
    calls = []
    real = gen._remove_tree

    def crash_on_second(directory):
        calls.append(directory.name)
        if len(calls) == 2:
            raise OSError("antivirus lock")
        real(directory)

    monkeypatch.setattr(gen, "_remove_tree", crash_on_second)
    with pytest.raises(OSError, match="antivirus lock"):
        gen._reset_output(owned.out, model_paths(owned.models))
    assert (owned.out / "generation_manifest.json").is_file()   # ownership evidence survives
    assert (owned.out / "metadata.csv").is_file()
    assert not (owned.out / "a").exists() and (owned.out / "b").exists()
    monkeypatch.setattr(gen, "_remove_tree", real)
    gen._reset_output(owned.out, model_paths(owned.models))   # the second attempt validates and finishes
    assert list(owned.out.iterdir()) == []

@pytest.mark.parametrize("inside", ["config.json", "a/model.glb", "normalization_report.json"])
def test_reset_refuses_when_any_input_lives_inside_the_output(gen, owned, inside):
    victim = owned.out / inside
    victim.parent.mkdir(parents=True, exist_ok=True)
    victim.write_text("input")
    before = snapshot(owned.out)
    with pytest.raises(SystemExit, match="input"):
        gen._reset_output(owned.out, [*model_paths(owned.models), victim])
    assert snapshot(owned.out) == before and victim.read_text() == "input"

def test_prepare_manifest_passes_config_models_and_reports_as_inputs(gen, owned, monkeypatch):
    seen = {}
    real = gen._validate_reset_output

    def spy(output_dir, input_paths, reset_derived=False):
        seen["inputs"] = [Path(p) for p in input_paths]
        return real(output_dir, input_paths, reset_derived)

    monkeypatch.setattr(gen, "_validate_reset_output", spy)
    gen.prepare_manifest(owned.out, owned.config, model_paths(owned.models), reset=True)
    names = {p.name for p in seen["inputs"]}
    assert {"generation_config.json", "a.glb", "b.glb", "normalization_report.json"} <= names

# ---------- scene helpers (fake bpy) ----------
def test_clear_scene_removes_objects_directly_and_purges_orphans(gen, blender_scene, monkeypatch):
    bpy = gen.fake_bpy
    first, second = SimpleNamespace(name="Cube"), SimpleNamespace(name="Camera")
    removed = []

    class Objects(list):
        def remove(self, obj, do_unlink=False):
            removed.append((obj, do_unlink))

    monkeypatch.setattr(bpy.data, "objects", Objects([first, second]))
    bpy.ops.object.select_all.reset_mock()
    bpy.ops.object.delete.reset_mock()
    bpy.data.orphans_purge.reset_mock()
    blender_scene.clear_scene()
    assert removed == [(first, True), (second, True)]
    bpy.data.orphans_purge.assert_called_once_with(do_recursive=True)
    bpy.ops.object.delete.assert_not_called()      # no operator (and so no selection/context) dependence
    bpy.ops.object.select_all.assert_not_called()
