"""Dataset safety: pass paths, scheduled-pass preflight, --save-blend, and the --reset guard."""
import json
import shutil
import sys
from pathlib import Path

import pytest

from conftest import (ALIAS_KINDS, add_pass, edit_json, make_alias, make_normalized_model, model_paths,
                      report_path, snapshot)

pytestmark = pytest.mark.usefixtures("stub_import")


@pytest.fixture
def dataset_safety(gen):
    return sys.modules["dataset_safety"]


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
def test_save_blend_must_end_in_blend(dataset_safety, ctx, name):
    with pytest.raises(ValueError, match=r"\.blend"):
        dataset_safety.validate_save_blend(ctx.out / name, ctx.out, model_paths(ctx.models))

def test_save_blend_must_not_collide_with_inputs(dataset_safety, ctx, tmp_path):
    asset = tmp_path / "scene.blend"
    asset.write_bytes(b"input")
    with pytest.raises(ValueError, match="collides with an input"):
        dataset_safety.validate_save_blend(asset, ctx.out, [asset])
    link_to_asset = tmp_path / "also.blend"
    try:
        link_to_asset.symlink_to(asset)
    except (OSError, NotImplementedError):
        pytest.skip("file symlinks are not permitted here")
    with pytest.raises(ValueError, match="collides with an input"):
        dataset_safety.validate_save_blend(link_to_asset, ctx.out, [asset])
    assert asset.read_bytes() == b"input"

def test_save_blend_location_rules(dataset_safety, ctx, tmp_path):
    dataset_safety.validate_save_blend(ctx.out / "preview.blend", ctx.out, [])          # directly in the ctx
    dataset_safety.validate_save_blend(tmp_path / "elsewhere" / "p.blend", ctx.out, [])     # or outside it
    with pytest.raises(ValueError, match="directly in the output directory"):
        dataset_safety.validate_save_blend(ctx.out / "a" / "preview.blend", ctx.out, [])
    (tmp_path / "dir.blend").mkdir()
    with pytest.raises(ValueError, match="not a file"):
        dataset_safety.validate_save_blend(tmp_path / "dir.blend", ctx.out, [])

@pytest.mark.parametrize("kind", ALIAS_KINDS)
def test_save_blend_through_a_link_is_refused(dataset_safety, ctx, tmp_path, kind):
    real = tmp_path / "real"
    real.mkdir()
    make_alias(kind, tmp_path / "linked", real)
    with pytest.raises(ValueError, match="symlink/junction"):
        dataset_safety.validate_save_blend(tmp_path / "linked" / "p.blend", ctx.out, [])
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
def test_reset_deletes_passes_first_and_keeps_the_ownership_record_until_the_end(dataset_safety, owned, monkeypatch):
    removed = []
    real = dataset_safety.remove_tree

    def spy(directory):
        removed.append(directory.name)
        real(directory)

    monkeypatch.setattr(dataset_safety, "remove_tree", spy)
    dataset_safety.reset_output(owned.out, model_paths(owned.models), owned.root)
    assert removed == ["a", "b"] and list(owned.out.iterdir()) == []

def test_interrupted_reset_leaves_a_manifest_so_it_can_simply_be_rerun(dataset_safety, owned, monkeypatch):
    calls = []
    real = dataset_safety.remove_tree

    def crash_on_second(directory):
        calls.append(directory.name)
        if len(calls) == 2:
            raise OSError("antivirus lock")
        real(directory)

    monkeypatch.setattr(dataset_safety, "remove_tree", crash_on_second)
    with pytest.raises(OSError, match="antivirus lock"):
        dataset_safety.reset_output(owned.out, model_paths(owned.models), owned.root)
    assert (owned.out / "generation_manifest.json").is_file()   # ownership evidence survives
    assert (owned.out / "metadata.csv").is_file()
    assert not (owned.out / "a").exists() and (owned.out / "b").exists()
    monkeypatch.setattr(dataset_safety, "remove_tree", real)
    # The second attempt validates and finishes.
    dataset_safety.reset_output(owned.out, model_paths(owned.models), owned.root)
    assert list(owned.out.iterdir()) == []

@pytest.mark.parametrize("inside", ["config.json", "a/model.glb", "normalization_report.json"])
def test_reset_refuses_when_any_input_lives_inside_the_output(dataset_safety, owned, inside):
    victim = owned.out / inside
    victim.parent.mkdir(parents=True, exist_ok=True)
    victim.write_text("input")
    before = snapshot(owned.out)
    with pytest.raises(SystemExit, match="input"):
        dataset_safety.reset_output(owned.out, [*model_paths(owned.models), victim], owned.root)
    assert snapshot(owned.out) == before and victim.read_text() == "input"

def test_prepare_manifest_passes_config_models_and_reports_as_inputs(gen, dataset_safety, owned, monkeypatch):
    seen = {}
    real = dataset_safety.validate_reset_output

    def spy(output_dir, input_paths, project_root, reset_derived=False):
        seen["inputs"] = [Path(p) for p in input_paths]
        return real(output_dir, input_paths, project_root, reset_derived)

    monkeypatch.setattr(dataset_safety, "validate_reset_output", spy)
    gen.prepare_manifest(owned.out, owned.config, model_paths(owned.models), reset=True)
    names = {p.name for p in seen["inputs"]}
    assert {"generation_config.json", "a.glb", "b.glb", "normalization_report.json"} <= names

# ---------- pass paths ----------
def test_pass_path_canonical_and_inside_output(dataset_safety, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    assert dataset_safety.pass_path(out, "audi_a7", 30, 5) == out.resolve() / "audi_a7" / "speed_030_angle_05"
    for bad in ("../x", "..", "a/b", ""):
        with pytest.raises(ValueError):
            dataset_safety.pass_path(out, bad, 30, 30)

@pytest.mark.parametrize("kind", ALIAS_KINDS)
def test_pass_path_refuses_model_dir_that_is_a_link_to_outside(dataset_safety, tmp_path, kind):
    out = tmp_path / "out"
    out.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("precious")
    make_alias(kind, out / "evil", outside)
    with pytest.raises(ValueError, match="symlink/junction"):
        dataset_safety.pass_path(out, "evil", 30, 30)
    assert (outside / "keep.txt").read_text() == "precious" and list(outside.iterdir()) == [outside / "keep.txt"]

# ---------- --reset guard ----------
GEN_NAME = "VSD-generate_dataset"


def refuses_and_keeps(dataset_safety, owned, models, **kwargs):
    before = snapshot(owned.out)
    # An off-schema truth surfaces as ValueError, everything else as a SystemExit refusal.
    with pytest.raises((SystemExit, ValueError)):
        dataset_safety.reset_output(owned.out, models, owned.root, **kwargs)
    assert snapshot(owned.out) == before  # nothing deleted, not even owned items

def test_reset_deletes_only_owned_items_and_keeps_models(dataset_safety, owned, project_models):
    dataset_safety.reset_output(owned.out, project_models, owned.root)
    assert owned.out.is_dir() and list(owned.out.iterdir()) == []
    assert all(p.is_file() for p in project_models)
    assert report_path(project_models[0].parent).is_file()

def test_reset_empty_directory_ok_and_missing_directory_noop(dataset_safety, project, project_models):
    empty = project / "generated_dataset"
    empty.mkdir()
    dataset_safety.reset_output(empty, project_models, project)
    assert empty.is_dir()
    dataset_safety.reset_output(project / "never_created", project_models, project)
    assert not (project / "never_created").exists()

def test_reset_relative_path_resolved_from_project_root(dataset_safety, owned, project_models):
    dataset_safety.reset_output(Path("generated_dataset"), project_models, owned.root)
    assert list(owned.out.iterdir()) == []

@pytest.mark.parametrize("unknown", ["verification", "notes.txt", "other_model", "thesis.docx"])
@pytest.mark.parametrize("mode", ["reset", "derived", "prepare"])
def test_reset_refuses_foreign_top_level_content(gen, dataset_safety, owned, project_models, unknown, mode):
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
        refuses_and_keeps(dataset_safety, owned, project_models, reset_derived=mode == "derived")

@pytest.mark.parametrize("case", ["verification", "diagnostics", "interrupted", "empty_model"])
def test_reset_accepts_owned_variants(dataset_safety, owned, project_models, case):
    if case == "verification":
        (owned.out / "verification_report.json").write_text("{}")
    elif case == "diagnostics":
        edit_json(owned.passes[2] / "ground_truth.json", lambda d: d["normalization"].update(scale=0.3))
    elif case == "interrupted":
        (owned.passes[2] / "ground_truth.json").unlink()
    else:
        shutil.rmtree(owned.passes[2])
        assert list((owned.out / "b").iterdir()) == []
    dataset_safety.reset_output(owned.out, project_models, owned.root)
    assert list(owned.out.iterdir()) == []

@pytest.mark.parametrize("case", ["notes.txt", "frame_0007.png", "sub/", "model_dir", "interrupted", "misnamed"])
def test_reset_refuses_foreign_pass_content(dataset_safety, owned, project_models, case):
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
    refuses_and_keeps(dataset_safety, owned, project_models)
    if case in ("notes.txt", "frame_0007.png", "my_notes.txt"):
        assert (target / case).read_text() == "precious"

def test_reset_refuses_unknown_blend_but_allows_manifest_declared_preview(dataset_safety, owned, project_models):
    (owned.out / "my_work.blend").write_bytes(b"precious")
    refuses_and_keeps(dataset_safety, owned, project_models)
    (owned.out / "my_work.blend").unlink()
    manifest_path = owned.out / "generation_manifest.json"
    data = json.loads(manifest_path.read_text())
    (owned.out / "custom.blend").write_bytes(b"b")
    data["preview_blend"] = "custom.blend"
    manifest_path.write_text(json.dumps(data))
    dataset_safety.reset_output(owned.out, project_models, owned.root)
    assert list(owned.out.iterdir()) == []

@pytest.mark.parametrize("name", ["_flow_cache", "_splits", "_runs"])
@pytest.mark.parametrize("through_prepare", [False, True])
def test_reset_derived_dirs_require_explicit_flag(gen, dataset_safety, owned, project_models, name, through_prepare):
    derived = owned.out / name / "deep"
    derived.mkdir(parents=True)
    (derived / "x.bin").write_bytes(b"x")
    def reset(allow=False):
        if through_prepare:
            return gen.prepare_manifest(owned.out, owned.config, project_models, reset=True, reset_derived=allow)
        return dataset_safety.reset_output(owned.out, project_models, owned.root, reset_derived=allow)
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
def test_reset_requires_valid_owned_manifest(dataset_safety, owned, project_models, mutate):
    path = owned.out / "generation_manifest.json"
    data = json.loads(path.read_text())
    mutate(data)
    path.write_text(json.dumps(data))
    refuses_and_keeps(dataset_safety, owned, project_models)

def test_reset_refuses_missing_or_corrupt_manifest_in_nonempty_dir(dataset_safety, owned, project_models):
    manifest = owned.out / "generation_manifest.json"
    manifest.write_text("{broken")
    refuses_and_keeps(dataset_safety, owned, project_models)
    manifest.unlink()
    refuses_and_keeps(dataset_safety, owned, project_models)

def test_reset_refuses_dir_with_only_metadata_csv(dataset_safety, project, project_models):
    d = project / "legacy"
    d.mkdir()
    (d / "metadata.csv").write_text("x")
    with pytest.raises(SystemExit):
        dataset_safety.reset_output(d, project_models, project)
    assert (d / "metadata.csv").exists()

@pytest.mark.parametrize("case", ["volume", "project", "parent", "grandparent", "models", "outside", "mixed", "file"])
def test_reset_refuses_unsafe_targets(dataset_safety, project, project_models, tmp_path, case):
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
        dataset_safety.reset_output(target, inputs, project)
    assert snapshot(project) == before and all(p.exists() for p in project_models)
    if case == "outside":
        assert (target / "metadata.csv").read_text() == "precious"
    elif case == "file":
        assert target.read_text() == "precious"

@pytest.mark.parametrize("name", ["src", "configs", "assets", "tests", "docs", "splits",
                                  "training_runs", "presentation", ".git", ".venv"])
def test_reset_refuses_protected_folders_and_their_children(dataset_safety, project, project_models, name):
    (project / name / "sub").mkdir(parents=True, exist_ok=True)
    for path in (project / name, project / name / "sub"):
        with pytest.raises(SystemExit):
            dataset_safety.reset_output(path, project_models, project)
    assert (project / name / "sub").exists()

@pytest.mark.parametrize("kind", ALIAS_KINDS)
def test_reset_refuses_symlink_or_junction_target(dataset_safety, owned, project, project_models, kind):
    link = project / "link_dataset"
    make_alias(kind, link, owned.out)
    before = snapshot(owned.out)
    with pytest.raises(SystemExit, match="symlink/junction"):
        dataset_safety.reset_output(link, project_models, project)
    assert snapshot(owned.out) == before and (owned.out / "metadata.csv").exists()

@pytest.mark.parametrize("kind", ALIAS_KINDS)
@pytest.mark.parametrize("where", ["_runs", "pass_dir", "model_dir"])
def test_reset_refuses_alias_inside_dataset(dataset_safety, owned, project_models, tmp_path, kind, where):
    precious = tmp_path.resolve() / "precious"
    precious.mkdir()
    (precious / "x.txt").write_text("x")
    if where == "_runs":
        make_alias(kind, owned.out / "_runs", precious)
    elif where == "pass_dir":
        make_alias(kind, owned.out / "b" / "speed_040_angle_30", precious)
    else:
        make_alias(kind, owned.out / "zzz_model", precious)
    refuses_and_keeps(dataset_safety, owned, project_models, reset_derived=True)
    assert [p.name for p in precious.iterdir()] == ["x.txt"] and (precious / "x.txt").read_text() == "x"

def test_reset_refuses_dotdot_path(dataset_safety, owned, project, project_models):
    with pytest.raises(SystemExit):
        dataset_safety.reset_output(project / "generated_dataset" / ".." / "generated_dataset", project_models,
                                    project)
    assert (owned.out / "metadata.csv").exists()

def test_prepare_manifest_reset_regenerates_clean_manifest(gen, owned, project_models):
    changed = dict(owned.config, fps=60)
    with pytest.raises(SystemExit, match="--reset"):
        gen.prepare_manifest(owned.out, changed, project_models)
    new = gen.prepare_manifest(owned.out, changed, project_models, reset=True)
    assert not any(p.exists() for p in owned.passes)
    assert new["invariant_config"]["fps"] == 60 and new["generator"] == GEN_NAME
    assert not (owned.out / "metadata.csv").exists()

# ---------- one ground-truth schema gates validation, resume, indexing and deletion ----------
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
def test_truth_schema_gates_validation_resume_indexing_and_deletion(gen, dataset_safety, owned, project_models,
                                                                   metadata_writer, mutate):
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
        lambda: dataset_safety.owned_pass_files(target, "a", owned.manifest),
        lambda: gen.prepare_manifest(owned.out, owned.config, project_models),
        lambda: dataset_safety.reset_output(owned.out, project_models, owned.root),
    ):
        with pytest.raises((ValueError, SystemExit), match="Invalid ground truth or manifest mismatch"):
            consume()
        assert snapshot(owned.out) == before
