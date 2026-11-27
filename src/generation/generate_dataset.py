"""Generate fixed-camera vehicle speed sequences in Blender.

Run with: blender --background --python src/generation/generate_dataset.py -- [options]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
# Blender runs this file directly: siblings import by plain name, shared helpers via src.common.
sys.path[:0] = [str(entry) for entry in (SCRIPT_DIR, PROJECT_ROOT) if str(entry) not in sys.path]

from src.common.files import atomic_output, check_output_path, project_path  # noqa: E402
from blender_scene import (  # noqa: E402
    clear_scene, fit_camera_lens, set_camera_angle, setup_camera, setup_render_settings,
    setup_road, setup_sun,
)
from dataset_manifest import (  # noqa: E402
    build_manifest, changed_models, model_fingerprint, read_resumable_manifest,
)
from dataset_safety import (  # noqa: E402
    pass_path, preflight_scheduled_passes,
    project_relative, refuse_unowned, remove_invalidated_passes, reset_output,
    unowned_pass_paths, validate_reset_output, validate_save_blend,
)
from generation_config import (  # noqa: E402
    GENERATOR_VERSION, invariant_config, load_config, road_length,
)
from metadata_writer import (  # noqa: E402
    read_complete_ground_truth, rebuild_metadata, write_ground_truth,
)
from model_utils import (  # noqa: E402
    bounding_box_corners, find_models, load_normalized_model, remove_model,
)
from pass_sampling import sample_passage_phase, update_phase_support  # noqa: E402


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Generate synthetic speed sequences.")
    parser.add_argument("--config", type=Path, default=Path("configs/generation_config.json"))
    parser.add_argument("--models-dir", type=Path, default=Path("assets/models_normalized"))
    parser.add_argument("--output-dir", type=Path, default=Path("generated_dataset"))
    parser.add_argument("--models", help="Comma-separated model stems")
    parser.add_argument("--speeds", help="Comma-separated speeds in km/h")
    parser.add_argument("--angles", help="Comma-separated camera angles in degrees")
    for option in ("image_size", "render_samples", "fps", "frames_per_pass", "seed"):
        parser.add_argument("--" + option.replace("_", "-"), type=int)
    for option in ("camera_height_m", "camera_lens_mm", "road_width_m",
                   "dash_length_m", "dash_gap_m", "lane_offset_m",
                   "phase_envelope_m"):
        parser.add_argument("--" + option.replace("_", "-"), type=float)
    parser.add_argument("--save-blend", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--reset", action="store_true",
                        help="Delete only validated generator-owned output before generation")
    parser.add_argument("--reset-derived", action="store_true",
                        help="Also delete _flow_cache, _splits and _runs with --reset")
    args = parser.parse_args(argv)
    if args.reset_derived and not args.reset:
        parser.error("--reset-derived requires --reset")
    return args


def prepare_manifest(output_dir, config, models, reset=False, reset_derived=False,
                     save_blend=None, selected_models=None, input_paths=None):
    """Check the entire dataset, then reset or invalidate changed models, then publish the manifest.

    Nothing is deleted or written before the configuration, every model (also
    unselected ones), the preview destination and every existing or scheduled
    pass have been validated.
    """
    output_dir = project_relative(output_dir, PROJECT_ROOT)
    target = output_dir / "generation_manifest.json"
    metadata = output_dir / "metadata.csv"
    if input_paths is None:
        input_paths = ([project_path("configs/generation_config.json", PROJECT_ROOT), *models] +
                       [path.parent / "normalization_report.json" for path in models])
    input_paths = list(input_paths)
    validate_save_blend(save_blend, output_dir, input_paths)
    check_output_path(target, output_dir)
    check_output_path(metadata, output_dir)
    if metadata.exists() and not metadata.is_file():
        raise ValueError(f"Refusing non-file metadata target: {metadata}")
    invariant = invariant_config(config)
    fingerprints = {path.stem: model_fingerprint(path) for path in models}
    # Import every asset once, so broken geometry stops the run before any reset or invalidation.
    for path in models:
        root, objects = load_normalized_model(path)
        remove_model(root, objects)

    pass_dirs = [] if reset else sorted(output_dir.glob("*/speed_*_angle_*"))
    previous = {} if reset else read_resumable_manifest(target, invariant, bool(pass_dirs))
    recorded = previous.get("models", {})
    changed = changed_models(fingerprints, recorded)
    selected_names = {path.stem for path in (models if selected_models is None else selected_models)}
    unselected_changes = sorted(changed - selected_names)
    if unselected_changes:
        name = unselected_changes[0]
        raise SystemExit(f"model {name} changed; regenerate it with --models {name} or include it")
    for directory in pass_dirs:
        check_output_path(directory / "ground_truth.json", output_dir)
        refuse_unowned(unowned_pass_paths(directory, directory.parent.name, previous))
    invalidated = [directory for directory in pass_dirs if directory.parent.name in changed]

    phase_support = update_phase_support(previous.get("passage_phase", {}).get("by_angle_deg", {}), config)
    manifest = build_manifest(invariant, {**recorded, **fingerprints}, config, phase_support)
    if save_blend is not None and save_blend.parent == output_dir:
        manifest["preview_blend"] = save_blend.name
    elif "preview_blend" in previous:
        manifest["preview_blend"] = previous["preview_blend"]
    serialized = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    if reset:
        validate_reset_output(output_dir, input_paths, PROJECT_ROOT, reset_derived)
    preflight_scheduled_passes(output_dir, config, selected_names, previous or manifest, reset)

    # Every check passed: only now delete, then publish the new ownership record.
    if reset:
        reset_output(output_dir, input_paths, PROJECT_ROOT, reset_derived)
    remove_invalidated_passes(output_dir, invalidated, changed)
    output_dir.mkdir(parents=True, exist_ok=True)
    with atomic_output(target, output_dir) as handle:
        handle.write(serialized)
    if changed:
        rebuild_metadata(output_dir, manifest)
    return manifest


def animate_pass(root, config, speed_kmh, first_y):
    """Keyframe constant +Y motion with linear interpolation."""
    root.animation_data_clear()
    for action in list(bpy.data.actions):
        if action.users == 0:
            bpy.data.actions.remove(action)
    scene = bpy.context.scene
    count = config["frames_per_pass"]
    step = (speed_kmh / 3.6) / config["fps"]
    for index in range(count):
        root.location = (config["lane_offset_m"], first_y + index * step, 0)
        root.keyframe_insert(data_path="location", frame=index + 1)
    # Blender 5 slotted actions: layers -> strips -> channelbags -> fcurves.
    action = root.animation_data.action
    curves = (curve for layer in action.layers for strip in layer.strips
              for bag in strip.channelbags for curve in bag.fcurves)
    for curve in curves:
        for point in curve.keyframe_points:
            point.interpolation = "LINEAR"
    scene.frame_start = 1
    scene.frame_end = count
    scene.frame_set(1)


def stage_pass(root, camera, config, model_name, speed_kmh, angle_deg, camera_lens_mm):
    """Aim the camera, sample the passage phase and keyframe the car for one pass."""
    y_aim = set_camera_angle(camera, angle_deg, config["camera_height_m"])
    camera.data.lens = camera_lens_mm
    phase = sample_passage_phase(config, model_name, speed_kmh, angle_deg, y_aim)
    animate_pass(root, config, speed_kmh, phase["first_y_m"])
    return phase


def frame_is_visible(imported_objects, camera):
    """Project all car mesh bounding-box corners into the current camera frame."""
    scene = bpy.context.scene
    for corner in bounding_box_corners(imported_objects):
        point = world_to_camera_view(scene, camera, corner)
        if point.z <= 0 or not (0 <= point.x <= 1 and 0 <= point.y <= 1):
            return False
    return True


def save_preview(save_blend, pass_dir):
    """Save the currently prepared pass once, including when resuming."""
    if save_blend is None:
        return
    bpy.context.scene.render.filepath = str(pass_dir / "frame_0000.png")
    validate_save_blend(save_blend, pass_dir.parents[1], [])
    save_blend.parent.mkdir(parents=True, exist_ok=True)
    filepaths = bpy.context.preferences.filepaths
    save_version = filepaths.save_version
    try:
        filepaths.save_version = 0
        bpy.ops.wm.save_as_mainfile(filepath=str(save_blend))
    finally:
        filepaths.save_version = save_version
    print(f"[Saved] {save_blend}", flush=True)


def render_pass(model_path, imported_objects, root, camera, output_dir,
                config, speed_kmh, angle_deg, fingerprint, camera_lens_mm, save_blend=None):
    """Animate, validate, render, and write one sequence."""
    started = time.perf_counter()
    pass_dir = pass_path(output_dir, model_path.stem, speed_kmh, angle_deg)
    check_output_path(pass_dir / "ground_truth.json", output_dir)
    pass_dir.mkdir(parents=True, exist_ok=True)
    (pass_dir / "ground_truth.json").unlink(missing_ok=True)
    phase = stage_pass(root, camera, config, model_path.stem, speed_kmh, angle_deg, camera_lens_mm)
    scene = bpy.context.scene
    scene.render.filepath = str(pass_dir / "frame_0000.png")
    save_preview(save_blend, pass_dir)

    frames = []
    fully_visible = True
    for index in range(config["frames_per_pass"]):
        scene.frame_set(index + 1)
        if not frame_is_visible(imported_objects, camera):
            print(f"WARNING: {model_path.stem} speed={speed_kmh} angle={angle_deg} "
                  f"frame={index} car bounding box outside camera view", flush=True)
            fully_visible = False
        filename = f"frame_{index:04d}.png"
        scene.render.filepath = str(pass_dir / filename)
        bpy.ops.render.render(write_still=True)
        frames.append({"file": filename, "frame_index": index, "time_s": index / config["fps"],
                       "car_position_m": [float(value) for value in root.location]})

    # Published last, after all frames, so a pass without truth is a resumable partial pass.
    write_ground_truth(pass_dir, {
        "model_name": model_path.stem,
        "model_file": model_path.name,
        "model_sha256": fingerprint["sha256"],
        "normalization": fingerprint["normalization"],
        "generator_version": GENERATOR_VERSION,
        "passage_phase": phase,
        "speed_kmh": speed_kmh,
        "speed_mps": speed_kmh / 3.6,
        "camera_angle_deg": angle_deg,
        "camera_height_m": config["camera_height_m"],
        "camera_lens_mm": camera.data.lens,
        "generation_config": config,
        "fps": config["fps"],
        "frames_per_pass": config["frames_per_pass"],
        "image_size": config["image_size"],
        "frames": frames,
        "fully_visible": fully_visible,
    })
    print(f"[Pass] {model_path.stem} {speed_kmh:03d} km/h {angle_deg:02d} deg "
          f"{time.perf_counter() - started:.1f}s visible={fully_visible}", flush=True)


def setup_scene(config):
    """Build the fixed road scene and fit one camera lens per angle."""
    clear_scene()
    setup_road(config, config["road_length_m"])
    setup_sun()
    camera = setup_camera(config)
    setup_render_settings(config)
    bpy.context.scene.render.fps = config["fps"]
    camera_lenses = {}
    for angle in config["angles_deg"]:
        y_aim = set_camera_angle(camera, angle, config["camera_height_m"])
        camera_lenses[angle] = fit_camera_lens(camera, config, y_aim)
        print(f"[Camera] angle={angle} lens={camera_lenses[angle]:.6f} mm", flush=True)
    return camera, camera_lenses


def render_model(model_path, camera, camera_lenses, config, output_dir, manifest,
                 overwrite=False, save_blend=None):
    """Render every grid pass of one model, skipping complete ones unless overwriting.

    With save_blend, the model's first pass (rendered or skipped) is saved as the preview.
    """
    print(f"[Model] {model_path.name}", flush=True)
    model_started = time.perf_counter()
    before = set(bpy.data.objects)
    root = None
    try:
        root, imported = load_normalized_model(model_path, (config["lane_offset_m"], 0, 0))
        bpy.context.scene.camera = camera
        preview = save_blend
        for speed in config["speeds_kmh"]:
            for angle in config["angles_deg"]:
                pass_dir = pass_path(output_dir, model_path.stem, speed, angle)
                if not overwrite and read_complete_ground_truth(pass_dir, manifest):
                    if preview is not None:
                        stage_pass(root, camera, config, model_path.stem, speed, angle, camera_lenses[angle])
                        save_preview(preview, pass_dir)
                    print(f"[Skip] {model_path.stem} {speed:03d} km/h {angle:02d} deg", flush=True)
                else:
                    render_pass(model_path, imported, root, camera, output_dir, config, speed, angle,
                                manifest["models"][model_path.stem], camera_lenses[angle], preview)
                preview = None
    finally:
        remove_model(root, [obj for obj in bpy.data.objects if obj not in before])
        print(f"[Model done] {model_path.stem} {time.perf_counter() - model_started:.1f}s", flush=True)


def main():
    args = parse_args()
    try:
        config = load_config(args, PROJECT_ROOT)
        config["road_length_m"] = road_length(config)  # part of the recorded calibration
        camera, camera_lenses = setup_scene(config)
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        raise SystemExit(f"Invalid generation config: {exc}") from None
    models_dir = project_path(args.models_dir, PROJECT_ROOT)
    models = find_models(models_dir, args.models)
    all_models = find_models(models_dir, None)
    output_dir = project_relative(args.output_dir, PROJECT_ROOT)
    save_blend = project_relative(args.save_blend, PROJECT_ROOT) if args.save_blend else None
    input_paths = [project_path(args.config, PROJECT_ROOT), *all_models,
                   models_dir / "normalization_report.json"]
    manifest = prepare_manifest(output_dir, config, all_models, args.reset, args.reset_derived,
                                save_blend, models, input_paths)
    try:
        for index, model_path in enumerate(models):
            # Only the very first pass of the run is saved as the preview scene.
            render_model(model_path, camera, camera_lenses, config, output_dir, manifest,
                         args.overwrite, save_blend if index == 0 else None)
    finally:
        count = rebuild_metadata(output_dir, manifest)
        print(f"[Done] {count} complete passes indexed in {output_dir / 'metadata.csv'}", flush=True)


if __name__ == "__main__":
    main()
