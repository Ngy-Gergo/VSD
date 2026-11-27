"""Bake source vehicles into canonical, self-contained GLB assets with visual checks.

Run with Blender --background --python src/generation/normalize_models.py -- [options].
Yaw overrides precede automatic length alignment; verify +Y visually.
"""

import argparse
import copy
import json
import math
import os
import struct
import sys
import uuid
from pathlib import Path

import bpy
from mathutils import Vector

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
# Blender runs this file directly: siblings import by plain name, shared helpers via src.common.
sys.path[:0] = [str(entry) for entry in (SCRIPT_DIR, PROJECT_ROOT) if str(entry) not in sys.path]

from src.common.files import (  # noqa: E402
    atomic_output, check_output_path, file_sha256, project_path, read_json,
)
from blender_scene import clear_scene, setup_render_settings, setup_sun  # noqa: E402
from dataset_manifest import model_fingerprint  # noqa: E402
from metadata_writer import normalization_fingerprint  # noqa: E402
from model_utils import (  # noqa: E402
    CANONICAL_LENGTH_M, find_models, import_model, model_bounds, validate_normalized_model,
    world_vertices,
)
from normalization_utils import normalize_model  # noqa: E402

NORMALIZER_VERSION = 1
DEFAULT_CONFIG = {
    "car_length_m": 4.5, "yaw_overrides_deg": {}, "z_offset_m": {},
    "cleanup": {"planar_height_m": 0.02, "planar_area_m2": 0.5,
                "tiny_extent_m": 0.05, "ground_margin_m": 0.05,
                "detached_margin_m": 0.05},
}
WHEEL_CONTACT_TOLERANCE_M = 0.015


def load_config(path):
    config = copy.deepcopy(DEFAULT_CONFIG)
    supplied = read_json(project_path(path), encoding="utf-8-sig")
    config.update({key: value for key, value in supplied.items() if key != "cleanup"})
    config["cleanup"].update(supplied.get("cleanup", {}))
    if config["car_length_m"] != CANONICAL_LENGTH_M:
        raise ValueError("The canonical vehicle contract requires car_length_m = 4.5")
    for key, value in config["cleanup"].items():
        if not math.isfinite(float(value)) or float(value) <= 0:
            raise ValueError(f"cleanup.{key} must be positive and finite")
        config["cleanup"][key] = float(value)
    for key in ("yaw_overrides_deg", "z_offset_m"):
        if not isinstance(config[key], dict):
            raise ValueError(f"{key} must be a model-name-to-number mapping")
        for name, value in config[key].items():
            if not math.isfinite(float(value)):
                raise ValueError(f"Invalid {key} override for {name}")
            config[key][name] = float(value)
    return config


def _wheel_contact_gaps(wheels):
    """Signed minimum Z of wheel geometry in each XY quadrant (+Y is front)."""
    contacts = {}
    for obj in wheels:
        points = world_vertices(obj)
        for side, x_sign in (("negative_x", -1), ("positive_x", 1)):
            for axle, y_sign in (("rear", -1), ("front", 1)):
                quadrant = points[(points[:, 0] * x_sign > 0) & (points[:, 1] * y_sign > 0)]
                if len(quadrant):
                    key = f"{axle}_{side}"
                    contacts[key] = min(contacts.get(key, math.inf), float(quadrant[:, 2].min()))
    return contacts


def bake_vehicle(objects, stem, car_length_m, report):
    """Evaluate modifiers, bake world transforms, and join at the world origin."""
    bpy.ops.object.select_all(action="DESELECT")
    meshes = [obj for obj in objects if obj.type == "MESH"]
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.convert(target="MESH")
    meshes = list(bpy.context.selected_objects)
    for obj in meshes:
        matrix = obj.matrix_world.copy()
        obj.parent = None
        obj.matrix_world = matrix
        obj.animation_data_clear()
    bpy.context.view_layer.update()
    # normalize_model is the only place that derives and applies the canonical
    # transform. Conversion and unparenting must preserve that geometry.
    lower, upper = model_bounds(meshes)
    if (not math.isclose(upper[1] - lower[1], car_length_m, rel_tol=0, abs_tol=0.00001) or
            any(abs(value) > 0.00001 for value in (lower[:2] + upper[:2]) / 2)):
        raise ValueError(f"Baking changed the canonical length or center of {stem}")
    wheels = [obj for obj in meshes if obj.name in report["wheel_meshes"]]
    ground = min(float(world_vertices(obj)[:, 2].min()) for obj in wheels or meshes)
    if not math.isclose(ground, report["overrides_used"]["z_offset_m"], rel_tol=0, abs_tol=0.00001):
        raise ValueError(f"Baking changed the canonical grounding of {stem}")
    report["wheel_min_z_m"] = {
        obj.name: float(world_vertices(obj)[:, 2].min()) for obj in wheels}
    report["lowest_wheel_z_m"] = min(report["wheel_min_z_m"].values(), default=None)
    report["wheel_contact_gaps_m"] = _wheel_contact_gaps(wheels)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True, isolate_users=True)
    bpy.ops.object.join()
    vehicle = bpy.context.object
    vehicle.name = stem
    vehicle.data.name = stem + "_Mesh"
    # transform_apply(location=True) places the origin at world zero, retaining
    # the baked vertex coordinates and all material slots/texture references.
    for obj in list(bpy.context.scene.objects):
        if obj != vehicle:
            if obj.type in {"EMPTY", "ARMATURE"}:
                report["removed_objects"].append(
                    {"name": obj.name, "reason": "hierarchy baked into canonical mesh"})
            bpy.data.objects.remove(obj, do_unlink=True)
    validate_normalized_model([vehicle], stem)
    return vehicle


def render_checks(stem, checks_dir):
    """Render the re-imported GLB from a low side view and from above (+Y up)."""
    checks_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    data = bpy.data.cameras.new("CheckCamera")
    camera = bpy.data.objects.new("CheckCamera", data)
    bpy.context.collection.objects.link(camera)
    scene.camera = camera
    setup_render_settings({"image_size": 900, "render_samples": 32})
    scene.render.resolution_y = 650
    setup_sun()
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, -0.103))
    floor = bpy.context.object
    floor.dimensions = (200, 200, 0.2)
    material = bpy.data.materials.new("CheckFloor")
    material.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (
        0.33, 0.36, 0.39, 1)
    floor.data.materials.append(material)
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 5.8
    camera.location = (10, 0, 0.5)
    camera.rotation_euler = Vector((-1, 0, 0)).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(checks_dir / f"{stem}_side.png")
    bpy.ops.render.render(write_still=True)
    # A floor label makes the canonical heading explicit without touching assets.
    bpy.ops.object.text_add(location=(1.45, 1.2, 0.01))
    label = bpy.context.object
    label.data.body = "+Y\nFRONT"
    label.data.size = 0.23
    camera.location = (0.35, 0, 10)
    camera.rotation_euler = (0, 0, 0)
    camera.data.ortho_scale = 7.6
    scene.render.filepath = str(checks_dir / f"{stem}_top.png")
    bpy.ops.render.render(write_still=True)


def _read_glb_document(path):
    """Return the JSON chunk of a binary glTF after checking its container header."""
    with path.open("rb") as handle:
        magic, version, length, json_length, chunk_type = struct.unpack("<4sIIII", handle.read(20))
        if (magic != b"glTF" or version != 2 or length != path.stat().st_size or
                chunk_type != 0x4E4F534A or json_length > length - 20):
            raise ValueError(f"Invalid GLB container: {path}")
        return json.loads(handle.read(json_length))


def verify_export(output, checks_dir=None):
    """Discard the source scene and validate the actual GLB through a fresh import."""
    clear_scene()
    imported = import_model(output)
    metrics = validate_normalized_model(imported, output.name)
    asset = _read_glb_document(output)
    if (any(buffer.get("uri") for buffer in asset.get("buffers", [])) or
            any("bufferView" not in image for image in asset.get("images", []))):
        raise ValueError(f"Normalized GLB must embed all geometry and textures: {output}")
    metrics["material_count"] = len(asset.get("materials", []))
    metrics["embedded_image_count"] = len(asset.get("images", []))
    if checks_dir is not None:
        render_checks(output.stem, checks_dir)
    return metrics


def write_report(path, report):
    with atomic_output(path, path.parent) as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def _overrides_for(config, model_name):
    return {"yaw_deg": config["yaw_overrides_deg"].get(model_name, 0),
            "z_offset_m": config["z_offset_m"].get(model_name, 0)}


def applied_config_matches(entry, config, model_name):
    """Compare only the configuration applied to this model, not the whole config file."""
    try:
        current = {key: entry[key] for key in
                   ("output_sha256", "source_sha256", "normalizer_version")} | {
            "normalization_config": config,
            "overrides_used": _overrides_for(config, model_name)}
        return (normalization_fingerprint(entry, model_name)["normalization_config"] ==
                normalization_fingerprint(current, model_name)["normalization_config"])
    except (AttributeError, KeyError, TypeError, ValueError):
        return False


def report_wheel_contacts(entry, source_dir):
    """Recover wheel measurements for legacy joined assets without editing them."""
    if "wheel_contact_gaps_m" not in entry:
        source = source_dir / entry["source_file"]
        if file_sha256(source) != entry["source_sha256"]:
            raise ValueError(f"Cannot measure wheel contacts from changed source: {source}")
        clear_scene()
        imported = import_model(source)
        config = entry["normalization_config"]
        measured = {"overrides_used": entry["overrides_used"]}
        normalize_model(imported, config["car_length_m"],
                        measured["overrides_used"]["yaw_deg"],
                        measured["overrides_used"]["z_offset_m"], measured, config["cleanup"])
        bake_vehicle(imported, source.stem, config["car_length_m"], measured)
        # Legacy reports record a final, sub-micrometre bake correction.
        scale = entry.get("final_scale_correction", 1.0)
        offset = entry.get("final_grounding_correction_m", 0.0)
        entry["wheel_contact_gaps_m"] = {
            key: value * scale + offset for key, value in measured["wheel_contact_gaps_m"].items()}
    inspection = entry.setdefault("visual_inspection", {})
    contacts = entry["wheel_contact_gaps_m"]
    inspection.update({
        "wheel_contact_gaps_m": contacts,
        "wheel_contact_measurement": "signed minimum Z of wheel geometry in each XY quadrant; +Y is front",
        "wheel_contact_tolerance_m": WHEEL_CONTACT_TOLERANCE_M,
        "wheels_on_ground": len(contacts) == 4 and all(
            abs(gap) <= WHEEL_CONTACT_TOLERANCE_M for gap in contacts.values()),
        "wheels_on_ground_definition": "All four wheel contact gaps are within a 15 mm tolerance of z=0.",
        "source_geometry_limitation": "Small wheel height differences (3-11 mm) are accepted source geometry; no per-wheel correction is applied.",
    })


def _is_current(entry, output, source, config, verify_only):
    """A kept asset must match its report entry (and, unless verifying only, its source and config)."""
    if (not entry or entry.get("output_sha256") != file_sha256(output) or
            entry.get("normalizer_version") != NORMALIZER_VERSION):
        return False
    return verify_only or (entry.get("source_sha256") == file_sha256(source) and
                           applied_config_matches(entry, config, source.stem))


def verify_existing(source, output, entry, config, source_dir, output_dir, verify_only):
    """Re-import an already normalized asset and refresh its checks in its report entry."""
    model_fingerprint(output)
    if not _is_current(entry, output, source, config, verify_only):
        raise ValueError(f"Stale/unverified normalized asset {output}; use --overwrite")
    report_wheel_contacts(entry, source_dir)
    entry["reimport_check"] = verify_export(output, output_dir / "_checks")
    print(f"[Verified] {source.stem}: {entry['reimport_check']}", flush=True)


def export_verified_glb(output, output_dir):
    """Export the baked vehicle to a private temporary GLB, verify it, then publish it atomically."""
    temporary = output_dir / "_tmp" / f"{output.stem}.{uuid.uuid4().hex}.glb"
    check_output_path(temporary, output_dir)
    temporary.parent.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        with temporary.open("xb"):
            created = True
        bpy.ops.export_scene.gltf(filepath=str(temporary), export_format="GLB",
                                  use_selection=True, export_animations=False,
                                  export_cameras=False, export_lights=False)
        # Validate before publishing the new output or updating its report.
        metrics = verify_export(temporary)
        check_output_path(output, output_dir)
        os.replace(temporary, output)
    finally:
        if created:
            check_output_path(temporary, output_dir)
            temporary.unlink(missing_ok=True)
    return metrics


def normalize_source(source, output, config, source_dir, output_dir):
    """Normalize, bake, export and check one source vehicle; return its new report entry."""
    clear_scene()
    imported = import_model(source)
    entry = {"source_file": source.name, "source_sha256": file_sha256(source),
             "output_file": output.name, "normalizer_version": NORMALIZER_VERSION,
             "normalization_config": copy.deepcopy(config),
             "overrides_used": _overrides_for(config, source.stem)}
    normalize_model(imported, config["car_length_m"],
                    entry["overrides_used"]["yaw_deg"],
                    entry["overrides_used"]["z_offset_m"], entry, config["cleanup"])
    bake_vehicle(imported, source.stem, config["car_length_m"], entry)
    metrics = export_verified_glb(output, output_dir)
    entry.update(metrics)
    entry["output_sha256"] = file_sha256(output)
    entry["reimport_check"] = metrics
    report_wheel_contacts(entry, source_dir)
    render_checks(source.stem, output_dir / "_checks")
    print(f"[Normalized] {source.stem}: {entry['dimensions_m']}", flush=True)
    return entry


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("assets/models"))
    parser.add_argument("--output-dir", type=Path, default=Path("assets/models_normalized"))
    parser.add_argument("--config", type=Path, default=Path("configs/normalization_config.json"))
    parser.add_argument("--models", help="Comma-separated model stems")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--verify-only", action="store_true",
                        help="Re-import existing outputs and refresh checks without normalizing")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return parser.parse_args(argv)


def main():
    args = parse_args()
    config = load_config(args.config)
    source_dir, output_dir = project_path(args.input_dir), project_path(args.output_dir)
    if source_dir == output_dir:
        raise ValueError("Input and output directories must differ; preserve source models")
    models = find_models(output_dir if args.verify_only else source_dir, args.models,
                         canonical=args.verify_only)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "normalization_report.json"
    report = (read_json(report_path) if report_path.exists()
              else {"normalizer_version": NORMALIZER_VERSION, "models": {}})
    canonical_checks = {}
    for source in models:
        output = output_dir / (source.stem + ".glb")
        if output.resolve() == source.resolve() and not args.verify_only:
            raise ValueError(f"Refusing to overwrite source model {source}")
        entry = report["models"].get(source.stem)
        if args.verify_only or (output.exists() and not args.overwrite):
            verify_existing(source, output, entry, config, source_dir, output_dir, args.verify_only)
        else:
            entry = normalize_source(source, output, config, source_dir, output_dir)
            report["models"][source.stem] = entry
        report["normalizer_version"] = NORMALIZER_VERSION
        write_report(report_path, report)
        canonical_checks[source.stem] = {**entry["reimport_check"],
                                         "sha256": entry["output_sha256"],
                                         "wheel_meshes": entry["wheel_meshes"],
                                         **entry["visual_inspection"]}
    write_report(output_dir / "_checks" / "canonical_checks.json", canonical_checks)
    clear_scene()
    print(f"[Done] {len(models)} normalized assets verified; report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
