"""Vehicle asset files: discovery, safe stems, import, canonical validation, and release."""

import re
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector


SUPPORTED_EXTENSIONS = {".glb", ".gltf", ".fbx", ".obj"}
CANONICAL_LENGTH_M = 4.5
MODEL_STEM_PATTERN = r"[A-Za-z0-9][A-Za-z0-9_\-]*"
NORMALIZE_INSTRUCTION = (
    "Run normalize_models.py with Blender: E:\\Blender\\blender.exe --background "
    "--python src/generation/normalize_models.py -- --input-dir assets/models "
    "--output-dir assets/models_normalized --overwrite"
)


def validate_model_stem(name):
    """Model stems become directory names, so allow only a conservative character set."""
    if not re.fullmatch(MODEL_STEM_PATTERN, name):
        raise ValueError(f"Unsafe model stem {name!r}: expected ^{MODEL_STEM_PATTERN}$")


def _is_model_file(path, canonical):
    if not path.is_file():
        return False
    if canonical:
        return re.fullmatch(MODEL_STEM_PATTERN + r"\.glb", path.name) is not None
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def find_models(models_dir, names, canonical=True):
    """Discover canonical GLBs, or supported source formats for normalization."""
    if not models_dir.is_dir():
        raise FileNotFoundError(f"Models directory does not exist: {models_dir}")
    models = sorted((path for path in models_dir.iterdir() if _is_model_file(path, canonical)),
                    key=lambda path: path.name.lower())
    if names:
        requested = {name.strip() for name in names.split(",") if name.strip()}
        missing = requested - {path.stem for path in models}
        if missing:
            raise ValueError(f"Unknown model(s): {', '.join(sorted(missing))}")
        models = [path for path in models if path.stem in requested]
    if not models:
        raise ValueError(f"No supported models in {models_dir}")
    for path in models:
        validate_model_stem(path.stem)
    if len({path.stem for path in models}) != len(models):
        raise ValueError("Model stems must be unique across supported formats")
    return models


def import_model(filepath):
    """Import a supported file verbatim, without cleanup or geometry transforms."""
    filepath = Path(filepath)
    extension = filepath.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported model format: {extension}")
    before = set(bpy.context.scene.objects)
    if extension in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(filepath=str(filepath))
    elif extension == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(filepath))
    else:
        bpy.ops.wm.obj_import(filepath=str(filepath))
    imported = [obj for obj in bpy.context.scene.objects if obj not in before]
    if not imported:
        raise ValueError(f"No objects imported from {filepath}. {NORMALIZE_INSTRUCTION}")
    return imported


def world_vertices(obj, depsgraph=None):
    """Return actual evaluated mesh vertices in world coordinates."""
    depsgraph = depsgraph or bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    coordinates = np.empty(len(evaluated.data.vertices) * 3, dtype=np.float64)
    evaluated.data.vertices.foreach_get("co", coordinates)
    matrix = np.asarray(evaluated.matrix_world, dtype=np.float64)
    return coordinates.reshape(-1, 3) @ matrix[:3, :3].T + matrix[:3, 3]


def model_bounds(objects):
    """Measure mesh vertices rather than potentially loose object bounding boxes."""
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    bounds = []
    for obj in objects:
        if obj.type == "MESH":
            points = world_vertices(obj, depsgraph)
            if len(points):
                bounds.append((points.min(axis=0), points.max(axis=0)))
    if not bounds:
        raise ValueError(f"Model contains no mesh vertices. {NORMALIZE_INSTRUCTION}")
    lower = np.min([item[0] for item in bounds], axis=0)
    upper = np.max([item[1] for item in bounds], axis=0)
    return lower, upper


def validate_normalized_model(objects, model_name="model"):
    """Enforce the canonical asset contract before any lane translation."""
    lower, upper = model_bounds(objects)
    dimensions = upper - lower
    center = (lower + upper) / 2
    problems = []
    if not np.isfinite([lower, upper]).all():
        problems.append("non-finite vertices")
    if abs(dimensions[1] - CANONICAL_LENGTH_M) > CANONICAL_LENGTH_M * 0.01:
        problems.append(f"Y length {dimensions[1]:.6f} m (expected 4.5 m within 1%)")
    if abs(lower[2]) > 0.002:
        problems.append(f"minimum Z {lower[2]:.6f} m (expected 0 within 2 mm)")
    if abs(center[0]) > 0.01 or abs(center[1]) > 0.01:
        problems.append(f"XY bbox center {tuple(center[:2])} m (expected 0 within 1 cm)")
    if any(obj.type not in {"MESH", "EMPTY"} for obj in objects):
        problems.append("contains non-vehicle objects")
    roots = [obj for obj in objects if obj.parent not in objects]
    if len(roots) != 1:
        problems.append(f"expected one model root, found {len(roots)}")
    elif any(abs(value) > 0.00001 for value in roots[0].location):
        problems.append("root origin is not at (0, 0, 0)")
    elif not np.allclose(np.asarray(roots[0].matrix_world), np.eye(4), atol=0.00001, rtol=0):
        problems.append("root rotation/scale have not been applied")
    if problems:
        raise ValueError(f"Non-canonical model {model_name}: {'; '.join(problems)}. "
                         f"{NORMALIZE_INSTRUCTION}")
    return {"dimensions_m": dict(zip(("x", "y", "z"), map(float, dimensions))),
            "min_z_m": float(lower[2]), "center_xy_m": list(map(float, center[:2]))}


def load_normalized_model(filepath, position=(0, 0, 0)):
    """Validate an asset as saved and only translate its root to the lane."""
    objects = import_model(filepath)
    validate_normalized_model(objects, Path(filepath).name)
    root = next(obj for obj in objects if obj.parent not in objects)
    root.location = position
    bpy.context.view_layer.update()
    return root, objects


def bounding_box_corners(objects):
    """Return world-space corners of every mesh part for camera visibility."""
    corners = [obj.matrix_world @ Vector(corner)
               for obj in objects if obj.type == "MESH" for corner in obj.bound_box]
    if not corners:
        raise ValueError("Imported model contains no mesh objects")
    return corners


def remove_model(root, imported_objects):
    """Remove a car and unused imported data before loading the next one."""
    objects = set(imported_objects)
    if root is not None:
        objects.update(root.children_recursive)
        objects.add(root)
    for obj in objects:
        bpy.data.objects.remove(obj, do_unlink=True)
    for collection_name in ("meshes", "armatures", "cameras", "lights", "actions",
                            "materials", "node_groups", "images"):
        collection = getattr(bpy.data, collection_name)
        while unused := [block for block in collection if block.users == 0]:
            for block in unused:
                collection.remove(block)
