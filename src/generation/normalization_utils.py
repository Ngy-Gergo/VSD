"""Offline vehicle cleanup and wheel grounding; never imported by the generator."""

import math
import re

import bpy
import numpy as np
from mathutils import Matrix, Vector

from model_utils import world_vertices


WHEEL_WORDS = {"wheel", "wheels", "wheelhub", "tire", "tires", "tyre", "tyres",
               "rim", "rims", "rad", "rader", "raeder", "reifen"}
NOT_WHEEL_WORDS = {"steering", "steeringwheel", "arch", "arches", "arc", "body"}
ENVIRONMENT_WORDS = {"ground", "shadow", "floor", "terrain", "backdrop"}
CLEANUP_DEFAULTS = {"planar_height_m": 0.02, "planar_area_m2": 0.5, "tiny_extent_m": 0.05,
                    "ground_margin_m": 0.05, "detached_margin_m": 0.05}


def _name_words(name):
    # Split CamelCase as well as exporter separators; "trim" and "radiator"
    # must not match "rim" and "rad". Steering wheels/arches are not tires.
    name = name.replace("ä", "ae").replace("Ä", "Ae")
    words = set(re.findall(r"[a-z]+", name.lower()))
    split = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)
    return words | set(re.findall(r"[a-z]+", split.lower()))


def _wheel_words(words):
    return bool(words & WHEEL_WORDS or
                any("wheel" in word or word.startswith(("tire", "tyre")) or
                    word.endswith(("reifen", "rad")) for word in words))


def _has_tire_material(obj):
    return any(word.startswith(("tire", "tyre")) or word == "reifen"
               for material in obj.data.materials if material
               for word in _name_words(material.name))


def wheel_meshes(objects):
    """Find road wheels by object/mesh names, then by material labels.

    Exporters sometimes call tires Plane.001 or Circle.000 while retaining
    useful material names. Include these even when named rims already exist.
    Rubber/"wheel" materials can also be shared with the steering wheel or
    body, so only explicit tire labels are reliable secondary evidence.
    """
    wheels = []
    for obj in objects:
        if obj.type != "MESH":
            continue
        words = _name_words(obj.name) | _name_words(obj.data.name)
        if words & NOT_WHEEL_WORDS:
            continue
        if _wheel_words(words) or _has_tire_material(obj):
            wheels.append(obj)
    return wheels


def _remove_imported_mesh(obj, imported_objects):
    """Delete junk without deleting or moving any legitimate child parts."""
    for child in list(obj.children):
        matrix = child.matrix_world.copy()
        child.parent = obj.parent
        child.matrix_world = matrix
    imported_objects.remove(obj)
    bpy.data.objects.remove(obj, do_unlink=True)


def _remove_non_vehicle_objects(imported_objects, removed):
    for obj in list(imported_objects):
        if obj.type not in {"MESH", "EMPTY", "ARMATURE"}:
            removed.append({"name": obj.name, "reason": obj.type.lower()})
            _remove_imported_mesh(obj, imported_objects)


def _mesh_records(imported_objects, removed):
    """World-space vertex bounds of every surface mesh; empty or faceless meshes are marked as junk."""
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    records = []
    for obj in list(imported_objects):
        if obj.type != "MESH":
            continue
        points = world_vertices(obj, depsgraph)
        if not len(points) or not len(obj.evaluated_get(depsgraph).data.polygons):
            removed.append({"name": obj.name, "reason": "empty or faceless mesh"})
            continue
        records.append({"object": obj, "name": obj.name,
                        "min": points.min(axis=0), "max": points.max(axis=0)})
    if not records:
        raise ValueError("Imported model contains no surface mesh vertices")
    return records


def _flag_planar_and_tiny(records, car_length_m, cleanup):
    """Flag flat planes and tiny parts in approximate final metres; return that unit estimate.

    Units are estimated from substantial 3D parts, never from a distant point or a
    potentially enormous baked ground plane. The final scale is recomputed later
    from all retained, non-ignored vertex bounds.
    """
    substantial = [r for r in records if (r["max"][2] - r["min"][2]) >
                   cleanup["planar_height_m"] / car_length_m * max(r["max"][:2] - r["min"][:2])]
    reference_length = max(max(r["max"][:2] - r["min"][:2])
                           for r in substantial or records)
    if reference_length <= 0:
        raise ValueError("Model has a zero-size horizontal vertex extent")
    scale_hint = car_length_m / reference_length
    for record in records:
        extent = (record["max"] - record["min"]) * scale_hint
        record["planar"] = (extent[2] < cleanup["planar_height_m"] and
                            extent[0] * extent[1] > cleanup["planar_area_m2"])
        record["tiny"] = max(extent) < cleanup["tiny_extent_m"]
    return scale_hint


def _object_and_material_words(obj):
    words = _name_words(obj.name)
    for material in obj.data.materials:
        if material:
            words.update(_name_words(material.name))
    return words


def _junk_meshes(records, retained, min_z, scale_hint, cleanup):
    """Low/environment planes and detached tiny outliers; other ignored parts stay renderable."""
    lower = np.min([r["min"] for r in retained], axis=0)
    upper = np.max([r["max"] for r in retained], axis=0)
    junk = []
    for record in records:
        obj = record["object"]
        environment = bool(_object_and_material_words(obj) & ENVIRONMENT_WORDS)
        low_plane = record["max"][2] <= min_z + cleanup["ground_margin_m"] / scale_hint
        margin = cleanup["detached_margin_m"] / scale_hint
        detached = np.any(record["max"] < lower - margin) or np.any(record["min"] > upper + margin)
        if record["planar"] and (low_plane or environment):
            junk.append({"name": obj.name, "reason": "ground/shadow plane"})
        elif record["tiny"] and detached:
            junk.append({"name": obj.name, "reason": "detached tiny outlier"})
    return junk


def _remove_childless_empties(imported_objects, removed):
    changed = True
    while changed:
        changed = False
        for obj in list(imported_objects):
            if obj.type == "EMPTY" and not obj.children:
                removed.append({"name": obj.name, "reason": "empty without children"})
                _remove_imported_mesh(obj, imported_objects)
                changed = True


def _yawed_bounds(imported_objects, yaw_deg):
    """Bounds of the kept vertices after the explicit yaw, plus the automatic 90-degree turn to +Y length."""
    rotation = Matrix.Rotation(math.radians(yaw_deg), 3, "Z")
    rotated_bounds = []
    for obj in imported_objects:
        if obj.type == "MESH":
            points = world_vertices(obj) @ np.asarray(rotation).T
            rotated_bounds.append((points.min(axis=0), points.max(axis=0)))
    lower = np.min([item[0] for item in rotated_bounds], axis=0)
    upper = np.max([item[1] for item in rotated_bounds], axis=0)
    auto_yaw = 90 if upper[0] - lower[0] > upper[1] - lower[1] else 0
    if auto_yaw:
        lower, upper = (np.array((-upper[1], lower[0], lower[2])),
                        np.array((-lower[1], upper[0], upper[2])))
    if upper[1] - lower[1] <= 0:
        raise ValueError("Model has a zero-size horizontal vertex extent")
    return lower, upper, auto_yaw


def normalize_model(imported_objects, car_length_m, yaw_deg=0, z_offset_m=0, report=None,
                    cleanup=None):
    """Scale real vehicle vertices to length, then place road-wheel vertices at z=0.

    Flat horizontal planes and parts smaller than 5 cm do not define vehicle
    bounds or fallback grounding. Only low/environment planes and detached tiny
    outliers are deleted; small badges and flat body panels remain renderable.
    z_offset_m is an additional correction in final world metres, after scaling.
    """
    cleanup = {key: (cleanup or {}).get(key, default) for key, default in CLEANUP_DEFAULTS.items()}
    removed = []
    _remove_non_vehicle_objects(imported_objects, removed)
    records = _mesh_records(imported_objects, removed)
    scale_hint = _flag_planar_and_tiny(records, car_length_m, cleanup)
    retained = [r for r in records if not r["planar"] and not r["tiny"]]
    if not retained:
        raise ValueError("Imported model has no substantial non-planar vehicle meshes")
    wheels = set(wheel_meshes([r["object"] for r in retained]))
    ground_records = [r for r in retained if r["object"] in wheels] or retained
    min_z = min(r["min"][2] for r in ground_records)
    removed.extend(_junk_meshes(records, retained, min_z, scale_hint, cleanup))
    removed_names = {item["name"] for item in removed}
    for obj in list(imported_objects):
        if obj.name in removed_names:
            _remove_imported_mesh(obj, imported_objects)
    _remove_childless_empties(imported_objects, removed)
    for item in removed:
        print(f"[Cleanup] Removed {item['name']!r}: {item['reason']}", flush=True)

    # Apply the explicit source yaw before deciding which horizontal axis is
    # the length. Measure actual rotated vertices, including all kept details.
    lower, upper, auto_yaw = _yawed_bounds(imported_objects, yaw_deg)
    scale = car_length_m / (upper[1] - lower[1])
    root = bpy.data.objects.new("VehicleRoot", None)
    geometry = bpy.data.objects.new("VehicleGeometry", None)
    bpy.context.collection.objects.link(root)
    bpy.context.collection.objects.link(geometry)
    geometry.parent = root
    # Preserve imported object transforms and hierarchy before moving the geometry.
    for obj in imported_objects:
        if obj.parent not in imported_objects:
            matrix = obj.matrix_world.copy()
            obj.parent = geometry
            obj.matrix_world = matrix
    geometry.scale = (scale,) * 3
    geometry.rotation_euler.z = math.radians(yaw_deg + auto_yaw)
    geometry.location = Vector((-0.5 * (lower[0] + upper[0]) * scale,
                                -0.5 * (lower[1] + upper[1]) * scale,
                                -min_z * scale + z_offset_m))
    bpy.context.view_layer.update()
    if report is not None:
        report.update({"method": "wheels" if wheels else "non-ignored vertices",
                       "wheel_meshes": sorted(obj.name for obj in wheels),
                       "removed_objects": removed,
                       "auto_yaw_deg": auto_yaw,
                       "yaw_override_deg": yaw_deg,
                       "ignored_meshes": sorted(r["name"] for r in records
                                                if (r["planar"] or r["tiny"]) and
                                                r["name"] not in removed_names),
                       "scale": scale, "source_ground_z": float(min_z),
                       "z_offset_m": z_offset_m})
    return root
