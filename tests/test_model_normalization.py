"""Canonical asset contract (model_utils), normalization math and normalizer helpers."""
import hashlib
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import CLEANUP, GAPS_OK, ROOT

pytestmark = pytest.mark.usefixtures("stub_import")

# ---------- canonical contract (model_utils) ----------
class FakeObj:
    def __init__(self, points=None, kind="MESH", parent=None, location=(0, 0, 0), name="obj"):
        self.type = kind
        self.name = name
        self.points = np.array(points if points is not None else [[0, 0, 0]], dtype=float)
        self.parent = parent
        self.location = location
        self.matrix_world = np.eye(4)

def box(lo, hi):
    return [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]

CANON = box((-1, -2.25, 0), (1, 2.25, 1.5))

@pytest.fixture
def canon(model_utils, monkeypatch):
    monkeypatch.setattr(model_utils, "world_vertices", lambda obj, depsgraph=None: obj.points)
    return model_utils

def test_canonical_model_passes_and_reports_metrics(canon):
    metrics = canon.validate_normalized_model([FakeObj(CANON)], "car.glb")
    assert metrics["dimensions_m"] == pytest.approx({"x": 2.0, "y": 4.5, "z": 1.5})
    assert metrics["min_z_m"] == 0 and metrics["center_xy_m"] == [0.0, 0.0]

@pytest.mark.parametrize("points,fragment", [
    (box((-1, -2, 0), (1, 2, 1.5)), "Y length"),          # 4.0 m long
    (box((-2.25, -1, 0), (2.25, 1, 1.5)), "Y length"),    # lying along X
    (box((-1, -2.25, 0.01), (1, 2.25, 1.5)), "minimum Z"),
    (box((-1, -2.25, -0.01), (1, 2.25, 1.5)), "minimum Z"),
    (box((-0.9, -2.25, 0), (1.2, 2.25, 1.5)), "XY bbox center"),
    (box((-1, -2.2, 0), (1, 2.3, 1.5)), "XY bbox center"),
    (box((-1, -2.5, 0), (1, 2.5, 1.5)), "Y length"),      # 5 m
])
def test_non_canonical_geometry_rejected_with_clear_message(canon, points, fragment):
    with pytest.raises(ValueError) as exc:
        canon.validate_normalized_model([FakeObj(points)], "raw.glb")
    text = str(exc.value)
    assert "Non-canonical model raw.glb" in text and fragment in text
    assert "normalize_models.py" in text  # actionable instruction

def test_canonical_tolerances_are_inclusive_of_the_documented_bounds(canon):
    ok = box((-1, -2.2699, 0.0019), (1, 2.2699, 1.5))  # 4.54 m, 1.9 mm above ground
    canon.validate_normalized_model([FakeObj(ok)], "x")
    with pytest.raises(ValueError):
        canon.validate_normalized_model([FakeObj(box((-1, -2.2801, 0), (1, 2.2801, 1.5)))], "x")  # 4.56 m

def test_root_and_object_type_rules(canon):
    root = FakeObj(CANON, name="root")
    child = FakeObj(CANON, parent=root, name="child")
    canon.validate_normalized_model([root, child], "ok")  # one root with a child
    with pytest.raises(ValueError, match="one model root"):
        canon.validate_normalized_model([FakeObj(CANON), FakeObj(CANON)], "two")
    moved = FakeObj(CANON, location=(0, 0.5, 0))
    with pytest.raises(ValueError, match="root origin"):
        canon.validate_normalized_model([moved], "moved")
    scaled = FakeObj(CANON)
    scaled.matrix_world = np.diag([2.0, 1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="rotation/scale"):
        canon.validate_normalized_model([scaled], "scaled")
    with pytest.raises(ValueError, match="non-vehicle"):
        canon.validate_normalized_model([FakeObj(CANON), FakeObj(kind="CAMERA", parent=None)], "cam")

def test_model_without_mesh_vertices_rejected(canon):
    with pytest.raises(ValueError, match="no mesh vertices"):
        canon.validate_normalized_model([FakeObj(kind="EMPTY")], "empty")

def test_load_normalized_model_validates_then_only_translates_root(canon, monkeypatch):
    root = FakeObj(CANON)
    monkeypatch.setattr(canon, "import_model", lambda path: [root])
    got_root, objects = canon.load_normalized_model("car.glb", (1.75, 0, 0))
    assert got_root is root and objects == [root] and root.location == (1.75, 0, 0)
    bad = FakeObj(box((-1, -3, 0), (1, 3, 1)))
    monkeypatch.setattr(canon, "import_model", lambda path: [bad])
    with pytest.raises(ValueError, match="Non-canonical model car.glb"):
        canon.load_normalized_model("car.glb")
    assert bad.location == (0, 0, 0)  # untouched when rejected

# ---------- normalization math (fake bpy) ----------
class FakeMesh(FakeObj):
    def __init__(self, name, lo, hi, materials=(), faces=True):
        super().__init__(box(lo, hi), name=name)
        self.data = SimpleNamespace(name=name + "_mesh", materials=[SimpleNamespace(name=m) for m in materials])
        self.children = []
        self.faces = faces

    def evaluated_get(self, depsgraph):
        return SimpleNamespace(data=SimpleNamespace(polygons=[1] if self.faces else []))

def other(kind, name, children=()):
    obj = FakeObj(kind=kind, name=name)
    obj.data = SimpleNamespace(name=name, materials=[])
    obj.children = list(children)
    for child in children:
        child.parent = obj
    return obj

@pytest.fixture
def norm(gen, normalization_utils, monkeypatch):
    created = []

    def new(name, data):
        obj = SimpleNamespace(name=name, type="EMPTY", parent=None, scale=None, location=None,
                              rotation_euler=SimpleNamespace(z=0.0), matrix_world=np.eye(4), children=[])
        created.append(obj)
        return obj

    monkeypatch.setattr(gen.fake_bpy.data.objects, "new", new)
    monkeypatch.setattr(normalization_utils, "world_vertices", lambda obj, depsgraph=None: obj.points)

    def run(objects, yaw=0, z_offset=0, cleanup=None):
        created.clear()
        imported = list(objects)
        report = {}
        root = normalization_utils.normalize_model(imported, 4.5, yaw, z_offset, report, cleanup)
        return SimpleNamespace(root=root, geometry=created[1], imported=imported, report=report)

    return run

def final_points(result, obj):
    geometry = result.geometry
    c, s = math.cos(geometry.rotation_euler.z), math.sin(geometry.rotation_euler.z)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return (obj.points * geometry.scale[0]) @ rotation.T + np.asarray(geometry.location)

def final_bounds(result, objects):
    pts = np.vstack([final_points(result, o) for o in objects])
    return pts.min(axis=0), pts.max(axis=0)

def sedan(shift=(0, 0, 0), along="y"):
    dx, dy, dz = shift
    long_half, wide_half = 5.0, 1.0
    half = (wide_half, long_half) if along == "y" else (long_half, wide_half)

    def at(lo, hi):
        return ((lo[0] + dx, lo[1] + dy, lo[2] + dz), (hi[0] + dx, hi[1] + dy, hi[2] + dz))
    body = FakeMesh("Body", *at((-half[0], -half[1], 0.3), (half[0], half[1], 2.0)))
    if along == "y":
        wheel = FakeMesh("Wheel_FL", *at((0.8, 2.0, 0.0), (1.0, 3.0, 0.6)))
    else:
        wheel = FakeMesh("Wheel_FL", *at((2.0, 0.8, 0.0), (3.0, 1.0, 0.6)))
    return body, wheel

def assert_canonical(result, objects, ground_part=None):
    lo, hi = final_bounds(result, objects)
    assert hi[1] - lo[1] == pytest.approx(4.5, abs=1e-9)
    assert (lo[0] + hi[0]) / 2 == pytest.approx(0, abs=1e-9)
    assert (lo[1] + hi[1]) / 2 == pytest.approx(0, abs=1e-9)
    if ground_part is not None:
        assert final_points(result, ground_part)[:, 2].min() == pytest.approx(0, abs=1e-9)

@pytest.mark.parametrize("along,shift,yaw,auto", [
    ("y", (0, 0, 0), 0, 0), ("x", (0, 0, 0), 0, 90),
    ("x", (30, -12, 7.5), 0, 90), ("y", (0, 0, 0), 90, 90), ("x", (0, 0, 0), 90, 0),
])
def test_normalization_alignment_scale_and_grounding(norm, along, shift, yaw, auto):
    body, wheel = sedan(shift=shift, along=along)
    result = norm([body, wheel], yaw=yaw)
    assert result.report["auto_yaw_deg"] == auto
    assert result.report["yaw_override_deg"] == yaw
    assert result.report["scale"] == pytest.approx(0.45)
    assert result.geometry.scale == pytest.approx((0.45,) * 3)
    assert result.geometry.rotation_euler.z == pytest.approx(math.radians(yaw + auto))
    assert result.report["source_ground_z"] == pytest.approx(shift[2])
    assert_canonical(result, [body, wheel], ground_part=wheel)

def test_grounding_uses_wheel_vertices_not_lowest_body_part(norm):
    body = FakeMesh("Body", (-1, -5, -0.4), (1, 5, 2.0))  # sills hang below the tires
    wheel = FakeMesh("Tire_RL", (0.8, 2.0, 0.0), (1.0, 3.0, 0.6))
    result = norm([body, wheel])
    assert result.report["method"] == "wheels" and result.report["wheel_meshes"] == ["Tire_RL"]
    assert final_points(result, wheel)[:, 2].min() == pytest.approx(0, abs=1e-9)
    assert final_points(result, body)[:, 2].min() == pytest.approx(-0.4 * 0.45)

def test_without_wheels_lowest_vertex_is_grounded(norm):
    body = FakeMesh("Body", (-1, -5, 0.8), (1, 5, 2.0))
    result = norm([body])
    assert result.report["method"] == "non-ignored vertices" and result.report["wheel_meshes"] == []
    assert final_points(result, body)[:, 2].min() == pytest.approx(0, abs=1e-9)

def test_z_offset_is_a_final_world_metre_correction(norm):
    body, wheel = sedan()
    result = norm([body, wheel], z_offset=0.01)
    assert final_points(result, wheel)[:, 2].min() == pytest.approx(0.01, abs=1e-9)  # not scaled
    assert result.report["z_offset_m"] == 0.01
    result = norm(list(sedan()), z_offset=-0.02)
    assert result.geometry.location[2] == pytest.approx(-0.02)

def test_ground_plane_and_environment_planes_removed(norm):
    body, wheel = sedan()
    ground = FakeMesh("Ground", (-50, -50, -0.001), (50, 50, 0.0))
    shadow = FakeMesh("Plane", (-3, -3, 0.6), (3, 3, 0.6001), materials=("Shadow_catcher",))
    result = norm([body, wheel, ground, shadow])
    removed = {item["name"]: item["reason"] for item in result.report["removed_objects"]}
    assert removed == {"Ground": "ground/shadow plane", "Plane": "ground/shadow plane"}
    assert ground not in result.imported and shadow not in result.imported
    assert result.report["scale"] == pytest.approx(0.45)  # the 100 m plane never defines the scale
    assert_canonical(result, [body, wheel], ground_part=wheel)

def test_flat_body_panel_is_kept_but_ignored_for_bounds(norm):
    body, wheel = sedan()
    panel = FakeMesh("RoofPanel", (-2, -4, 1.9), (2, 4, 1.9001))  # big, flat, high: not a ground plane
    result = norm([body, wheel, panel])
    assert panel in result.imported
    assert result.report["ignored_meshes"] == ["RoofPanel"]
    assert result.report["scale"] == pytest.approx(0.45)

def test_tiny_detached_outlier_removed_but_tiny_badge_kept(norm):
    body, wheel = sedan()
    stray = FakeMesh("Screw", (50, 50, 50), (50.01, 50.01, 50.01))
    badge = FakeMesh("Badge", (-0.05, 5.0, 1.0), (0.05, 5.02, 1.05))
    result = norm([body, wheel, stray, badge])
    removed = {item["name"]: item["reason"] for item in result.report["removed_objects"]}
    assert removed == {"Screw": "detached tiny outlier"}
    assert badge in result.imported and stray not in result.imported
    assert "Badge" in result.report["ignored_meshes"]

def test_non_mesh_empty_and_faceless_junk_removed(norm):
    body, wheel = sedan()
    camera = other("CAMERA", "Camera")
    lamp = other("LIGHT", "Sun")
    dangling = other("EMPTY", "Dangling")
    holder_child = FakeMesh("Trim", (-0.5, -0.5, 1.0), (0.5, 0.5, 1.5))
    holder = other("EMPTY", "Holder", children=[holder_child])
    nofaces = FakeMesh("Points", (0, 0, 0), (1, 1, 1), faces=False)
    result = norm([body, wheel, camera, lamp, dangling, holder, holder_child, nofaces])
    removed = {item["name"]: item["reason"] for item in result.report["removed_objects"]}
    assert removed["Camera"] == "camera" and removed["Sun"] == "light"
    assert removed["Dangling"] == "empty without children"
    assert removed["Points"] == "empty or faceless mesh"
    assert "Holder" not in removed and holder in result.imported and holder_child in result.imported

def test_removing_junk_keeps_its_children(norm):
    body, wheel = sedan()
    child = FakeMesh("Mirror", (0.9, 1.0, 1.0), (1.2, 1.4, 1.3))
    camera = other("CAMERA", "Camera", children=[child])
    result = norm([body, wheel, camera, child])
    assert camera not in result.imported and child in result.imported  # the child survives
    assert child.parent is result.geometry  # re-parented to the vehicle, not deleted

def test_model_with_only_planes_or_nothing_is_rejected(norm):
    with pytest.raises(ValueError, match="no substantial non-planar"):
        norm([FakeMesh("Ground", (-50, -50, 0), (50, 50, 0.001))])
    with pytest.raises(ValueError, match="no surface mesh vertices"):
        norm([other("EMPTY", "Only")])

def test_cleanup_thresholds_come_from_config(norm):
    body, wheel = sedan()
    def removed_names(cleanup):
        body, wheel = sedan()
        part = FakeMesh("Part", (50, 50, 50), (50.2, 50.2, 50.2))  # ~9 cm after scaling, far away
        result = norm([body, wheel, part], cleanup=cleanup)
        return {item["name"] for item in result.report["removed_objects"]}

    assert "Part" not in removed_names(None)  # above the default 5 cm tiny threshold
    assert "Part" in removed_names({"tiny_extent_m": 0.2})

@pytest.mark.parametrize("name,material,is_wheel", [
    ("Wheel_FL", None, True), ("tire.001", None, True), ("RimFront", None, True),
    ("WheelHub", None, True), ("Reifen_vorn", None, True), ("Plane.002", "Tire_rubber", True),
    ("Trim", None, False), ("Radiator", None, False), ("SteeringWheel", None, False),
    ("Body", "Rubber", False), ("WheelArch", None, False),
])
def test_wheel_detection_by_object_and_material_names(normalization_utils, name, material, is_wheel):
    obj = FakeMesh(name, (0, 0, 0), (1, 1, 1), materials=(material,) if material else ())
    assert (obj in normalization_utils.wheel_meshes([obj])) is is_wheel

# ---------- normalize_models (pure helpers) ----------
def test_normalizer_config_loading_and_validation(normalize_models, tmp_path):
    repo = normalize_models.load_config(ROOT / "configs" / "normalization_config.json")
    assert repo["car_length_m"] == 4.5 and set(repo["cleanup"]) == set(CLEANUP)

    def cfg(data):
        p = tmp_path / "n.json"
        p.write_text(json.dumps(data))
        return p

    merged = normalize_models.load_config(cfg({"cleanup": {"tiny_extent_m": 0.1},
                                               "yaw_overrides_deg": {"a": 90}, "z_offset_m": {"a": 0.01}}))
    assert merged["cleanup"]["tiny_extent_m"] == 0.1 and merged["cleanup"]["planar_height_m"] == 0.02
    assert merged["yaw_overrides_deg"] == {"a": 90.0} and merged["z_offset_m"] == {"a": 0.01}
    for bad in ({"car_length_m": 4.0}, {"cleanup": {"tiny_extent_m": 0}}, {"cleanup": {"tiny_extent_m": -1}},
                {"yaw_overrides_deg": [1]}, {"z_offset_m": {"a": float("nan")}}):
        with pytest.raises(ValueError):
            normalize_models.load_config(cfg(bad))


def _applied_entry():
    config = {"car_length_m": 4.5,
              "cleanup": {"planar_height_m": 0.02, "planar_area_m2": 0.5, "tiny_extent_m": 0.01,
                          "ground_margin_m": 0.05, "detached_margin_m": 0.1},
              "yaw_overrides_deg": {"car": 90}, "z_offset_m": {"car": 0.1}}
    entry = {"output_sha256": "a" * 64, "source_sha256": "b" * 64, "normalizer_version": 1,
             "normalization_config": config, "overrides_used": {"yaw_deg": 90, "z_offset_m": 0.1}}
    return entry, json.loads(json.dumps(config))


@pytest.mark.parametrize("edit,expected", [
    (lambda c: None, True),
    (lambda c: c["z_offset_m"].update(other=0.3), True),
    (lambda c: c["yaw_overrides_deg"].update(other=45), True),
    (lambda c: c["z_offset_m"].update(car=0.2), False),
    (lambda c: c["yaw_overrides_deg"].update(car=180), False),
    (lambda c: c["cleanup"].update(ground_margin_m=0.06), False),
    (lambda c: c.update(car_length_m=4.0), False),
])
def test_applied_config_matches_only_this_models_configuration(normalize_models, edit, expected):
    entry, config = _applied_entry()
    edit(config)
    assert normalize_models.applied_config_matches(entry, config, "car") is expected


@pytest.mark.parametrize("breakage", ["missing_cleanup", "non_dict", "missing_hash"])
def test_applied_config_matches_rejects_malformed_entries(normalize_models, breakage):
    entry, config = _applied_entry()
    if breakage == "missing_cleanup":
        del entry["normalization_config"]["cleanup"]
    elif breakage == "missing_hash":
        del entry["output_sha256"]
    else:
        entry = "not a dict"
    assert normalize_models.applied_config_matches(entry, config, "car") is False


def test_normalizer_hash_and_atomic_report(normalize_models, tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    assert normalize_models.file_sha256(f) == hashlib.sha256(b"abc").hexdigest()
    target = tmp_path / "normalization_report.json"
    normalize_models.write_report(target, {"models": {"é": 1}})
    assert json.loads(target.read_text(encoding="utf-8")) == {"models": {"é": 1}}
    assert not list(tmp_path.glob("*.tmp"))

@pytest.mark.parametrize("gaps,on_ground", [
    (GAPS_OK, True),                                                      # |gap| == 15 mm is still on the ground
    ({**GAPS_OK, "front_positive_x": 0.0151}, False),
    ({**GAPS_OK, "rear_negative_x": -0.0151}, False),
    ({k: v for k, v in GAPS_OK.items() if k != "rear_positive_x"}, False),  # a wheel quadrant was not measured
    ({}, False),
])
def test_per_wheel_contact_gaps_use_a_15_mm_tolerance(normalize_models, tmp_path, gaps, on_ground):
    entry = {"wheel_contact_gaps_m": dict(gaps), "visual_inspection": {"reviewed_by": "someone"}}
    normalize_models.report_wheel_contacts(entry, tmp_path)
    inspection = entry["visual_inspection"]
    assert inspection["wheels_on_ground"] is on_ground
    assert inspection["wheel_contact_tolerance_m"] == 0.015
    assert inspection["wheel_contact_gaps_m"] == gaps
    assert inspection["reviewed_by"] == "someone"                          # existing notes are preserved
    assert "15 mm" in inspection["wheels_on_ground_definition"]
    assert entry["wheel_contact_gaps_m"] == gaps                           # measurements themselves are not edited

def test_legacy_contact_measurement_refuses_a_changed_source(normalize_models, tmp_path):
    source = tmp_path / "car.fbx"
    source.write_bytes(b"edited after normalization")
    entry = {"source_file": "car.fbx", "source_sha256": "0" * 64}
    with pytest.raises(ValueError, match="changed source"):
        normalize_models.report_wheel_contacts(entry, tmp_path)
    assert "wheel_contact_gaps_m" not in entry
