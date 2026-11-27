"""Pass geometry and scene logic: camera aim, motion, seeded phase, render settings, lens fit."""
import hashlib
import json
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import args

pytestmark = pytest.mark.usefixtures("stub_import")


@pytest.fixture
def pass_sampling(gen):
    return sys.modules["pass_sampling"]


# ---------- geometry / motion ----------
@pytest.mark.parametrize("angle", [30, 45, 60, 90])
def test_y_aim_formula(blender_scene, angle):
    camera = SimpleNamespace(rotation_euler=None)
    y_aim = blender_scene.set_camera_angle(camera, angle, 5.0)
    expected = 0.0 if angle == 90 else -5.0 / math.tan(math.radians(angle))
    assert y_aim == pytest.approx(expected)
    assert y_aim <= 0
    assert camera.rotation_euler[0] == pytest.approx(math.radians(90 - angle))
    assert camera.rotation_euler[2] == pytest.approx(math.pi)

class FakeRoot:
    def __init__(self):
        self.location = None
        self.keys = []
        self.animation_data = SimpleNamespace(action=SimpleNamespace(layers=[]))

    def animation_data_clear(self):
        pass

    def keyframe_insert(self, data_path, frame):
        assert data_path == "location"
        self.keys.append((frame, tuple(self.location)))

@pytest.mark.parametrize("speed,fps,count,first_y", [(130, 30, 5, -8.66), (30, 30, 5, -5.0),
                                                     (90, 25, 4, 0.0), (50, 30, 1, -3.0)])
def test_animate_pass_motion_is_first_y_plus_i_step(gen, speed, fps, count, first_y):
    gen.fake_bpy.data.actions = []
    root = FakeRoot()
    config = {"frames_per_pass": count, "fps": fps, "lane_offset_m": 1.75}
    gen.animate_pass(root, config, speed, first_y)
    assert [f for f, _ in root.keys] == list(range(1, count + 1))
    step = speed / 3.6 / fps
    for i, (_, loc) in enumerate(root.keys):
        assert loc[0] == 1.75 and loc[2] == 0
        assert loc[1] == pytest.approx(first_y + i * step)
    assert root.keys[0][1][1] == pytest.approx(first_y)  # not centered on the aim point
    ys = [loc[1] for _, loc in root.keys]
    for a, b in zip(ys, ys[1:]):
        assert b - a == pytest.approx(step) and b > a  # +Y travel

# ---------- passage phase ----------
def phase_for(pass_sampling, config, model, speed, angle):
    y_aim = 0.0 if angle == 90 else -config["camera_height_m"] / math.tan(math.radians(angle))
    return pass_sampling.sample_passage_phase(config, model, speed, angle, y_aim), y_aim

def test_phase_matches_sha256_seeding_recipe(pass_sampling, base_config):
    import random
    phase, _ = phase_for(pass_sampling, base_config, "audi_a7", 80, 60)
    identity = json.dumps([42, "audi_a7", 80, 60], ensure_ascii=False, separators=(",", ":"))
    seed = int.from_bytes(hashlib.sha256(identity.encode("utf-8")).digest(), "big")
    assert phase["fraction"] == random.Random(seed).random()

def test_phase_depends_on_seed_model_speed_and_angle(pass_sampling, base_config):
    ref = phase_for(pass_sampling, base_config, "audi_a7", 80, 60)[0]["fraction"]
    other_seed = dict(base_config, seed=43)
    assert phase_for(pass_sampling, other_seed, "audi_a7", 80, 60)[0]["fraction"] != ref
    assert phase_for(pass_sampling, base_config, "bmw_e30", 80, 60)[0]["fraction"] != ref
    assert phase_for(pass_sampling, base_config, "audi_a7", 90, 60)[0]["fraction"] != ref
    assert phase_for(pass_sampling, base_config, "audi_a7", 80, 50)[0]["fraction"] != ref

def test_phase_is_independent_of_grid_selection(gen, pass_sampling, base_config):
    narrow = gen.load_config(args(speeds="80", angles="60"))
    assert (phase_for(pass_sampling, narrow, "audi_a7", 80, 60)[0] ==
            phase_for(pass_sampling, base_config, "audi_a7", 80, 60)[0])

def fit_travel(config):
    return (config["frames_per_pass"] - 1) * config["lens_fit_speed_kmh"] / 3.6 / config["fps"]

@pytest.mark.parametrize("angle", [30, 60, 90])
def test_phase_motion_and_speed_independent_support(pass_sampling, base_config, angle):
    supports, envelopes = set(), set()
    for model in ("audi_a7", "bmw_e30"):
        for speed in (30, 80, 130):
            phase, aim = phase_for(pass_sampling, base_config, model, speed, angle)
            assert phase == phase_for(pass_sampling, base_config, model, speed, angle)[0]
            lo, hi = phase["envelope_y_m"]
            m_lo, m_hi = phase["middle_frame_support_y_m"]
            travel = 4 * speed / 3.6 / base_config["fps"]
            assert 0 <= phase["fraction"] < 1
            assert hi - lo == pytest.approx(base_config["phase_envelope_m"] + fit_travel(base_config))
            assert phase["travel_m"] == pytest.approx(travel)
            assert phase["first_y_m"] >= lo - 1e-9
            assert phase["first_y_m"] + travel <= hi + 1e-9
            assert m_hi - m_lo == pytest.approx(base_config["phase_envelope_m"])
            assert lo + fit_travel(base_config) / 2 == pytest.approx(m_lo)
            assert phase["first_frame_support_y_m"] == pytest.approx([m_lo - travel / 2, m_hi - travel / 2])
            assert phase["middle_y_m"] == pytest.approx(m_lo + phase["fraction"] * (m_hi - m_lo))
            assert phase["first_y_m"] == pytest.approx(phase["middle_y_m"] - travel / 2)
            assert phase["offset_m"] == pytest.approx(phase["middle_y_m"] - aim)
            assert phase["middle_frame_index"] == (base_config["frames_per_pass"] - 1) / 2
            assert phase["middle_frame_position_speed_independent"] is True
            assert phase["middle_frame_distribution"] == "uniform"
            supports.add((m_lo, m_hi))
            envelopes.add((lo, hi))
    assert len(supports) == len(envelopes) == 1

def test_middle_position_distribution_is_the_same_for_slow_and_fast_passes(pass_sampling, base_config):
    def middles(speed):
        return [phase_for(pass_sampling, base_config, f"m{i}", speed, 60)[0]["middle_y_m"] for i in range(60)]
    lo, hi = phase_for(pass_sampling, base_config, "m", 30, 60)[0]["middle_frame_support_y_m"]
    for speed in (30, 130):
        values = middles(speed)
        assert all(lo <= v <= hi for v in values)
        assert min(values) < lo + 0.25 * (hi - lo) and max(values) > lo + 0.75 * (hi - lo)

# ---------- render settings ----------
@pytest.mark.parametrize("camera_present", [False, True])
def test_render_settings_disable_motion_blur_and_dof(gen, blender_scene, monkeypatch, base_config, camera_present):
    bpy = gen.fake_bpy
    bpy.app.version = (5, 0, 0)
    scene = bpy.context.scene
    if not camera_present:
        monkeypatch.setattr(scene, "camera", None)
    blender_scene.setup_render_settings(base_config)
    assert scene.render.use_motion_blur is False and scene.render.motion_blur_shutter == 0
    assert scene.eevee.motion_blur_max == 0 and scene.eevee.motion_blur_steps == 1
    if camera_present:
        assert scene.camera.data.dof.use_dof is False
    assert scene.render.resolution_x == base_config["image_size"] == scene.render.resolution_y
    assert scene.render.image_settings.file_format == "PNG" and scene.render.fps_base == 1
    view = scene.view_settings
    assert view.view_transform == "Standard" and view.look == "None"
    assert view.exposure == 0 and view.gamma == 1
    assert view.use_curve_mapping is False and view.use_white_balance is False
    assert scene.display_settings.display_device == "sRGB" and scene.eevee.shadow_resolution_scale == 0.5
    blender_scene.setup_camera(base_config)
    assert bpy.data.cameras.new.return_value.dof.use_dof is False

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

# ---------- camera lens calibration ----------
class FakeMatrix:
    def __init__(self, matrix):
        self.matrix = matrix

    def inverted(self):
        return FakeMatrix(np.linalg.inv(self.matrix))

    def __matmul__(self, vector):
        point = self.matrix @ np.array([*vector, 1.0])
        return SimpleNamespace(x=point[0], y=point[1], z=point[2])

class LensCamera:
    """Camera whose world matrix follows rotation_euler like Blender's XYZ Euler order."""

    def __init__(self, height):
        self.location = (0.0, 0.0, height)
        self.rotation_euler = (0.0, 0.0, 0.0)
        self.data = SimpleNamespace(lens=35.0, sensor_width=36.0)

    @property
    def matrix_world(self):
        rx, ry, rz = self.rotation_euler
        cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
        rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
        rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
        matrix = np.eye(4)
        matrix[:3, :3] = rot_z @ rot_y @ rot_x
        matrix[:3, 3] = self.location
        return FakeMatrix(matrix)

def lens_for(blender_scene, config, angle):
    camera = LensCamera(config["camera_height_m"])
    y_aim = blender_scene.set_camera_angle(camera, angle, config["camera_height_m"])
    return blender_scene.fit_camera_lens(camera, config, y_aim), camera, y_aim

def test_lens_is_identical_across_speeds_and_grid_subsets_at_the_same_angle(gen, blender_scene, base_config):
    for angle in base_config["angles_deg"]:
        reference, _, _ = lens_for(blender_scene, base_config, angle)
        assert reference > 0
        variants = [
            gen.load_config(args(speeds="30", angles=str(angle))),
            gen.load_config(args(speeds="130", angles=str(angle))),
            gen.load_config(args(speeds="70,30,130", angles=",".join(map(str, sorted({angle, 90}))))),
            gen.load_config(args(speeds="50,60", angles="90,30,60")),
        ]
        for config in variants:
            if angle in config["angles_deg"]:
                assert lens_for(blender_scene, config, angle)[0] == reference  # exactly equal, not approx
        # repeated calls (a different call order) cannot change it either
        assert lens_for(blender_scene, base_config, angle)[0] == reference

def test_lens_differs_between_angles_but_follows_only_the_fit_speed(blender_scene, base_config):
    lenses = {angle: lens_for(blender_scene, base_config, angle)[0] for angle in base_config["angles_deg"]}
    assert len(set(lenses.values())) > 1
    faster = dict(base_config, lens_fit_speed_kmh=100.0)
    assert lens_for(blender_scene, faster, 30)[0] != lenses[30]  # the reference speed defines the lens

def test_fixed_lens_override_is_used_for_every_angle(blender_scene, base_config):
    config = dict(base_config, camera_lens_mm=50.0)
    assert {lens_for(blender_scene, config, a)[0] for a in (30, 60, 90)} == {50.0}

@pytest.mark.parametrize("angle", [30, 60, 90])
@pytest.mark.parametrize("fraction", [0.0, 1.0])
def test_fitted_lens_keeps_the_car_in_view_at_both_envelope_endpoints(pass_sampling, blender_scene, base_config,
                                                                      angle, fraction):
    lens, camera, y_aim = lens_for(blender_scene, base_config, angle)
    inverse = camera.matrix_world.inverted()
    tan_half = camera.data.sensor_width / (2 * lens)
    box = base_config["fit_box_m"]
    support = pass_sampling.passage_phase_support
    for speed in base_config["speeds_kmh"]:
        sup = support(base_config, speed, y_aim)
        lo, hi = sup["middle_frame_support_y_m"]
        middle = lo + fraction * (hi - lo)  # an extreme phase: the middle frame at either interval end
        first = middle - sup["travel_m"] / 2
        step = speed / 3.6 / base_config["fps"]
        for index in range(base_config["frames_per_pass"]):
            center = first + index * step
            for x in (-box["width"] / 2, box["width"] / 2):
                for y in (-box["length"] / 2, box["length"] / 2):
                    for z in (0, box["height"]):
                        point = inverse @ (base_config["lane_offset_m"] + x, center + y, z)
                        assert point.z < 0
                        assert abs(point.x / point.z) <= tan_half + 1e-9
                        assert abs(point.y / point.z) <= tan_half + 1e-9
