"""Fixed road scene and camera for synthetic speed sequences."""

import math

import bpy
from mathutils import Euler, Vector


def clear_scene():
    """Start from an empty Blender file, including orphaned default assets."""
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.orphans_purge(do_recursive=True)


def _material(name, color):
    material = bpy.data.materials.new(name)
    material.diffuse_color = (*color, 1.0)
    material.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (*color, 1.0)
    return material


def _box(name, location, dimensions, material):
    bpy.ops.mesh.primitive_cube_add(size=1, location=location)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = dimensions
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    obj.data.materials.append(material)
    return obj


def setup_road(config, road_length_m):
    """Build a straight two-lane road with fixed markings and ground."""
    width = config["road_width_m"]
    asphalt = _material("Asphalt", (0.19, 0.20, 0.21))
    ground = _material("Ground", (0.27, 0.32, 0.27))
    paint = _material("WhitePaint", (0.86, 0.86, 0.81))
    ground_obj = _box("Ground", (0, 0, -0.075), (2000, 2000, 0.1), ground)
    road = _box("Road", (0, 0, -0.02), (width, road_length_m, 0.04), asphalt)
    ground_obj.visible_shadow = False
    road.visible_shadow = False

    markings = []
    for side in (-1, 1):
        markings.append(_box("EdgeLine", (side * (width / 2 - 0.15), 0, 0.003),
                             (0.12, road_length_m, 0.006), paint))

    dash_length = config["dash_length_m"]
    period = dash_length + config["dash_gap_m"]
    y = -road_length_m / 2
    while y < road_length_m / 2:
        length = min(dash_length, road_length_m / 2 - y)
        markings.append(_box("CenterDash", (0, y + length / 2, 0.003),
                             (0.12, length, 0.006), paint))
        y += period
    bpy.ops.object.select_all(action="DESELECT")
    for obj in markings:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = markings[0]
    bpy.ops.object.join()
    bpy.context.object.name = "LaneMarkings"
    bpy.context.object.visible_shadow = False


def setup_sun():
    """Create the one fixed light source."""
    data = bpy.data.lights.new("Sun", type="SUN")
    data.energy = 2.0
    data.shadow_maximum_resolution = 0.01
    sun = bpy.data.objects.new("Sun", data)
    bpy.context.collection.objects.link(sun)
    sun.rotation_euler = (math.radians(25), math.radians(-25), math.radians(-30))
    return sun


def setup_camera(config):
    """Place the camera at the road center; angle is set per pass."""
    data = bpy.data.cameras.new("FixedCamera")
    data.lens = config["camera_lens_mm"] or 35.0
    data.sensor_width = 36.0
    data.sensor_fit = "HORIZONTAL"
    data.clip_end = 3000.0
    data.dof.use_dof = False
    camera = bpy.data.objects.new("FixedCamera", data)
    bpy.context.collection.objects.link(camera)
    camera.location = (0, 0, config["camera_height_m"])
    bpy.context.scene.camera = camera
    return camera


def set_camera_angle(camera, angle_deg, height_m):
    """Aim toward -Y at the requested degrees below horizontal."""
    angle = math.radians(angle_deg)
    y_aim = 0.0 if angle_deg == 90 else -height_m / math.tan(angle)
    camera.rotation_euler = Euler((math.radians(90 - angle_deg), 0, math.pi))
    bpy.context.view_layer.update()
    return y_aim


def passage_envelope(config, y_aim):
    """Bound all frames for the common middle-position interval at reference speed."""
    box = config["fit_box_m"]
    travel = (config["frames_per_pass"] - 1) * config["lens_fit_speed_kmh"] / 3.6 / config["fps"]
    envelope = config["phase_envelope_m"] + travel
    half_span = (envelope + box["length"]) / 2
    distance = math.hypot(config["camera_height_m"], y_aim)
    sine, cosine = config["camera_height_m"] / distance, -y_aim / distance
    max_x = abs(config["lane_offset_m"]) + box["width"] / 2

    def ratio(center_y):
        maximum = 0.0
        for y in (center_y - half_span, center_y + half_span):
            for z in (0, box["height"]):
                height = config["camera_height_m"] - z
                depth = sine * height - cosine * y
                if depth <= 0:
                    return math.inf
                maximum = max(maximum, max_x / depth, abs(sine * y + cosine * height) / depth)
        return maximum

    # Each projected coordinate is monotone in road position. Their maximum
    # has a single minimum; search away from the near, foreshortened edge.
    low, high = y_aim - envelope, y_aim
    for _ in range(48):
        left, right = low + (high - low) / 3, high - (high - low) / 3
        if ratio(left) < ratio(right):
            high = right
        else:
            low = left
    center = min((y_aim, (low + high) / 2), key=ratio)
    half_envelope = envelope / 2
    return center - half_envelope, center + half_envelope


def fit_camera_lens(camera, config, y_aim):
    """Fit the reference box over the whole common passage-phase envelope."""
    if config["camera_lens_mm"] is not None:
        camera.data.lens = config["camera_lens_mm"]
        return camera.data.lens
    box = config["fit_box_m"]
    inverse = camera.matrix_world.inverted()
    max_ratio = 0.0
    # Perspective coordinate ratios are monotone along an edge in front of the
    # camera, so the two endpoint boxes also bound every interior position.
    for center_y in passage_envelope(config, y_aim):
        for x in (-box["width"] / 2, box["width"] / 2):
            for y in (-box["length"] / 2, box["length"] / 2):
                for z in (0, box["height"]):
                    point = inverse @ Vector((config["lane_offset_m"] + x, center_y + y, z))
                    if point.z >= 0:
                        raise ValueError("fit_box_m crosses the camera plane; increase camera height")
                    max_ratio = max(max_ratio, abs(point.x / point.z), abs(point.y / point.z))
    camera.data.lens = camera.data.sensor_width / (2 * config["fit_margin"] * max_ratio)
    return camera.data.lens


def setup_render_settings(config):
    """Use Blender 5 EEVEE and deterministic square PNG output."""
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = config["render_samples"]
    scene.eevee.shadow_pool_size = "1024"
    # The wider fitted views must stay within EEVEE's maximum 1 GB pool.
    scene.eevee.shadow_resolution_scale = 0.5
    scene.render.resolution_x = config["image_size"]
    scene.render.resolution_y = config["image_size"]
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = 1.0
    scene.render.pixel_aspect_y = 1.0
    scene.render.use_border = False
    scene.render.use_crop_to_border = False
    scene.render.fps_base = 1.0
    scene.render.use_compositing = False
    scene.render.use_sequencer = False
    scene.render.use_motion_blur = False
    scene.render.motion_blur_shutter = 0.0
    scene.eevee.motion_blur_max = 0
    scene.eevee.motion_blur_steps = 1
    scene.eevee.use_taa_reprojection = False
    if scene.camera is not None:
        scene.camera.data.dof.use_dof = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False
    scene.render.image_settings.compression = 15
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    scene.view_settings.use_curve_mapping = False
    scene.view_settings.use_white_balance = False
    scene.display_settings.display_device = "sRGB"
    scene.world = bpy.data.worlds.new("FixedWorld")
    background = scene.world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = (0.35, 0.40, 0.45, 1.0)
    background.inputs["Strength"].default_value = 0.8
