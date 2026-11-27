"""Pure pass geometry: camera aim point, common passage envelope, and seeded phase sampling.

No bpy: the scene builder, the manifest and the tests share these exact formulas.
"""

import hashlib
import json
import math
import random


def camera_aim_y(angle_deg, height_m):
    """Road Y hit by the optical axis of a camera `angle_deg` below horizontal."""
    return 0.0 if angle_deg == 90 else -height_m / math.tan(math.radians(angle_deg))


def pass_travel_m(config, speed_kmh):
    """Distance the car covers between the first and the last frame."""
    return (config["frames_per_pass"] - 1) * speed_kmh / 3.6 / config["fps"]


def passage_envelope(config, y_aim):
    """Bound all frames for the common middle-position interval at reference speed."""
    box = config["fit_box_m"]
    envelope = config["phase_envelope_m"] + pass_travel_m(config, config["lens_fit_speed_kmh"])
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


def passage_phase_support(config, speed_kmh, y_aim):
    """Use a common middle-position interval, independent of the selected speed."""
    travel = pass_travel_m(config, speed_kmh)
    fit_travel = pass_travel_m(config, config["lens_fit_speed_kmh"])
    y_min, y_max = passage_envelope(config, y_aim)
    middle_min, middle_max = y_min + fit_travel / 2, y_max - fit_travel / 2
    return {"envelope_m": config["phase_envelope_m"], "envelope_y_m": [y_min, y_max],
            "travel_m": travel,
            "middle_frame_support_y_m": [middle_min, middle_max],
            "middle_frame_index": (config["frames_per_pass"] - 1) / 2,
            "middle_frame_distribution": "uniform",
            "middle_frame_position_speed_independent": True,
            "first_frame_support_y_m": [middle_min - travel / 2, middle_max - travel / 2],
            "first_frame_distribution": "uniform"}


def _pass_fraction(config, model_name, speed_kmh, angle_deg):
    """Stable uniform [0, 1) draw seeded by the run seed and the pass identity."""
    identity = json.dumps([config["seed"], model_name, speed_kmh, angle_deg],
                          ensure_ascii=False, separators=(",", ":"))
    seed = int.from_bytes(hashlib.sha256(identity.encode("utf-8")).digest(), "big")
    return random.Random(seed).random()


def sample_passage_phase(config, model_name, speed_kmh, angle_deg, y_aim):
    """Sample a uniform middle position with the stable per-pass seed scheme."""
    fraction = _pass_fraction(config, model_name, speed_kmh, angle_deg)
    support = passage_phase_support(config, speed_kmh, y_aim)
    middle_min, middle_max = support["middle_frame_support_y_m"]
    middle_y = middle_min + fraction * (middle_max - middle_min)
    first_y = middle_y - support["travel_m"] / 2
    return {"fraction": fraction, "first_y_m": first_y, "middle_y_m": middle_y,
            "offset_m": middle_y - y_aim, **support}


def update_phase_support(by_angle, config):
    """Record each configured angle's envelope and per-speed support in `by_angle` (in place).

    Angles and speeds recorded by earlier runs stay, so retained passes remain verifiable.
    """
    for angle in config["angles_deg"]:
        y_aim = camera_aim_y(angle, config["camera_height_m"])
        support = by_angle.setdefault(str(angle), {})
        reference = passage_phase_support(config, config["lens_fit_speed_kmh"], y_aim)
        support["envelope_y_m"] = reference["envelope_y_m"]
        support["middle_frame_support_y_m"] = reference["middle_frame_support_y_m"]
        by_speed = support.setdefault("first_frame_support_y_m", {})
        for speed in config["speeds_kmh"]:
            by_speed[str(speed)] = passage_phase_support(config, speed, y_aim)["first_frame_support_y_m"]
    return by_angle
