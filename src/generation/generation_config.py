"""Generation defaults, generator identity, and the validated run configuration."""

import copy
import math

from src.common.files import project_path, read_json
from model_utils import CANONICAL_LENGTH_M
from pass_sampling import camera_aim_y, pass_travel_m


DEFAULT_CONFIG = {
    "road_width_m": 7.0, "dash_length_m": 3.0, "dash_gap_m": 6.0,
    "lane_offset_m": 1.75,
    "speeds_kmh": list(range(30, 131, 10)),
    "angles_deg": list(range(30, 91, 10)),
    "image_size": 256, "render_samples": 16, "fps": 30,
    "frames_per_pass": 5, "camera_height_m": 5.0,
    "camera_lens_mm": None, "lens_fit_speed_kmh": 130.0,
    "seed": 42, "phase_envelope_m": 10.0,
    "fit_box_m": {"length": 4.5, "width": 2.0, "height": 2.2},
    "fit_margin": 1.10,
}
# Bump when geometry, phase placement, or render calibration changes.
GENERATOR_VERSION = 6
# The previous version whose datasets --reset may still delete.
LEGACY_GENERATOR_VERSION = 5
GENERATOR_NAME = "VSD-generate_dataset"

GRID_KEYS = ("speeds_kmh", "angles_deg")
POSITIVE_INTEGER_KEYS = ("image_size", "render_samples", "fps", "frames_per_pass")
POSITIVE_FLOAT_KEYS = ("camera_height_m", "road_width_m", "fit_margin", "phase_envelope_m",
                       "dash_length_m", "dash_gap_m", "lens_fit_speed_kmh")


def parse_integer(value, name):
    """Validate integer-valued inputs without silently truncating them."""
    try:
        number = float(value)
        if isinstance(value, bool) or not math.isfinite(number) or not number.is_integer():
            raise ValueError
        return int(number)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must contain integers; got {value!r}") from None


def parse_int_list(raw, name):
    """Parse a comma-separated CLI list of unique integers."""
    values = [parse_integer(part.strip(), name) for part in raw.split(",")]
    if not values or len(values) != len(set(values)):
        raise ValueError(f"{name} must contain unique comma-separated integers")
    return values


def _positive_float(value, name):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _apply_cli_overrides(config, args):
    for key in DEFAULT_CONFIG:
        value = getattr(args, key, None)
        if value is not None:
            config[key] = value
    if args.speeds is not None:
        config["speeds_kmh"] = parse_int_list(args.speeds, "--speeds")
    if args.angles is not None:
        config["angles_deg"] = parse_int_list(args.angles, "--angles")


def _validate_camera_and_road(config):
    for key in POSITIVE_INTEGER_KEYS:
        config[key] = parse_integer(config[key], key)
        if config[key] <= 0:
            raise ValueError(f"{key} must be positive")
    config["seed"] = parse_integer(config["seed"], "seed")
    for key in POSITIVE_FLOAT_KEYS:
        config[key] = _positive_float(config[key], key)
    if config["camera_lens_mm"] is not None:
        config["camera_lens_mm"] = float(config["camera_lens_mm"])
        if not math.isfinite(config["camera_lens_mm"]) or config["camera_lens_mm"] <= 0:
            raise ValueError("camera_lens_mm must be positive or null")
    if config["fit_margin"] < 1:
        raise ValueError("fit_margin must be at least 1")
    for key in ("length", "width", "height"):
        config["fit_box_m"][key] = _positive_float(config["fit_box_m"][key], f"fit_box_m.{key}")
    if config["fit_box_m"]["length"] < CANONICAL_LENGTH_M:
        raise ValueError("fit_box_m.length must be at least the canonical 4.5 m")
    config["lane_offset_m"] = float(config["lane_offset_m"])
    if not math.isfinite(config["lane_offset_m"]) or abs(config["lane_offset_m"]) >= config["road_width_m"] / 2:
        raise ValueError("lane_offset_m must lie inside the road")


def _validate_grid(config):
    for key in GRID_KEYS:
        config[key] = [parse_integer(value, key) for value in config[key]]
        if not config[key] or len(config[key]) != len(set(config[key])):
            raise ValueError(f"{key} must contain unique values")
    if any(speed <= 0 for speed in config["speeds_kmh"]):
        raise ValueError("All speeds must be positive")
    if max(config["speeds_kmh"]) > config["lens_fit_speed_kmh"]:
        raise ValueError("All speeds must be at most lens_fit_speed_kmh")
    if any(not 0 < angle <= 90 for angle in config["angles_deg"]):
        raise ValueError("Angles must be in (0, 90]")


def load_config(args, project_root=None):
    """Merge defaults, the JSON config file and CLI overrides, then validate every value."""
    config = copy.deepcopy(DEFAULT_CONFIG)
    config.update(read_json(project_path(args.config, project_root)))
    _apply_cli_overrides(config, args)
    _validate_camera_and_road(config)
    _validate_grid(config)
    return config


def invariant_config(config):
    """Grid selection never changes the calibration of retained passes."""
    return {key: value for key, value in config.items() if key not in GRID_KEYS}


def road_length(config):
    """Cover the phase envelope with ample margin, independent of the grid."""
    furthest_aim = -camera_aim_y(30, config["camera_height_m"])
    travel = (config["phase_envelope_m"] + pass_travel_m(config, config["lens_fit_speed_kmh"])) / 2
    return max(2000.0, 2 * (furthest_aim + travel + CANONICAL_LENGTH_M + 20))
