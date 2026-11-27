"""Write per-pass ground truth and rebuild the dataset index."""

import csv
import json
import math
import re
from pathlib import Path

from src.common.files import atomic_output, check_output_path, read_json


METADATA_COLUMNS = (
    "relative_pass_path", "model_name", "speed_kmh", "camera_angle_deg",
    "camera_height_m", "fps", "frames_per_pass", "fully_visible",
)
TRUTH_KEYS = {"model_name", "model_file", "model_sha256", "normalization",
              "generator_version", "passage_phase", "speed_kmh", "speed_mps",
              "camera_angle_deg", "camera_height_m", "camera_lens_mm",
              "generation_config", "fps", "frames_per_pass", "image_size",
              "frames", "fully_visible"}


def write_ground_truth(pass_dir, data):
    """Publish a completed pass after its frames have been rendered."""
    pass_dir = Path(pass_dir)
    with atomic_output(pass_dir / "ground_truth.json", pass_dir.parents[1]) as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def normalization_fingerprint(entry, model_name):
    """Keep only provenance and the configuration actually applied to this model.

    Accept both full legacy report entries and compact manifest entries so that
    refreshing verification metrics never invalidates otherwise identical passes.
    """
    config = entry["normalization_config"]
    cleanup_keys = ("planar_height_m", "planar_area_m2", "tiny_extent_m",
                    "ground_margin_m", "detached_margin_m")
    applied = {"car_length_m": config["car_length_m"],
               "cleanup": {key: config["cleanup"][key] for key in cleanup_keys}}
    if applied["car_length_m"] != 4.5:
        raise ValueError("normalization config must use the canonical length")
    if any(
            isinstance(value, bool) or not math.isfinite(float(value)) or float(value) <= 0
            for value in applied["cleanup"].values()):
        raise ValueError("invalid normalization cleanup config")
    for key, override in (("yaw_overrides_deg", "yaw_deg"), ("z_offset_m", "z_offset_m")):
        value = config[key].get(model_name, 0)
        if isinstance(value, bool) or not math.isfinite(float(value)):
            raise ValueError(f"invalid normalization {key} for {model_name}")
        if "overrides_used" in entry and entry["overrides_used"][override] != value:
            raise ValueError(f"normalization {key} does not match applied override")
        applied[key] = {model_name: value}
    for key in ("output_sha256", "source_sha256"):
        if not isinstance(entry[key], str) or not re.fullmatch(r"[0-9a-f]{64}", entry[key]):
            raise ValueError(f"invalid normalization {key}")
    if type(entry["normalizer_version"]) is not int or entry["normalizer_version"] < 1:
        raise ValueError("invalid normalizer version")
    return {key: entry[key] for key in ("output_sha256", "source_sha256", "normalizer_version")} | {
        "normalization_config": applied}


def _require(condition):
    if not condition:
        raise ValueError("schema mismatch")


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _check_provenance(data, name, manifest):
    """Model, normalization, generator and calibration must match the manifest."""
    model = manifest["models"][name]
    config = manifest["invariant_config"]
    count = config["frames_per_pass"]
    _require(type(count) is int and count > 0)
    _require(data["model_name"] == name and data["model_file"] == model["file"])
    _require(data["model_sha256"] == model["sha256"])
    _require(normalization_fingerprint(data["normalization"], name) ==
             normalization_fingerprint(model["normalization"], name))
    _require(type(data["generator_version"]) is int)
    _require(data["generator_version"] == manifest["generator_version"])
    _require(manifest["generator"] == "VSD-generate_dataset" and data["generator_version"] in (5, 6))
    _require({key: value for key, value in data["generation_config"].items()
              if key not in ("speeds_kmh", "angles_deg")} == config)
    for key in ("fps", "frames_per_pass", "image_size"):
        _require(type(data[key]) is int and data[key] == config[key] and data[key] > 0)
    _require(type(data["fully_visible"]) is bool)


def _check_pass_and_frames(data, pass_dir, config):
    """Speed and angle match the folder and the grid; frames are numbered and timed exactly."""
    for key in ("speed_kmh", "camera_angle_deg"):
        _require(type(data[key]) is int and data[key] > 0)
    _require(data["camera_angle_deg"] <= 90)
    _require(pass_dir.name == f"speed_{data['speed_kmh']:03d}_angle_{data['camera_angle_deg']:02d}")
    _require(data["speed_kmh"] in data["generation_config"]["speeds_kmh"])
    _require(data["camera_angle_deg"] in data["generation_config"]["angles_deg"])
    _require(_finite(data["speed_mps"]) and math.isclose(data["speed_mps"], data["speed_kmh"] / 3.6))
    _require(_finite(data["camera_height_m"]) and data["camera_height_m"] == config["camera_height_m"])
    _require(_finite(data["camera_lens_mm"]) and data["camera_lens_mm"] > 0)
    _require(isinstance(data["frames"], list) and len(data["frames"]) == config["frames_per_pass"])
    for index, frame in enumerate(data["frames"]):
        _require(type(frame["frame_index"]) is int and frame["frame_index"] == index)
        _require(frame["file"] == f"frame_{index:04d}.png")
        _require(_finite(frame["time_s"]) and math.isclose(frame["time_s"], index / data["fps"], abs_tol=1e-9))
        position = frame["car_position_m"]
        _require(isinstance(position, list) and len(position) == 3 and all(map(_finite, position)))


def _check_motion(data, config):
    """Constant +Y motion from the recorded first position; returns the pass travel."""
    phase = data["passage_phase"]
    _require(all(_finite(phase[key]) for key in ("fraction", "first_y_m", "offset_m", "envelope_m", "travel_m")))
    _require(0 <= phase["fraction"] < 1)
    for key in ("envelope_y_m", "first_frame_support_y_m"):
        _require(len(phase[key]) == 2 and all(map(_finite, phase[key])) and phase[key][0] <= phase[key][1])
    _require(phase["first_frame_distribution"] == "uniform")
    _require(phase["envelope_m"] == config["phase_envelope_m"])
    travel = (config["frames_per_pass"] - 1) * data["speed_mps"] / data["fps"]
    _require(math.isclose(phase["travel_m"], travel, abs_tol=1e-9))
    for index, frame in enumerate(data["frames"]):
        expected = [config["lane_offset_m"], phase["first_y_m"] + index * data["speed_mps"] / data["fps"], 0]
        _require(all(math.isclose(actual, value, abs_tol=1e-5)
                     for actual, value in zip(frame["car_position_m"], expected)))
    return travel


def _check_middle_frame_phase(data, manifest, travel):
    """Version 6: the middle-frame position lies in the manifest's speed-independent support."""
    count = manifest["invariant_config"]["frames_per_pass"]
    phase = data["passage_phase"]
    _require(_finite(phase["middle_y_m"]))
    _require(phase["middle_frame_distribution"] == "uniform")
    _require(phase["middle_frame_position_speed_independent"] is True)
    _require(_finite(phase["middle_frame_index"]) and phase["middle_frame_index"] == (count - 1) / 2)
    _require(math.isclose(phase["middle_y_m"], phase["first_y_m"] + travel / 2, abs_tol=1e-9))
    support = manifest["passage_phase"]["by_angle_deg"][str(data["camera_angle_deg"])]
    _require(phase["middle_frame_support_y_m"] == support["middle_frame_support_y_m"])
    middle_min, middle_max = phase["middle_frame_support_y_m"]
    _require(all(map(_finite, (middle_min, middle_max))) and middle_min < middle_max)
    _require(math.isclose(phase["middle_y_m"], middle_min + phase["fraction"] * (middle_max - middle_min),
                          abs_tol=1e-9))
    _require(phase["envelope_y_m"] == support["envelope_y_m"])
    _require(phase["first_frame_support_y_m"] == support["first_frame_support_y_m"][str(data["speed_kmh"])])


def validate_ground_truth(data, pass_dir, manifest):
    """Use one strict schema for resume, deletion, and metadata indexing."""
    pass_dir = Path(pass_dir)
    try:
        _require(isinstance(data, dict) and TRUTH_KEYS <= data.keys())
        _check_provenance(data, pass_dir.parent.name, manifest)
        config = manifest["invariant_config"]
        _check_pass_and_frames(data, pass_dir, config)
        travel = _check_motion(data, config)
        if data["generator_version"] >= 6:
            _check_middle_frame_phase(data, manifest, travel)
        return data
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
        raise ValueError(f"Invalid ground truth or manifest mismatch: {pass_dir / 'ground_truth.json'}") from None


def read_ground_truth(pass_dir, manifest=None):
    """Missing truth denotes a partial pass; malformed truth is always refused."""
    pass_dir = Path(pass_dir)
    path = pass_dir / "ground_truth.json"
    check_output_path(path, pass_dir.parents[1])
    if not path.exists():
        return None
    try:
        if manifest is None:
            manifest = read_json(pass_dir.parents[1] / "generation_manifest.json")
        data = read_json(path)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot validate ground truth {path}: {exc}") from None
    return validate_ground_truth(data, pass_dir, manifest)


def read_complete_ground_truth(pass_dir, manifest=None):
    """Validate truth before deciding whether all canonical frames are present."""
    pass_dir = Path(pass_dir)
    data = read_ground_truth(pass_dir, manifest)
    if data is None:
        return None
    for frame in data["frames"]:
        path = pass_dir / frame["file"]
        check_output_path(path, pass_dir.parents[1])
        if not path.is_file() or path.stat().st_size == 0:
            return None
    return data


def _metadata_row(output_dir, pass_dir, data):
    return {
        "relative_pass_path": pass_dir.relative_to(output_dir).as_posix(),
        "model_name": data["model_name"],
        "speed_kmh": data["speed_kmh"],
        "camera_angle_deg": data["camera_angle_deg"],
        "camera_height_m": data["camera_height_m"],
        "fps": data["fps"],
        "frames_per_pass": data["frames_per_pass"],
        "fully_visible": str(data["fully_visible"]).lower(),
    }


def rebuild_metadata(output_dir, manifest=None):
    """Index complete ground-truth files, including passes from earlier runs."""
    output_dir = Path(output_dir)
    rows = []
    for path in sorted(output_dir.glob("*/speed_*_angle_*/ground_truth.json")):
        data = read_complete_ground_truth(path.parent, manifest)
        if data is not None:
            rows.append(_metadata_row(output_dir, path.parent, data))
    with atomic_output(output_dir / "metadata.csv", output_dir, newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=METADATA_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)
