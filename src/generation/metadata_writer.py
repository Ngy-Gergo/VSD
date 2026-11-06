"""Write per-pass ground truth and rebuild the dataset index."""

import csv
import hashlib
import json
import math
import os
import re
import stat
import uuid
from contextlib import contextmanager
from pathlib import Path


METADATA_COLUMNS = (
    "relative_pass_path", "model_name", "speed_kmh", "camera_angle_deg",
    "camera_height_m", "fps", "frames_per_pass", "fully_visible",
)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_path_alias(path):
    """Detect symlinks and Windows junctions without following them."""
    try:
        info = Path(path).lstat()
    except FileNotFoundError:
        return False
    return (stat.S_ISLNK(info.st_mode) or
            bool(getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT))


def check_output_path(target, output_dir):
    """Reject aliases in the target and its parents inside the output root."""
    target, output_dir = Path(target).absolute(), Path(output_dir).absolute()
    if not target.is_relative_to(output_dir):
        raise ValueError(f"Output path escapes output directory: {target}")
    for path in (target, *target.parents):
        if is_path_alias(path):
            raise ValueError(f"Refusing output through symlink/junction: {path}")
        if path == output_dir:
            break


@contextmanager
def atomic_output(target, output_dir, newline=None):
    """Create a private file exclusively, then atomically publish it."""
    target = Path(target)
    check_output_path(target, output_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    check_output_path(temporary, output_dir)
    created = False
    try:
        with temporary.open("x", encoding="utf-8", newline=newline) as handle:
            created = True
            yield handle
        check_output_path(target, output_dir)
        check_output_path(temporary, output_dir)
        os.replace(temporary, target)
    finally:
        if created and not is_path_alias(temporary):
            temporary.unlink(missing_ok=True)


def write_ground_truth(pass_dir, data):
    """Publish a completed pass after its frames have been rendered."""
    pass_dir = Path(pass_dir)
    with atomic_output(pass_dir / "ground_truth.json", pass_dir.parents[1]) as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def _normalization_fingerprint(entry, model_name):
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


def validate_ground_truth(data, pass_dir, manifest):
    """Use one strict schema for resume, deletion, and metadata indexing."""
    pass_dir = Path(pass_dir)

    def require(condition):
        if not condition:
            raise ValueError("schema mismatch")

    try:
        required = {"model_name", "model_file", "model_sha256", "normalization",
                    "generator_version", "passage_phase", "speed_kmh", "speed_mps",
                    "camera_angle_deg", "camera_height_m", "camera_lens_mm",
                    "generation_config", "fps", "frames_per_pass", "image_size",
                    "frames", "fully_visible"}
        require(isinstance(data, dict) and required <= data.keys())
        name = pass_dir.parent.name
        model = manifest["models"][name]
        config = manifest["invariant_config"]
        count = config["frames_per_pass"]
        require(type(count) is int and count > 0)
        require(data["model_name"] == name and data["model_file"] == model["file"])
        require(data["model_sha256"] == model["sha256"])
        require((_normalization_fingerprint(data["normalization"], name) ==
                _normalization_fingerprint(model["normalization"], name)))
        require(type(data["generator_version"]) is int)
        require(data["generator_version"] == manifest["generator_version"])
        require(manifest["generator"] == "VSD-generate_dataset" and data["generator_version"] in (5, 6))
        require({key: value for key, value in data["generation_config"].items()
                if key not in ("speeds_kmh", "angles_deg")} == config)
        for key in ("fps", "frames_per_pass", "image_size"):
            require(type(data[key]) is int and data[key] == config[key] and data[key] > 0)
        require(type(data["fully_visible"]) is bool)

        def finite(value):
            return type(value) in (int, float) and math.isfinite(value)

        for key in ("speed_kmh", "camera_angle_deg"):
            require(type(data[key]) is int and data[key] > 0)
        require(data["camera_angle_deg"] <= 90)
        require(pass_dir.name == f"speed_{data['speed_kmh']:03d}_angle_{data['camera_angle_deg']:02d}")
        require(data["speed_kmh"] in data["generation_config"]["speeds_kmh"])
        require(data["camera_angle_deg"] in data["generation_config"]["angles_deg"])
        require(finite(data["speed_mps"]) and math.isclose(data["speed_mps"], data["speed_kmh"] / 3.6))
        require(finite(data["camera_height_m"]) and data["camera_height_m"] == config["camera_height_m"])
        require(finite(data["camera_lens_mm"]) and data["camera_lens_mm"] > 0)
        require(isinstance(data["frames"], list) and len(data["frames"]) == count)
        for index, frame in enumerate(data["frames"]):
            require(type(frame["frame_index"]) is int and frame["frame_index"] == index)
            require(frame["file"] == f"frame_{index:04d}.png")
            require(finite(frame["time_s"]) and math.isclose(frame["time_s"], index / data["fps"], abs_tol=1e-9))
            position = frame["car_position_m"]
            require(isinstance(position, list) and len(position) == 3 and all(map(finite, position)))
        phase = data["passage_phase"]
        require(all(finite(phase[key]) for key in ("fraction", "first_y_m", "offset_m", "envelope_m", "travel_m")))
        require(0 <= phase["fraction"] < 1)
        for key in ("envelope_y_m", "first_frame_support_y_m"):
            require(len(phase[key]) == 2 and all(map(finite, phase[key])) and phase[key][0] <= phase[key][1])
        require(phase["first_frame_distribution"] == "uniform")
        require(phase["envelope_m"] == config["phase_envelope_m"])
        travel = (count - 1) * data["speed_mps"] / data["fps"]
        require(math.isclose(phase["travel_m"], travel, abs_tol=1e-9))
        for index, frame in enumerate(data["frames"]):
            expected = [config["lane_offset_m"], phase["first_y_m"] + index * data["speed_mps"] / data["fps"], 0]
            require(all(math.isclose(actual, value, abs_tol=1e-5)
                        for actual, value in zip(frame["car_position_m"], expected)))
        if data["generator_version"] >= 6:
            require(finite(phase["middle_y_m"]))
            require(phase["middle_frame_distribution"] == "uniform")
            require(phase["middle_frame_position_speed_independent"] is True)
            require(finite(phase["middle_frame_index"]) and phase["middle_frame_index"] == (count - 1) / 2)
            require(math.isclose(phase["middle_y_m"], phase["first_y_m"] + travel / 2, abs_tol=1e-9))
            support = manifest["passage_phase"]["by_angle_deg"][str(data["camera_angle_deg"])]
            require(phase["middle_frame_support_y_m"] == support["middle_frame_support_y_m"])
            middle_min, middle_max = phase["middle_frame_support_y_m"]
            require(all(map(finite, (middle_min, middle_max))) and middle_min < middle_max)
            require(math.isclose(phase["middle_y_m"], middle_min + phase["fraction"] * (middle_max - middle_min), abs_tol=1e-9))
            require(phase["envelope_y_m"] == support["envelope_y_m"])
            require(phase["first_frame_support_y_m"] == support["first_frame_support_y_m"][str(data["speed_kmh"])])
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
            manifest = json.loads((pass_dir.parents[1] / "generation_manifest.json").read_text(encoding="utf-8"))
        data = json.loads(path.read_text(encoding="utf-8"))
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


def rebuild_metadata(output_dir, manifest=None):
    """Index complete ground-truth files, including passes from earlier runs."""
    output_dir = Path(output_dir)
    rows = []
    for path in sorted(output_dir.glob("*/speed_*_angle_*/ground_truth.json")):
        data = read_complete_ground_truth(path.parent, manifest)
        if data is None:
            continue
        rows.append({
            "relative_pass_path": path.parent.relative_to(output_dir).as_posix(),
            "model_name": data["model_name"],
            "speed_kmh": data["speed_kmh"],
            "camera_angle_deg": data["camera_angle_deg"],
            "camera_height_m": data["camera_height_m"],
            "fps": data["fps"],
            "frames_per_pass": data["frames_per_pass"],
            "fully_visible": str(data["fully_visible"]).lower(),
        })
    with atomic_output(output_dir / "metadata.csv", output_dir, newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=METADATA_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)
