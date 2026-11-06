"""Generate fixed-camera vehicle speed sequences in Blender.

Run with: blender --background --python src/generation/generate_dataset.py -- [options]
"""

import argparse
import copy
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path

import bpy
from bpy_extras.object_utils import world_to_camera_view


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from blender_scene import (  # noqa: E402
    clear_scene, fit_camera_lens, passage_envelope, set_camera_angle, setup_camera, setup_render_settings,
    setup_road, setup_sun,
)
from metadata_writer import (  # noqa: E402
    _normalization_fingerprint, atomic_output, check_output_path, file_sha256, is_path_alias,
    read_ground_truth,
    read_complete_ground_truth, rebuild_metadata, write_ground_truth,
)
from model_utils import (  # noqa: E402
    CANONICAL_LENGTH_M, NORMALIZE_INSTRUCTION, SUPPORTED_EXTENSIONS,
    bounding_box_corners, load_normalized_model, remove_model,
)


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
GENERATOR_NAME = "VSD-generate_dataset"
MODEL_STEM_PATTERN = r"[A-Za-z0-9][A-Za-z0-9_\-]*"


def resolve_project_path(path):
    """Resolve relative paths from the project root, independent of Blender's cwd."""
    path = Path(path)
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Generate synthetic speed sequences.")
    parser.add_argument("--config", type=Path, default=Path("configs/generation_config.json"))
    parser.add_argument("--models-dir", type=Path, default=Path("assets/models_normalized"))
    parser.add_argument("--output-dir", type=Path, default=Path("generated_dataset"))
    parser.add_argument("--models", help="Comma-separated model stems")
    parser.add_argument("--speeds", help="Comma-separated speeds in km/h")
    parser.add_argument("--angles", help="Comma-separated camera angles in degrees")
    for option in ("image_size", "render_samples", "fps", "frames_per_pass", "seed"):
        parser.add_argument("--" + option.replace("_", "-"), type=int)
    for option in ("camera_height_m", "camera_lens_mm", "road_width_m",
                   "dash_length_m", "dash_gap_m", "lane_offset_m",
                   "phase_envelope_m"):
        parser.add_argument("--" + option.replace("_", "-"), type=float)
    parser.add_argument("--save-blend", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--reset", action="store_true",
                        help="Delete only validated generator-owned output before generation")
    parser.add_argument("--reset-derived", action="store_true",
                        help="Also delete _flow_cache, _splits and _runs with --reset")
    args = parser.parse_args(argv)
    if args.reset_derived and not args.reset:
        parser.error("--reset-derived requires --reset")
    return args


def _int_list(raw, name):
    values = [_integer(part.strip(), name) for part in raw.split(",")]
    if not values or len(values) != len(set(values)):
        raise ValueError(f"{name} must contain unique comma-separated integers")
    return values


def _integer(value, name):
    """Validate integer-valued inputs without silently truncating them."""
    try:
        number = float(value)
        if isinstance(value, bool) or not math.isfinite(number) or not number.is_integer():
            raise ValueError
        return int(number)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must contain integers; got {value!r}") from None


def load_config(args):
    config = copy.deepcopy(DEFAULT_CONFIG)
    with resolve_project_path(args.config).open("r", encoding="utf-8") as handle:
        config.update(json.load(handle))
    for key in DEFAULT_CONFIG:
        value = getattr(args, key, None)
        if value is not None:
            config[key] = value
    if args.speeds is not None:
        config["speeds_kmh"] = _int_list(args.speeds, "--speeds")
    if args.angles is not None:
        config["angles_deg"] = _int_list(args.angles, "--angles")

    for key in ("image_size", "render_samples", "fps", "frames_per_pass"):
        config[key] = _integer(config[key], key)
        if config[key] <= 0:
            raise ValueError(f"{key} must be positive")
    config["seed"] = _integer(config["seed"], "seed")
    for key in ("camera_height_m", "road_width_m", "fit_margin", "phase_envelope_m",
                "dash_length_m", "dash_gap_m", "lens_fit_speed_kmh"):
        config[key] = float(config[key])
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"{key} must be positive")
    if config["camera_lens_mm"] is not None:
        config["camera_lens_mm"] = float(config["camera_lens_mm"])
        if not math.isfinite(config["camera_lens_mm"]) or config["camera_lens_mm"] <= 0:
            raise ValueError("camera_lens_mm must be positive or null")
    if config["fit_margin"] < 1:
        raise ValueError("fit_margin must be at least 1")
    for key in ("length", "width", "height"):
        value = float(config["fit_box_m"][key])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"fit_box_m.{key} must be positive")
        config["fit_box_m"][key] = value
    if config["fit_box_m"]["length"] < CANONICAL_LENGTH_M:
        raise ValueError("fit_box_m.length must be at least the canonical 4.5 m")
    config["lane_offset_m"] = float(config["lane_offset_m"])
    if not math.isfinite(config["lane_offset_m"]) or abs(config["lane_offset_m"]) >= config["road_width_m"] / 2:
        raise ValueError("lane_offset_m must lie inside the road")
    for key in ("speeds_kmh", "angles_deg"):
        config[key] = [_integer(value, key) for value in config[key]]
        if not config[key] or len(config[key]) != len(set(config[key])):
            raise ValueError(f"{key} must contain unique values")
    if any(speed <= 0 for speed in config["speeds_kmh"]):
        raise ValueError("All speeds must be positive")
    if max(config["speeds_kmh"]) > config["lens_fit_speed_kmh"]:
        raise ValueError("All speeds must be at most lens_fit_speed_kmh")
    if any(not 0 < angle <= 90 for angle in config["angles_deg"]):
        raise ValueError("Angles must be in (0, 90]")
    return config


def find_models(models_dir, names, canonical=True):
    """Discover canonical GLBs, or supported source formats for normalization."""
    if not models_dir.is_dir():
        raise FileNotFoundError(f"Models directory does not exist: {models_dir}")
    models = sorted((path for path in models_dir.iterdir()
                     if path.is_file() and
                     (re.fullmatch(MODEL_STEM_PATTERN + r"\.glb", path.name)
                      if canonical else path.suffix.lower() in SUPPORTED_EXTENSIONS)),
                    key=lambda path: path.name.lower())
    if names:
        requested = {name.strip() for name in names.split(",") if name.strip()}
        found = {path.stem for path in models}
        missing = requested - found
        if missing:
            raise ValueError(f"Unknown model(s): {', '.join(sorted(missing))}")
        models = [path for path in models if path.stem in requested]
    if not models:
        raise ValueError(f"No supported models in {models_dir}")
    for path in models:
        _validate_model_stem(path.stem)
    if len({path.stem for path in models}) != len(models):
        raise ValueError("Model stems must be unique across supported formats")
    return models


def _road_length(config):
    """Cover the phase envelope with ample margin, independent of the grid."""
    furthest_aim = config["camera_height_m"] / math.tan(
        math.radians(30))
    fit_travel = (config["frames_per_pass"] - 1) * config["lens_fit_speed_kmh"] / 3.6 / config["fps"]
    travel = (config["phase_envelope_m"] + fit_travel) / 2
    return max(2000.0, 2 * (furthest_aim + travel + CANONICAL_LENGTH_M + 20))


def _validate_model_stem(name):
    if not re.fullmatch(MODEL_STEM_PATTERN, name):
        raise ValueError(f"Unsafe model stem {name!r}: expected ^[A-Za-z0-9][A-Za-z0-9_\\-]*$")


def pass_path(output_dir, model_name, speed_kmh, angle_deg):
    """Return the one canonical directory for a pass."""
    _validate_model_stem(model_name)
    output_dir = Path(output_dir).absolute()
    directory = output_dir / model_name / f"speed_{speed_kmh:03d}_angle_{angle_deg:02d}"
    check_output_path(directory, output_dir)
    resolved = directory.resolve()
    if resolved == output_dir or not resolved.is_relative_to(output_dir):
        raise ValueError(f"Pass path escapes output directory: {directory}")
    return directory


def _invariant_config(config):
    """Grid selection never changes the calibration of retained passes."""
    return {key: value for key, value in config.items()
            if key not in ("speeds_kmh", "angles_deg")}


def _fingerprint_identity(fingerprint, model_name):
    return {"file": fingerprint["file"], "sha256": fingerprint["sha256"],
            "normalization": _normalization_fingerprint(fingerprint["normalization"], model_name)}


def _model_fingerprint(path):
    """Validate the report and fingerprint only stable, per-model provenance."""
    digest = file_sha256(path)
    try:
        report = json.loads((path.parent / "normalization_report.json").read_text(encoding="utf-8"))
        entry = report["models"][path.stem]
        stable = _normalization_fingerprint(entry, path.stem)
        if (entry["output_sha256"] != digest or entry["output_file"] != path.name or
                type(report["normalizer_version"]) is not int or
                report["normalizer_version"] != entry["normalizer_version"]):
            raise ValueError("normalization report does not match asset")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f"Missing/stale normalization report for {path}: {exc}. "
                         f"{NORMALIZE_INSTRUCTION}") from None
    return {"file": path.name, "sha256": digest, "normalization": stable}


def _check_no_aliases(directory):
    """Inspect every entry before deletion, without descending into aliases."""
    def unreadable(error):
        raise SystemExit(f"Refusing to remove unreadable directory: {error.filename}") from error

    if is_path_alias(directory):
        raise SystemExit(f"Refusing to remove symlink/junction: {directory}")
    for parent, directories, files in os.walk(directory, followlinks=False, onerror=unreadable):
        for name in directories + files:
            path = Path(parent) / name
            if is_path_alias(path):
                raise SystemExit(f"Refusing to remove symlink/junction: {path}")


def _remove_tree(directory):
    """Reject aliases; rmtree also avoids following links and Windows junctions."""
    _check_no_aliases(directory)
    shutil.rmtree(directory)


def _valid_manifest(manifest, allow_legacy=False):
    """Recognize this generator's versioned configuration and model records."""
    valid = (isinstance(manifest, dict) and manifest.get("generator") == GENERATOR_NAME and
            type(manifest.get("generator_version")) is int and
            manifest["generator_version"] in ((5, GENERATOR_VERSION) if allow_legacy else (GENERATOR_VERSION,)) and
            isinstance(manifest.get("invariant_config"), dict) and
            set(_invariant_config(DEFAULT_CONFIG)) <= set(manifest["invariant_config"]) and
            type(manifest["invariant_config"].get("frames_per_pass")) is int and
            manifest["invariant_config"]["frames_per_pass"] > 0 and
            isinstance(manifest.get("models"), dict) and bool(manifest["models"]))
    if not valid:
        return False
    try:
        for name, value in manifest["models"].items():
            stable = _normalization_fingerprint(value["normalization"], name)
            if (not re.fullmatch(MODEL_STEM_PATTERN, name) or
                    Path(value["file"]).stem != name or Path(value["file"]).name != value["file"] or
                    Path(value["file"]).suffix.lower() not in SUPPORTED_EXTENSIONS or
                    stable["output_sha256"] != value["sha256"] or
                    value["normalization"].get("output_file", value["file"]) != value["file"]):
                return False
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
        return False
    return True


def _owned_pass_files(directory, model_name, manifest):
    """Prove pass ownership and allow only the schema's numbered PNGs and truth."""
    identity = re.fullmatch(r"speed_(\d+)_angle_(\d+)", directory.name)
    if model_name not in manifest["models"] or identity is None:
        return None
    speed, angle = map(int, identity.groups())
    if (speed <= 0 or not 0 < angle <= 90 or
            directory.name != f"speed_{speed:03d}_angle_{angle:02d}"):
        return None
    try:
        read_ground_truth(directory, manifest)
    except ValueError as exc:
        raise SystemExit(f"Refusing generation; nothing deleted. Cannot validate pass {directory}: {exc}") from None
    count = manifest["invariant_config"]["frames_per_pass"]
    return {"ground_truth.json", *(f"frame_{index:04d}.png" for index in range(count))}


def _unowned_pass_paths(directory, model_name, manifest):
    """Shared reset/invalidation preflight; never follow aliases or allow extra content."""
    _check_no_aliases(directory)
    owned = (_owned_pass_files(directory, model_name, manifest)
             if directory.is_dir() and re.fullmatch(r"speed_\d+_angle_\d+", directory.name)
             else None)
    if owned is None:
        return [directory]
    return [child for child in directory.iterdir()
            if not child.is_file() or child.name not in owned]


def _validate_reset_output(output_dir, input_paths, reset_derived=False):
    """Validate the entire tree before authorizing deletion of any owned entry."""
    output_dir = Path(output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    protected = [PROJECT_ROOT / name for name in
                 ("src", "configs", "assets", "tests", "docs", "splits", "training_runs",
                  "presentation", ".git", ".venv")]
    if (output_dir == Path(output_dir.anchor) or output_dir == PROJECT_ROOT or
            output_dir in PROJECT_ROOT.parents or not output_dir.is_relative_to(PROJECT_ROOT) or
            any(output_dir == path or output_dir.is_relative_to(path) for path in protected) or
            any(Path(path).resolve().is_relative_to(output_dir.resolve()) for path in input_paths)):
        raise SystemExit(f"Refusing --reset of root, protected, input, or outside-project directory: {output_dir}")
    # Check the original components before resolve() can hide a junction or '..'.
    for path in (output_dir, *output_dir.parents):
        if is_path_alias(path):
            raise SystemExit(f"Refusing --reset through symlink/junction: {path}")
    if ".." in output_dir.parts or output_dir.resolve() != output_dir:
        raise SystemExit(f"Refusing --reset of aliased path: {output_dir}")
    if not output_dir.exists():
        return output_dir
    if not output_dir.is_dir():
        raise SystemExit(f"Refusing --reset of non-directory: {output_dir}")
    _check_no_aliases(output_dir)
    entries = list(output_dir.iterdir())
    if not entries:
        return output_dir
    target = output_dir / "generation_manifest.json"
    try:
        manifest = json.loads(target.read_text(encoding="utf-8"))
        valid = _valid_manifest(manifest, allow_legacy=True)
    except (OSError, ValueError, TypeError):
        valid = False
    if not valid:
        paths = "\n".join(str(path) for path in sorted(output_dir.rglob("*")))
        raise SystemExit(f"Refusing --reset: valid {GENERATOR_NAME} manifest version "
                         f"5 or {GENERATOR_VERSION} required: {target}\nUnverified entries:\n{paths}")
    known_files = {"metadata.csv", "generation_manifest.json", "preview.blend", "preview_scene.blend",
                   "generation.log", "verification_report.json"}
    preview = manifest.get("preview_blend")
    if (isinstance(preview, str) and Path(preview).name == preview and
            Path(preview).suffix == ".blend"):
        known_files.add(preview)
    derived_dirs = {"_flow_cache", "_splits", "_runs"}
    unexpected, derived = [], []

    def unknown(entry):
        unexpected.append(entry)
        if entry.is_dir():
            unexpected.extend(entry.rglob("*"))

    for entry in entries:
        if entry.is_file() and entry.name in known_files:
            continue
        if entry.is_dir() and entry.name in derived_dirs:
            if not reset_derived:
                derived.append(entry)
            continue
        if not entry.is_dir() or entry.name not in manifest["models"]:
            unknown(entry)
            continue
        passes = list(entry.iterdir())
        for directory in passes:
            for path in _unowned_pass_paths(directory, entry.name, manifest):
                unknown(path)
    reasons = []
    if unexpected:
        reasons.append("Unexpected/unowned paths:\n" + "\n".join(str(path) for path in sorted(unexpected)))
    if derived:
        reasons.append("Derived directories require --reset-derived:\n" +
                       "\n".join(str(path) for path in sorted(derived)))
    if reasons:
        raise SystemExit("Refusing --reset; nothing deleted.\n" + "\n".join(reasons))
    return output_dir


def _reset_output(output_dir, input_paths, reset_derived=False):
    """Validate the unresolved destination before removing any existing output."""
    try:
        output_dir = _validate_reset_output(output_dir, input_paths, reset_derived)
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"Refusing --reset; nothing deleted. Cannot validate {output_dir}: {exc}") from None
    if output_dir.exists():
        # Keep the ownership record until all passes/derived output are gone.
        entries = sorted(output_dir.iterdir(), key=lambda path: (
            path.name == "generation_manifest.json", path.name == "metadata.csv",
            not path.is_dir(), path.name))
        for entry in entries:
            print(f"[Reset] Removing {entry}", flush=True)
            if entry.is_dir():
                _remove_tree(entry)
            else:
                entry.unlink()


def validate_save_blend(save_blend, output_dir, input_paths):
    """Validate preview destinations before reset, invalidation, or rendering."""
    if save_blend is None:
        return
    output_dir = Path(output_dir).absolute()
    save_blend = Path(save_blend).absolute()
    if save_blend.suffix.lower() != ".blend":
        raise ValueError("--save-blend must end with .blend")
    resolved = save_blend.resolve()
    if any(resolved == Path(path).resolve() or
           (save_blend.exists() and Path(path).exists() and save_blend.samefile(path))
           for path in input_paths):
        raise ValueError(f"--save-blend collides with an input file: {save_blend}")
    if save_blend.name.lower() in {"generation_manifest.json", "metadata.csv", "ground_truth.json"}:
        raise ValueError(f"--save-blend collides with a dataset control file: {save_blend}")
    controls = [output_dir / "generation_manifest.json", output_dir / "metadata.csv",
                *output_dir.glob("*/speed_*_angle_*/ground_truth.json")]
    if save_blend.exists() and any(path.exists() and save_blend.samefile(path) for path in controls):
        raise ValueError(f"--save-blend collides with a dataset control file: {save_blend}")
    if save_blend.is_relative_to(output_dir):
        check_output_path(save_blend, output_dir)
        if save_blend.parent != output_dir:
            raise ValueError("Store --save-blend directly in the output directory or outside it")
    else:
        for path in (save_blend, *save_blend.parents):
            if is_path_alias(path):
                raise ValueError(f"Refusing preview through symlink/junction: {path}")
    if save_blend.exists() and not save_blend.is_file():
        raise ValueError(f"--save-blend is not a file: {save_blend}")


def prepare_manifest(output_dir, config, models, reset=False, reset_derived=False,
                     save_blend=None, selected_models=None, input_paths=None):
    """Check the entire dataset before resuming or invalidating changed models."""
    output_dir = Path(output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    target = output_dir / "generation_manifest.json"
    input_paths = list(input_paths if input_paths is not None else (
        [resolve_project_path("configs/generation_config.json"), *models] +
        [path.parent / "normalization_report.json" for path in models]))
    validate_save_blend(save_blend, output_dir, input_paths)
    check_output_path(target, output_dir)
    check_output_path(output_dir / "metadata.csv", output_dir)
    if (output_dir / "metadata.csv").exists() and not (output_dir / "metadata.csv").is_file():
        raise ValueError(f"Refusing non-file metadata target: {output_dir / 'metadata.csv'}")
    invariant = _invariant_config(config)
    fingerprints = {path.stem: _model_fingerprint(path) for path in models}
    # Reports and actual imported geometry must all pass before any reset or
    # invalidation can delete existing output, including unselected models.
    for path in models:
        root, objects = load_normalized_model(path)
        remove_model(root, objects)
    pass_dirs = sorted(output_dir.glob("*/speed_*_angle_*")) if not reset else []
    previous = {}
    if not reset and target.exists():
        try:
            previous = json.loads(target.read_text(encoding="utf-8"))
            compatible = _valid_manifest(previous) and previous["invariant_config"] == invariant
        except (OSError, ValueError, KeyError, TypeError):
            compatible = False
        if not compatible:
            raise SystemExit("Generation manifest mismatch. --overwrite cannot change calibration "
                             "while retaining passes. Regenerate in a clean directory or use "
                             "--reset for validated generator-owned output.")
    elif pass_dirs:
        raise SystemExit("Existing passes have no generation manifest. Regenerate in a clean directory.")

    recorded = previous.get("models", {})
    changed = {name for name, fingerprint in fingerprints.items()
               if name in recorded and _fingerprint_identity(recorded[name], name) != fingerprint}
    selected_names = {path.stem for path in (models if selected_models is None else selected_models)}
    for name in sorted(changed - selected_names):
        raise SystemExit(f"model {name} changed; regenerate it with --models {name} or include it")
    for directory in pass_dirs:
        check_output_path(directory / "ground_truth.json", output_dir)
        unowned = _unowned_pass_paths(directory, directory.parent.name, previous)
        if unowned:
            raise SystemExit("Refusing generation; nothing deleted. Unexpected/unowned paths:\n" +
                             "\n".join(str(path) for path in sorted(unowned)))
    invalidated = [directory for directory in pass_dirs if directory.parent.name in changed]
    phase_support = previous.get("passage_phase", {}).get("by_angle_deg", {})
    for angle in config["angles_deg"]:
        y_aim = 0.0 if angle == 90 else -config["camera_height_m"] / math.tan(math.radians(angle))
        support = phase_support.setdefault(str(angle), {})
        phase = passage_phase_support(config, config["lens_fit_speed_kmh"], y_aim)
        support["envelope_y_m"] = phase["envelope_y_m"]
        support["middle_frame_support_y_m"] = phase["middle_frame_support_y_m"]
        by_speed = support.setdefault("first_frame_support_y_m", {})
        for speed in config["speeds_kmh"]:
            by_speed[str(speed)] = passage_phase_support(config, speed, y_aim)["first_frame_support_y_m"]
    manifest = {"generator": GENERATOR_NAME, "generator_version": GENERATOR_VERSION,
                "invariant_config": invariant,
                "models": {**recorded, **fingerprints},
                "passage_phase": {"envelope_m": config["phase_envelope_m"],
                                  "first_frame_distribution": "uniform",
                                  "middle_frame_distribution": "uniform",
                                  "middle_frame_position_speed_independent": True,
                                  "by_angle_deg": phase_support}}
    if save_blend is not None and save_blend.parent == output_dir:
        manifest["preview_blend"] = save_blend.name
    elif "preview_blend" in previous:
        manifest["preview_blend"] = previous["preview_blend"]
    serialized = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    if reset:
        _validate_reset_output(output_dir, input_paths, reset_derived)
    # Preflight every scheduled pass, including owned partial passes without truth,
    # before writing the manifest or deleting any other pass.
    for name in sorted(selected_names):
        for speed in config["speeds_kmh"]:
            for angle in config["angles_deg"]:
                directory = pass_path(output_dir, name, speed, angle)
                check_output_path(directory / "ground_truth.json", output_dir)
                if directory.exists() and not reset:
                    unowned = _unowned_pass_paths(directory, name, previous or manifest)
                    if unowned:
                        raise SystemExit("Refusing generation; nothing deleted. Unexpected/unowned paths:\n" +
                                         "\n".join(str(path) for path in sorted(unowned)))
    if reset:
        _reset_output(output_dir, input_paths, reset_derived)
    for directory in invalidated:
        _remove_tree(directory)
    for name in sorted(changed):
        directory = output_dir / name
        if directory.is_dir() and not any(directory.iterdir()):
            directory.rmdir()
        print(f"[Invalidate] {name}: normalized model content or normalization record changed; removed all its passes", flush=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    with atomic_output(target, output_dir) as handle:
        handle.write(serialized)
    if changed:
        rebuild_metadata(output_dir, manifest)
    return manifest


def passage_phase_support(config, speed_kmh, y_aim):
    """Use a common middle-position interval, independent of the selected speed."""
    travel = (config["frames_per_pass"] - 1) * speed_kmh / 3.6 / config["fps"]
    fit_travel = (config["frames_per_pass"] - 1) * config["lens_fit_speed_kmh"] / 3.6 / config["fps"]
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


def sample_passage_phase(config, model_name, speed_kmh, angle_deg, y_aim):
    """Sample a uniform middle position with the stable per-pass seed scheme."""
    identity = json.dumps([config["seed"], model_name, speed_kmh, angle_deg],
                          ensure_ascii=False, separators=(",", ":"))
    seed = int.from_bytes(hashlib.sha256(identity.encode("utf-8")).digest(), "big")
    fraction = random.Random(seed).random()
    support = passage_phase_support(config, speed_kmh, y_aim)
    middle_min, middle_max = support["middle_frame_support_y_m"]
    middle_y = middle_min + fraction * (middle_max - middle_min)
    first_y = middle_y - support["travel_m"] / 2
    return {"fraction": fraction, "first_y_m": first_y, "middle_y_m": middle_y,
            "offset_m": middle_y - y_aim, **support}


def animate_pass(root, config, speed_kmh, first_y):
    """Keyframe constant +Y motion with linear interpolation."""
    root.animation_data_clear()
    for action in list(bpy.data.actions):
        if action.users == 0:
            bpy.data.actions.remove(action)
    scene = bpy.context.scene
    count = config["frames_per_pass"]
    step = (speed_kmh / 3.6) / config["fps"]
    for index in range(count):
        y = first_y + index * step
        root.location = (config["lane_offset_m"], y, 0)
        root.keyframe_insert(data_path="location", frame=index + 1)
    action = root.animation_data.action
    curves = (curve for layer in action.layers for strip in layer.strips
              for bag in strip.channelbags for curve in bag.fcurves)
    for curve in curves:
        for point in curve.keyframe_points:
            point.interpolation = "LINEAR"
    scene.frame_start = 1
    scene.frame_end = count
    scene.frame_set(1)


def frame_is_visible(imported_objects, camera):
    """Project all car mesh bounding-box corners into the current camera frame."""
    scene = bpy.context.scene
    for corner in bounding_box_corners(imported_objects):
        point = world_to_camera_view(scene, camera, corner)
        if point.z <= 0 or not (0 <= point.x <= 1 and 0 <= point.y <= 1):
            return False
    return True


def save_preview(save_blend, pass_dir):
    """Save the currently prepared pass once, including when resuming."""
    if save_blend is not None:
        bpy.context.scene.render.filepath = str(pass_dir / "frame_0000.png")
        validate_save_blend(save_blend, pass_dir.parents[1], [])
        save_blend.parent.mkdir(parents=True, exist_ok=True)
        filepaths = bpy.context.preferences.filepaths
        save_version = filepaths.save_version
        try:
            filepaths.save_version = 0
            bpy.ops.wm.save_as_mainfile(filepath=str(save_blend))
        finally:
            filepaths.save_version = save_version
        print(f"[Saved] {save_blend}", flush=True)


def render_pass(model_path, imported_objects, root, camera, output_dir,
                config, speed_kmh, angle_deg, model_fingerprint, camera_lens_mm, save_blend=None):
    """Animate, validate, render, and write one sequence."""
    started = time.perf_counter()
    pass_dir = pass_path(output_dir, model_path.stem, speed_kmh, angle_deg)
    check_output_path(pass_dir / "ground_truth.json", output_dir)
    pass_dir.mkdir(parents=True, exist_ok=True)
    (pass_dir / "ground_truth.json").unlink(missing_ok=True)
    y_aim = set_camera_angle(camera, angle_deg, config["camera_height_m"])
    camera.data.lens = camera_lens_mm
    phase = sample_passage_phase(config, model_path.stem, speed_kmh, angle_deg, y_aim)
    animate_pass(root, config, speed_kmh, phase["first_y_m"])
    scene = bpy.context.scene
    scene.render.filepath = str(pass_dir / "frame_0000.png")
    save_preview(save_blend, pass_dir)

    frames = []
    fully_visible = True
    for index in range(config["frames_per_pass"]):
        scene.frame_set(index + 1)
        visible = frame_is_visible(imported_objects, camera)
        if not visible:
            print(f"WARNING: {model_path.stem} speed={speed_kmh} angle={angle_deg} "
                  f"frame={index} car bounding box outside camera view", flush=True)
            fully_visible = False
        filename = f"frame_{index:04d}.png"
        scene.render.filepath = str(pass_dir / filename)
        bpy.ops.render.render(write_still=True)
        frames.append({
            "file": filename,
            "frame_index": index,
            "time_s": index / config["fps"],
            "car_position_m": [float(value) for value in root.location],
        })

    write_ground_truth(pass_dir, {
        "model_name": model_path.stem,
        "model_file": model_path.name,
        "model_sha256": model_fingerprint["sha256"],
        "normalization": model_fingerprint["normalization"],
        "generator_version": GENERATOR_VERSION,
        "passage_phase": phase,
        "speed_kmh": speed_kmh,
        "speed_mps": speed_kmh / 3.6,
        "camera_angle_deg": angle_deg,
        "camera_height_m": config["camera_height_m"],
        "camera_lens_mm": camera.data.lens,
        "generation_config": config,
        "fps": config["fps"],
        "frames_per_pass": config["frames_per_pass"],
        "image_size": config["image_size"],
        "frames": frames,
        "fully_visible": fully_visible,
    })
    print(f"[Pass] {model_path.stem} {speed_kmh:03d} km/h {angle_deg:02d} deg "
          f"{time.perf_counter() - started:.1f}s visible={fully_visible}", flush=True)


def main():
    args = parse_args()
    try:
        config = load_config(args)
        config["road_length_m"] = _road_length(config)
        clear_scene()
        setup_road(config, config["road_length_m"])
        setup_sun()
        camera = setup_camera(config)
        setup_render_settings(config)
        bpy.context.scene.render.fps = config["fps"]
        camera_lenses = {}
        for angle in config["angles_deg"]:
            y_aim = set_camera_angle(camera, angle, config["camera_height_m"])
            lens = fit_camera_lens(camera, config, y_aim)
            camera_lenses[angle] = lens
            print(f"[Camera] angle={angle} lens={lens:.6f} mm", flush=True)
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        raise SystemExit(f"Invalid generation config: {exc}") from None
    models = find_models(resolve_project_path(args.models_dir), args.models)
    all_models = find_models(resolve_project_path(args.models_dir), None)
    output_dir = args.output_dir if args.output_dir.is_absolute() else PROJECT_ROOT / args.output_dir
    save_blend = ((args.save_blend if args.save_blend.is_absolute() else PROJECT_ROOT / args.save_blend)
                  if args.save_blend else None)
    input_paths = [resolve_project_path(args.config), *all_models,
                   resolve_project_path(args.models_dir) / "normalization_report.json"]
    manifest = prepare_manifest(output_dir, config, all_models, args.reset, args.reset_derived,
                                save_blend, models, input_paths)
    saved = False

    try:
        for model_path in models:
            print(f"[Model] {model_path.name}", flush=True)
            model_started = time.perf_counter()
            before = set(bpy.data.objects)
            imported = []
            root = None
            try:
                root, imported = load_normalized_model(
                    model_path, (config["lane_offset_m"], 0, 0))
                bpy.context.scene.camera = camera
                for speed in config["speeds_kmh"]:
                    for angle in config["angles_deg"]:
                        pass_dir = pass_path(output_dir, model_path.stem, speed, angle)
                        first_pass = not saved and save_blend is not None
                        if not args.overwrite and read_complete_ground_truth(pass_dir, manifest):
                            if first_pass:
                                y_aim = set_camera_angle(camera, angle, config["camera_height_m"])
                                camera.data.lens = camera_lenses[angle]
                                phase = sample_passage_phase(config, model_path.stem, speed, angle, y_aim)
                                animate_pass(root, config, speed, phase["first_y_m"])
                                save_preview(save_blend, pass_dir)
                                saved = True
                            print(f"[Skip] {model_path.stem} {speed:03d} km/h {angle:02d} deg", flush=True)
                            continue
                        render_pass(model_path, imported, root, camera, output_dir,
                                    config, speed, angle, manifest["models"][model_path.stem],
                                    camera_lenses[angle],
                                    save_blend if first_pass else None)
                        if first_pass:
                            saved = True
            finally:
                remove_model(root, [obj for obj in bpy.data.objects if obj not in before])
                print(f"[Model done] {model_path.stem} {time.perf_counter() - model_started:.1f}s", flush=True)
    finally:
        count = rebuild_metadata(output_dir, manifest)
        print(f"[Done] {count} complete passes indexed in {output_dir / 'metadata.csv'}", flush=True)


if __name__ == "__main__":
    main()
