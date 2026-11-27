"""Generation manifest: per-model fingerprints, ownership validity, and the manifest document."""

import re
from pathlib import Path

from src.common.files import file_sha256, read_json
from generation_config import (
    DEFAULT_CONFIG, GENERATOR_NAME, GENERATOR_VERSION, LEGACY_GENERATOR_VERSION, invariant_config,
)
from metadata_writer import normalization_fingerprint
from model_utils import MODEL_STEM_PATTERN, NORMALIZE_INSTRUCTION, SUPPORTED_EXTENSIONS


def fingerprint_identity(fingerprint, model_name):
    """Reduce a recorded fingerprint to the fields that decide whether passes stay valid."""
    return {"file": fingerprint["file"], "sha256": fingerprint["sha256"],
            "normalization": normalization_fingerprint(fingerprint["normalization"], model_name)}


def model_fingerprint(path):
    """Validate the report and fingerprint only stable, per-model provenance."""
    digest = file_sha256(path)
    try:
        report = read_json(path.parent / "normalization_report.json")
        entry = report["models"][path.stem]
        stable = normalization_fingerprint(entry, path.stem)
        if (entry["output_sha256"] != digest or entry["output_file"] != path.name or
                type(report["normalizer_version"]) is not int or
                report["normalizer_version"] != entry["normalizer_version"]):
            raise ValueError("normalization report does not match asset")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f"Missing/stale normalization report for {path}: {exc}. "
                         f"{NORMALIZE_INSTRUCTION}") from None
    return {"file": path.name, "sha256": digest, "normalization": stable}


def changed_models(fingerprints, recorded):
    """Names whose current fingerprint differs from the one recorded in the manifest."""
    return {name for name, fingerprint in fingerprints.items()
            if name in recorded and fingerprint_identity(recorded[name], name) != fingerprint}


def _has_valid_header(manifest, allow_legacy):
    versions = (LEGACY_GENERATOR_VERSION, GENERATOR_VERSION) if allow_legacy else (GENERATOR_VERSION,)
    return (isinstance(manifest, dict) and manifest.get("generator") == GENERATOR_NAME and
            type(manifest.get("generator_version")) is int and
            manifest["generator_version"] in versions and
            isinstance(manifest.get("invariant_config"), dict) and
            set(invariant_config(DEFAULT_CONFIG)) <= set(manifest["invariant_config"]) and
            type(manifest["invariant_config"].get("frames_per_pass")) is int and
            manifest["invariant_config"]["frames_per_pass"] > 0 and
            isinstance(manifest.get("models"), dict) and bool(manifest["models"]))


def _is_valid_model_record(name, record):
    stable = normalization_fingerprint(record["normalization"], name)
    file = Path(record["file"])
    return bool(re.fullmatch(MODEL_STEM_PATTERN, name) and
                file.stem == name and file.name == record["file"] and
                file.suffix.lower() in SUPPORTED_EXTENSIONS and
                stable["output_sha256"] == record["sha256"] and
                record["normalization"].get("output_file", record["file"]) == record["file"])


def is_valid_manifest(manifest, allow_legacy=False):
    """Recognize this generator's versioned configuration and model records."""
    if not _has_valid_header(manifest, allow_legacy):
        return False
    try:
        return all(_is_valid_model_record(name, record) for name, record in manifest["models"].items())
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
        return False


def read_resumable_manifest(target, invariant, has_passes):
    """Return the manifest to resume from, or {} for a fresh dataset; refuse anything else."""
    if not target.exists():
        if has_passes:
            raise SystemExit("Existing passes have no generation manifest. Regenerate in a clean directory.")
        return {}
    try:
        previous = read_json(target)
        compatible = is_valid_manifest(previous) and previous["invariant_config"] == invariant
    except (OSError, ValueError, KeyError, TypeError):
        compatible = False
    if not compatible:
        raise SystemExit("Generation manifest mismatch. --overwrite cannot change calibration "
                         "while retaining passes. Regenerate in a clean directory or use "
                         "--reset for validated generator-owned output.")
    return previous


def build_manifest(invariant, models, config, phase_support):
    """The ownership record: calibration, model provenance, and passage-phase supports."""
    return {"generator": GENERATOR_NAME, "generator_version": GENERATOR_VERSION,
            "invariant_config": invariant,
            "models": models,
            "passage_phase": {"envelope_m": config["phase_envelope_m"],
                              "first_frame_distribution": "uniform",
                              "middle_frame_distribution": "uniform",
                              "middle_frame_position_speed_independent": True,
                              "by_angle_deg": phase_support}}
