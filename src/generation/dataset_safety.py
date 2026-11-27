"""Ownership, alias and containment checks that gate every dataset deletion or overwrite.

Each check runs before any effect. A refusal raises SystemExit (``nothing deleted``)
or ValueError and leaves every existing byte and entry in place.
"""

import os
import re
import shutil
from pathlib import Path

from src.common.files import check_output_path, is_path_alias, read_json
from dataset_manifest import is_valid_manifest
from generation_config import GENERATOR_NAME, GENERATOR_VERSION, LEGACY_GENERATOR_VERSION
from metadata_writer import read_ground_truth
from model_utils import validate_model_stem


PASS_DIR_PATTERN = r"speed_(\d+)_angle_(\d+)"
PROTECTED_PROJECT_DIRS = ("src", "configs", "assets", "tests", "docs", "splits", "training_runs",
                          "presentation", ".git", ".venv")
OWNED_TOP_LEVEL_FILES = {"metadata.csv", "generation_manifest.json", "preview.blend", "preview_scene.blend",
                         "generation.log", "verification_report.json"}
DERIVED_DIRS = {"_flow_cache", "_splits", "_runs"}
CONTROL_FILE_NAMES = {"generation_manifest.json", "metadata.csv", "ground_truth.json"}


def project_relative(path, project_root):
    """Anchor a relative path at the project root without resolving it.

    Resolving here would hide junctions and '..' from the alias checks below.
    """
    path = Path(path)
    return path if path.is_absolute() else project_root / path


def pass_path(output_dir, model_name, speed_kmh, angle_deg):
    """Return the one canonical directory for a pass."""
    validate_model_stem(model_name)
    output_dir = Path(output_dir).absolute()
    directory = output_dir / model_name / f"speed_{speed_kmh:03d}_angle_{angle_deg:02d}"
    check_output_path(directory, output_dir)
    resolved = directory.resolve()
    if resolved == output_dir or not resolved.is_relative_to(output_dir):
        raise ValueError(f"Pass path escapes output directory: {directory}")
    return directory


def check_no_aliases(directory):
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


def remove_tree(directory):
    """Reject aliases; rmtree also avoids following links and Windows junctions."""
    check_no_aliases(directory)
    shutil.rmtree(directory)


def owned_pass_files(directory, model_name, manifest):
    """Prove pass ownership and allow only the schema's numbered PNGs and truth."""
    identity = re.fullmatch(PASS_DIR_PATTERN, directory.name)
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


def unowned_pass_paths(directory, model_name, manifest):
    """Shared reset/invalidation preflight; never follow aliases or allow extra content."""
    check_no_aliases(directory)
    owned = None
    if directory.is_dir() and re.fullmatch(PASS_DIR_PATTERN, directory.name):
        owned = owned_pass_files(directory, model_name, manifest)
    if owned is None:
        return [directory]
    return [child for child in directory.iterdir()
            if not child.is_file() or child.name not in owned]


def refuse_unowned(paths):
    """Stop generation, before any deletion, when a pass holds content it does not own."""
    if paths:
        raise SystemExit("Refusing generation; nothing deleted. Unexpected/unowned paths:\n" +
                         "\n".join(str(path) for path in sorted(paths)))


def preflight_scheduled_passes(output_dir, config, model_names, manifest, reset):
    """Check every pass this run will write, including owned partial passes without truth."""
    for name in sorted(model_names):
        for speed in config["speeds_kmh"]:
            for angle in config["angles_deg"]:
                directory = pass_path(output_dir, name, speed, angle)
                check_output_path(directory / "ground_truth.json", output_dir)
                if directory.exists() and not reset:
                    refuse_unowned(unowned_pass_paths(directory, name, manifest))


def _check_reset_target(output_dir, input_paths, project_root):
    """Only a plain, unaliased directory strictly inside the project, holding no input, may be reset."""
    protected = [project_root / name for name in PROTECTED_PROJECT_DIRS]
    if (output_dir == Path(output_dir.anchor) or output_dir == project_root or
            output_dir in project_root.parents or not output_dir.is_relative_to(project_root) or
            any(output_dir == path or output_dir.is_relative_to(path) for path in protected) or
            any(Path(path).resolve().is_relative_to(output_dir.resolve()) for path in input_paths)):
        raise SystemExit(f"Refusing --reset of root, protected, input, or outside-project directory: {output_dir}")
    # Check the original components before resolve() can hide a junction or '..'.
    for path in (output_dir, *output_dir.parents):
        if is_path_alias(path):
            raise SystemExit(f"Refusing --reset through symlink/junction: {path}")
    if ".." in output_dir.parts or output_dir.resolve() != output_dir:
        raise SystemExit(f"Refusing --reset of aliased path: {output_dir}")


def _read_owning_manifest(output_dir):
    """A non-empty reset target must carry this generator's valid (current or legacy) manifest."""
    target = output_dir / "generation_manifest.json"
    try:
        manifest = read_json(target)
        valid = is_valid_manifest(manifest, allow_legacy=True)
    except (OSError, ValueError, TypeError):
        valid = False
    if not valid:
        paths = "\n".join(str(path) for path in sorted(output_dir.rglob("*")))
        raise SystemExit(f"Refusing --reset: valid {GENERATOR_NAME} manifest version "
                         f"{LEGACY_GENERATOR_VERSION} or {GENERATOR_VERSION} required: {target}\n"
                         f"Unverified entries:\n{paths}")
    return manifest


def _unverified_reset_entries(entries, manifest, reset_derived):
    """Split top-level entries into foreign paths and derived directories lacking --reset-derived."""
    known_files = set(OWNED_TOP_LEVEL_FILES)
    preview = manifest.get("preview_blend")
    if isinstance(preview, str) and Path(preview).name == preview and Path(preview).suffix == ".blend":
        known_files.add(preview)  # a preview scene the manifest itself declares
    unexpected, derived = [], []

    def unknown(entry):
        unexpected.append(entry)
        if entry.is_dir():
            unexpected.extend(entry.rglob("*"))

    for entry in entries:
        if entry.is_file() and entry.name in known_files:
            continue
        if entry.is_dir() and entry.name in DERIVED_DIRS:
            if not reset_derived:
                derived.append(entry)
            continue
        if not entry.is_dir() or entry.name not in manifest["models"]:
            unknown(entry)
            continue
        for directory in entry.iterdir():
            for path in unowned_pass_paths(directory, entry.name, manifest):
                unknown(path)
    return unexpected, derived


def validate_reset_output(output_dir, input_paths, project_root, reset_derived=False):
    """Validate the entire tree before authorizing deletion of any owned entry."""
    output_dir = project_relative(output_dir, project_root)
    _check_reset_target(output_dir, input_paths, project_root)
    if not output_dir.exists():
        return output_dir
    if not output_dir.is_dir():
        raise SystemExit(f"Refusing --reset of non-directory: {output_dir}")
    check_no_aliases(output_dir)
    entries = list(output_dir.iterdir())
    if not entries:
        return output_dir
    manifest = _read_owning_manifest(output_dir)
    unexpected, derived = _unverified_reset_entries(entries, manifest, reset_derived)
    reasons = []
    if unexpected:
        reasons.append("Unexpected/unowned paths:\n" + "\n".join(str(path) for path in sorted(unexpected)))
    if derived:
        reasons.append("Derived directories require --reset-derived:\n" +
                       "\n".join(str(path) for path in sorted(derived)))
    if reasons:
        raise SystemExit("Refusing --reset; nothing deleted.\n" + "\n".join(reasons))
    return output_dir


def _reset_order(path):
    """Passes and derived directories first, metadata near the end, the ownership manifest last."""
    return (path.name == "generation_manifest.json", path.name == "metadata.csv",
            not path.is_dir(), path.name)


def reset_output(output_dir, input_paths, project_root, reset_derived=False):
    """Validate the unresolved destination before removing any existing output."""
    try:
        output_dir = validate_reset_output(output_dir, input_paths, project_root, reset_derived)
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"Refusing --reset; nothing deleted. Cannot validate {output_dir}: {exc}") from None
    if not output_dir.exists():
        return
    # Keep the ownership record until all passes/derived output are gone, so an
    # interrupted reset stays verifiable and can simply be rerun.
    for entry in sorted(output_dir.iterdir(), key=_reset_order):
        print(f"[Reset] Removing {entry}", flush=True)
        if entry.is_dir():
            remove_tree(entry)
        else:
            entry.unlink()


def remove_invalidated_passes(output_dir, pass_dirs, changed):
    """Delete the already validated passes of changed models, then their empty model folders."""
    for directory in pass_dirs:
        remove_tree(directory)
    for name in sorted(changed):
        directory = output_dir / name
        if directory.is_dir() and not any(directory.iterdir()):
            directory.rmdir()
        print(f"[Invalidate] {name}: normalized model content or normalization record changed; "
              "removed all its passes", flush=True)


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
    if save_blend.name.lower() in CONTROL_FILE_NAMES:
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
