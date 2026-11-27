"""Read and validate generated-dataset files: metadata.csv, the manifest, passes and PNGs."""

import csv
import math
import struct
import zlib
from pathlib import Path, PureWindowsPath

from src.common.files import read_json


# Keep in sync with generation/model_utils.py, which imports Blender's bpy.
SUPPORTED_EXTENSIONS = (".glb", ".gltf", ".fbx", ".obj")
OUTPUT_COLUMNS = (
    "relative_pass_path", "model_name", "speed_kmh", "camera_angle_deg",
    "camera_height_m", "fps", "frames_per_pass",
)
METADATA_COLUMNS = (*OUTPUT_COLUMNS, "fully_visible")
_UNREAD_MANIFEST = object()


def frame_name(index):
    return f"frame_{index:04d}.png"


def relative_pass_path(dataset_dir, value):
    """Normalize a ``<model>/<pass>`` path and reject anything leaving ``dataset_dir``."""
    path = Path(value.replace("\\", "/"))
    if (not value or path.is_absolute() or PureWindowsPath(value).drive
            or ".." in path.parts or len(path.parts) != 2):
        raise ValueError(f"Invalid relative_pass_path: {value!r}")
    if not (dataset_dir / path).resolve().is_relative_to(dataset_dir.resolve()):
        raise ValueError(f"Pass path escapes dataset directory: {value!r}")
    return path.as_posix()


def number(value, name, positive=False):
    """Parse a finite float (optionally > 0); ``name`` labels the error."""
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0):
        raise ValueError(f"Invalid {name}: {value!r}")
    return result


def frame_count(value):
    """Parse a positive integer frame count (``"5"``, ``5`` and ``5.0`` are accepted)."""
    result = number(value, "frames_per_pass", positive=True)
    if not result.is_integer():
        raise ValueError(f"Invalid frames_per_pass: {value!r}")
    return int(result)


def is_positive_int(value):
    """True for a real ``int`` (not bool) of at least 1."""
    return type(value) is int and value >= 1


def read_dataset_csv(path, required_columns, missing_error):
    """Read a dataset CSV (a UTF-8 BOM is tolerated) after checking its header.

    Absent required columns raise ``missing_error``, where ``{missing}`` becomes their
    sorted, comma-separated names; rows are not parsed in that case.
    """
    with Path(path).open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = set(required_columns) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(missing_error.format(missing=", ".join(sorted(missing))))
        return list(reader)


def claim_pass_path(dataset_dir, row, seen, duplicate_label="Duplicate pass"):
    """Validate ``row``'s pass path, record it in ``seen`` and check its model folder.

    Returns the normalized path; a repeated path raises ``"<duplicate_label>: <path>"``.
    """
    path = relative_pass_path(dataset_dir, row["relative_pass_path"])
    if path in seen:
        raise ValueError(f"{duplicate_label}: {path}")
    seen.add(path)
    if Path(path).parts[0] != row["model_name"]:
        raise ValueError(f"Model/path mismatch: {path}")
    return path


def read_metadata(dataset_dir):
    """Read metadata.csv; every row is stripped and validated in place."""
    rows = read_dataset_csv(dataset_dir / "metadata.csv", METADATA_COLUMNS,
                            "metadata.csv is missing columns: {missing}")
    seen = set()
    for row_number, row in enumerate(rows, start=2):
        try:
            if None in row:
                raise ValueError("too many CSV fields")
            for key in METADATA_COLUMNS:
                row[key] = (row.get(key) or "").strip()
            row["relative_pass_path"] = claim_pass_path(dataset_dir, row, seen)
            for key in ("speed_kmh", "camera_angle_deg", "camera_height_m", "fps"):
                number(row[key], key, positive=True)
            frame_count(row["frames_per_pass"])
            row["fully_visible"] = row["fully_visible"].lower()
            if row["fully_visible"] not in ("true", "false"):
                raise ValueError("fully_visible must be true or false")
        except (ValueError, TypeError) as exc:
            raise ValueError(f"metadata.csv row {row_number}: {exc}") from exc
    return rows


def read_manifest(dataset_dir, require_manifest=False):
    """Read and validate generation_manifest.json; ``None`` when it is absent and optional."""
    try:
        manifest = read_json(dataset_dir / "generation_manifest.json")
    except FileNotFoundError:
        if require_manifest:
            raise ValueError("Missing generation_manifest.json (--require-manifest).")
        return None
    if not isinstance(manifest, dict):
        raise ValueError("generation_manifest.json must be an object")
    if not is_positive_int(manifest.get("generator_version")):
        raise ValueError("generation_manifest.json needs a positive integer generator_version")
    for key in ("invariant_config", "models"):
        if not isinstance(manifest.get(key), dict) or not manifest[key]:
            raise ValueError(f"generation_manifest.json needs a nonempty {key} object")
    for name, model in manifest["models"].items():
        if not isinstance(model, dict):
            raise ValueError(f"Manifest model {name}: expected an object")
        normalization = model.get("normalization")
        if not isinstance(normalization, dict) or not normalization:
            raise ValueError(f"Manifest model {name}: missing normalization object")
        if not is_positive_int(normalization.get("normalizer_version")):
            raise ValueError(f"Manifest model {name}: invalid normalizer_version")
        config = normalization.get("normalization_config")
        if not isinstance(config, dict) or not config:
            raise ValueError(f"Manifest model {name}: missing normalization_config object")
        for digest in (model.get("sha256"), normalization.get("source_sha256"),
                       normalization.get("output_sha256")):
            if (not isinstance(digest, str) or len(digest) != 64
                    or any(char not in "0123456789abcdef" for char in digest)):
                raise ValueError(f"Manifest model {name}: invalid sha256")
        if normalization["output_sha256"] != model["sha256"]:
            raise ValueError(f"Manifest model {name}: normalization output_sha256 != model sha256")
    return manifest


def manifest_fields_match(actual, expected):
    """True when ``actual`` contains every (nested) field of ``expected`` with equal values."""
    # Legacy normalization records can also contain verification metrics.
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(
            key in actual and manifest_fields_match(actual[key], value)
            for key, value in expected.items()
        )
    return actual == expected


def _png_layout(ihdr, image_size):
    """Validate the IHDR payload; return ``(row_size, expected_size)`` of the raw scanlines."""
    width, height, depth, color, compression, filtering, interlace = struct.unpack(">IIBBBBB", ihdr)
    if width == 0 or height == 0 or (image_size is not None
                                   and (width, height) != (image_size, image_size)):
        raise ValueError(f"PNG dimensions {width}x{height} != image_size {image_size}")
    if color not in (2, 6) or depth not in (8, 16):
        raise ValueError("PNG must use RGB or RGBA with 8- or 16-bit depth")
    if compression != 0 or filtering != 0:
        raise ValueError("invalid PNG IHDR encoding")
    if interlace != 0:
        raise ValueError("interlaced PNG is not supported")
    bytes_per_pixel = (3 if color == 2 else 4) * (depth // 8)
    row_size = 1 + width * bytes_per_pixel
    return row_size, height * row_size


def _decode_idat_block(decompressor, block, decoded_size, row_size, expected_size):
    """Feed one IDAT block to the image's zlib stream; return the new decoded size.

    Consecutive IDAT payloads form one zlib stream. Both input and output buffers are
    bounded instead of retaining the image; every scanline filter byte is checked.
    """
    while True:
        limit = min(65536, expected_size - decoded_size + 1)
        try:
            decoded = decompressor.decompress(block, limit)
        except zlib.error as exc:
            raise ValueError(f"invalid PNG compressed data: {exc}") from exc
        if decompressor.unused_data:
            raise ValueError("unexpected data after PNG zlib stream")
        if decoded_size + len(decoded) > expected_size:
            raise ValueError("invalid PNG decompressed size")
        filters = decoded[(-decoded_size) % row_size::row_size]
        if any(value > 4 for value in filters):
            raise ValueError("invalid PNG scanline filter")
        decoded_size += len(decoded)
        block = decompressor.unconsumed_tail
        if not block and len(decoded) < limit:
            return decoded_size


def validate_png(path, image_size):
    """Fully check a PNG: chunk CRCs, RGB(A) IHDR, size, zlib stream and scanline filters."""
    with path.open("rb") as png_file:
        if png_file.read(8) != b"\x89PNG\r\n\x1a\n":
            raise ValueError("invalid PNG signature")
        layout = None  # (row_size, expected_size), known once the leading IHDR is read
        has_data = False
        decompressor = zlib.decompressobj()
        decoded_size = 0
        while True:
            header = png_file.read(8)
            if len(header) != 8:
                raise ValueError("truncated PNG (missing chunk or IEND)")
            length, kind = struct.unpack(">I4s", header)
            ihdr = b""
            checksum_value = zlib.crc32(kind)
            remaining = length
            while remaining:
                block = png_file.read(min(remaining, 65536))
                if not block:
                    raise ValueError("truncated PNG chunk")
                remaining -= len(block)
                checksum_value = zlib.crc32(block, checksum_value)
                if kind == b"IHDR" and length == 13:
                    ihdr += block
                elif kind == b"IDAT" and layout is not None:
                    decoded_size = _decode_idat_block(decompressor, block, decoded_size, *layout)
            checksum = png_file.read(4)
            if len(checksum) != 4:
                raise ValueError("truncated PNG chunk")
            if checksum_value != struct.unpack(">I", checksum)[0]:
                raise ValueError("invalid PNG chunk checksum")
            if layout is None:
                if kind != b"IHDR" or length != 13:
                    raise ValueError("PNG must start with a 13-byte IHDR")
                layout = _png_layout(ihdr, image_size)
            elif kind == b"IHDR":
                raise ValueError("duplicate PNG IHDR")
            if kind == b"IDAT" and length:
                has_data = True
            if kind == b"IEND":
                if length != 0 or not has_data:
                    raise ValueError("invalid PNG IEND or missing image data")
                if not decompressor.eof:
                    raise ValueError("incomplete PNG zlib stream")
                if decoded_size != layout[1]:
                    raise ValueError("invalid PNG decompressed size")
                if png_file.read(1):
                    raise ValueError("unexpected data after PNG IEND")
                return


def _check_provenance(truth, config, row, manifest, issues):
    """Append differences between a pass's ground truth and generation_manifest.json."""
    if (type(truth.get("generator_version")) is not int
            or truth["generator_version"] != manifest["generator_version"]):
        issues.append("ground_truth.json generator_version != generation_manifest.json")
    model = manifest["models"].get(row["model_name"])
    if model is None:
        issues.append("Model is missing from generation_manifest.json")
    else:
        if truth.get("model_sha256") != model["sha256"]:
            issues.append("ground_truth.json model_sha256 != manifest model sha256")
        if not manifest_fields_match(truth.get("normalization"), model["normalization"]):
            issues.append("ground_truth.json normalization != manifest normalization")
    # The speed/angle grid varies per pass; everything else must match the manifest.
    invariant = {key: value for key, value in config.items()
                 if key not in ("speeds_kmh", "angles_deg")}
    if invariant != manifest["invariant_config"]:
        issues.append("ground_truth.json invariant config != generation_manifest.json")


def _check_motion(truth, config, row, count, issues):
    """Append problems with the car path: straight +Y motion of speed_mps / fps per frame.

    Issues found before an invalid frame raises stay in ``issues``.
    """
    frames = truth.get("frames")
    if not isinstance(frames, list):
        raise ValueError("frames must be a list")
    if len(frames) != count:
        issues.append(f"Ground-truth frame count {len(frames)} != frames_per_pass {count}")
    speed_mps = number(truth.get("speed_mps"), "speed_mps", positive=True)
    if abs(speed_mps - float(row["speed_kmh"]) / 3.6) > 1e-6:
        issues.append("speed_mps != speed_kmh / 3.6")
    step = speed_mps / number(truth.get("fps"), "fps", positive=True)
    lane_offset = number(config.get("lane_offset_m"), "lane_offset_m")
    previous = None
    for index, frame in enumerate(frames):
        if not isinstance(frame, dict):
            raise ValueError(f"frame {index} must be an object")
        if frame.get("file") != frame_name(index):
            issues.append(f"Frame {index} has an unexpected PNG filename")
        position = frame.get("car_position_m")
        if not isinstance(position, list) or len(position) != 3:
            raise ValueError(f"frame {index} car_position_m must contain three coordinates")
        position = [number(value, "car_position_m") for value in position]
        if abs(position[0] - lane_offset) > 1e-3:
            issues.append(f"Frame {index}: car_position x != lane_offset_m")
        if previous is not None:
            dx, dy, dz = [value - old for value, old in zip(position, previous)]
            if dy <= 0:
                issues.append(f"Frames {index - 1}->{index}: car must move in +Y (dy > 0)")
            if abs(dy - step) > 1e-3:
                issues.append(
                    f"Frames {index - 1}->{index}: car_position dy "
                    f"{dy:.6f} m != speed_mps/fps {step:.6f} m"
                )
            if abs(dx) >= 1e-3 or abs(dz) >= 1e-3:
                issues.append(f"Frames {index - 1}->{index}: |dx| and |dz| must be < 1e-3 m")
        previous = position


def inspect_pass(dataset_dir, row, manifest=_UNREAD_MANIFEST):
    """Validate one pass folder against its metadata row; return ``(issues, png_count)``.

    ``manifest`` is the already read generation manifest (or ``None``); by default it is
    read from ``dataset_dir`` when needed.
    """
    pass_dir = dataset_dir / row["relative_pass_path"]
    issues = []
    count = frame_count(row["frames_per_pass"])
    expected_files = {frame_name(index) for index in range(count)}
    actual_files = {path.name for path in pass_dir.glob("*.png") if path.is_file()}
    if len(actual_files) != count:
        issues.append(f"PNG frame count {len(actual_files)} != frames_per_pass {count}")
    for name in sorted(expected_files - actual_files):
        issues.append(f"Missing PNG: {name}")
    for name in sorted(actual_files - expected_files):
        issues.append(f"Unexpected PNG: {name}")

    image_size = None
    try:
        truth = read_json(pass_dir / "ground_truth.json")
        if not isinstance(truth, dict):
            raise ValueError("expected a JSON object")
        if manifest is _UNREAD_MANIFEST:
            manifest = read_manifest(dataset_dir)
        config = truth.get("generation_config")
        if not isinstance(config, dict):
            raise ValueError("generation_config must be an object")
        if manifest is not None:
            _check_provenance(truth, config, row, manifest, issues)
        size = number(truth.get("image_size", config.get("image_size")), "image_size", positive=True)
        if not size.is_integer():
            raise ValueError("image_size must be an integer")
        image_size = int(size)
        if "image_size" in config and config["image_size"] != image_size:
            issues.append("ground_truth.json image_size != generation_config image_size")
        for key in OUTPUT_COLUMNS[1:]:
            if key == "model_name":
                matches = truth.get(key) == row[key]
            else:
                matches = number(truth.get(key), key) == float(row[key])
            if not matches:
                issues.append(f"ground_truth.json {key} != metadata.csv {key}")
        visible = truth.get("fully_visible")
        if not isinstance(visible, bool):
            issues.append("ground_truth.json fully_visible must be a boolean")
        elif visible != (row["fully_visible"] == "true"):
            issues.append("ground_truth.json fully_visible != metadata.csv fully_visible")
        _check_motion(truth, config, row, count, issues)
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        issues.append(f"Could not validate ground_truth.json: {exc}")
    for name in sorted(actual_files):
        try:
            validate_png(pass_dir / name, image_size)
        except (OSError, ValueError) as exc:
            issues.append(f"Invalid PNG {name}: {exc}")
    return issues, len(actual_files)
