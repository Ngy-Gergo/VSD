import csv
import json
import math
import struct
import zlib
from pathlib import Path, PureWindowsPath


PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Keep in sync with generation/model_utils.py, which imports Blender's bpy.
SUPPORTED_EXTENSIONS = (".glb", ".gltf", ".fbx", ".obj")
OUTPUT_COLUMNS = (
    "relative_pass_path", "model_name", "speed_kmh", "camera_angle_deg",
    "camera_height_m", "fps", "frames_per_pass",
)
_UNREAD_MANIFEST = object()


def project_path(path):
    return (PROJECT_ROOT / path).resolve()


def relative_pass_path(dataset_dir, value):
    path = Path(value.replace("\\", "/"))
    if (not value or path.is_absolute() or PureWindowsPath(value).drive
            or ".." in path.parts or len(path.parts) != 2):
        raise ValueError(f"Invalid relative_pass_path: {value!r}")
    if not (dataset_dir / path).resolve().is_relative_to(dataset_dir.resolve()):
        raise ValueError(f"Pass path escapes dataset directory: {value!r}")
    return path.as_posix()


def number(value, name, positive=False):
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0):
        raise ValueError(f"Invalid {name}: {value!r}")
    return result


def frame_count(value):
    result = number(value, "frames_per_pass", positive=True)
    if not result.is_integer():
        raise ValueError(f"Invalid frames_per_pass: {value!r}")
    return int(result)


def read_metadata(dataset_dir):
    with (dataset_dir / "metadata.csv").open(
        "r", newline="", encoding="utf-8-sig"
    ) as csv_file:
        reader = csv.DictReader(csv_file)
        missing = set((*OUTPUT_COLUMNS, "fully_visible")) - set(reader.fieldnames or [])
        if missing:
            raise ValueError("metadata.csv is missing columns: " + ", ".join(sorted(missing)))
        rows = list(reader)

    seen = set()
    for row_number, row in enumerate(rows, start=2):
        try:
            if None in row:
                raise ValueError("too many CSV fields")
            for key in (*OUTPUT_COLUMNS, "fully_visible"):
                row[key] = (row.get(key) or "").strip()
            path = relative_pass_path(dataset_dir, row["relative_pass_path"])
            if path in seen:
                raise ValueError(f"Duplicate pass: {path}")
            seen.add(path)
            row["relative_pass_path"] = path
            if Path(path).parts[0] != row["model_name"]:
                raise ValueError(f"Model/path mismatch: {path}")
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
    try:
        with (dataset_dir / "generation_manifest.json").open("r", encoding="utf-8") as json_file:
            manifest = json.load(json_file)
    except FileNotFoundError:
        if require_manifest:
            raise ValueError("Missing generation_manifest.json (--require-manifest).")
        return None
    if not isinstance(manifest, dict):
        raise ValueError("generation_manifest.json must be an object")
    version = manifest.get("generator_version")
    if type(version) is not int or version < 1:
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
        version = normalization.get("normalizer_version")
        if type(version) is not int or version < 1:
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
    # Legacy normalization records can also contain verification metrics.
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(
            key in actual and manifest_fields_match(actual[key], value)
            for key, value in expected.items()
        )
    return actual == expected


def validate_png(path, image_size):
    with path.open("rb") as png_file:
        if png_file.read(8) != b"\x89PNG\r\n\x1a\n":
            raise ValueError("invalid PNG signature")
        first_chunk = True
        has_data = False
        decompressor = zlib.decompressobj()
        decoded_size = 0
        while True:
            header = png_file.read(8)
            if len(header) != 8:
                raise ValueError("truncated PNG (missing chunk or IEND)")
            length, kind = struct.unpack(">I4s", header)
            data = b""
            checksum_value = zlib.crc32(kind)
            remaining = length
            while remaining:
                block = png_file.read(min(remaining, 65536))
                if not block:
                    raise ValueError("truncated PNG chunk")
                remaining -= len(block)
                checksum_value = zlib.crc32(block, checksum_value)
                if kind == b"IHDR" and length == 13:
                    data += block
                elif kind == b"IDAT" and not first_chunk:
                    # Consecutive IDAT payloads form one zlib stream. Bound both
                    # input and output buffers instead of retaining the image.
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
                            break
            checksum = png_file.read(4)
            if len(checksum) != 4:
                raise ValueError("truncated PNG chunk")
            if checksum_value != struct.unpack(">I", checksum)[0]:
                raise ValueError("invalid PNG chunk checksum")
            if first_chunk:
                if kind != b"IHDR" or length != 13:
                    raise ValueError("PNG must start with a 13-byte IHDR")
                width, height, depth, color, compression, filtering, interlace = struct.unpack(
                    ">IIBBBBB", data
                )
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
                expected_size = height * row_size
                first_chunk = False
            elif kind == b"IHDR":
                raise ValueError("duplicate PNG IHDR")
            if kind == b"IDAT" and length:
                has_data = True
            if kind == b"IEND":
                if length != 0 or not has_data:
                    raise ValueError("invalid PNG IEND or missing image data")
                if not decompressor.eof:
                    raise ValueError("incomplete PNG zlib stream")
                if decoded_size != expected_size:
                    raise ValueError("invalid PNG decompressed size")
                if png_file.read(1):
                    raise ValueError("unexpected data after PNG IEND")
                return


def inspect_pass(dataset_dir, row, manifest=_UNREAD_MANIFEST):
    pass_dir = dataset_dir / row["relative_pass_path"]
    issues = []
    count = frame_count(row["frames_per_pass"])
    expected_files = {f"frame_{index:04d}.png" for index in range(count)}
    actual_files = {path.name for path in pass_dir.glob("*.png") if path.is_file()}
    if len(actual_files) != count:
        issues.append(f"PNG frame count {len(actual_files)} != frames_per_pass {count}")
    for name in sorted(expected_files - actual_files):
        issues.append(f"Missing PNG: {name}")
    for name in sorted(actual_files - expected_files):
        issues.append(f"Unexpected PNG: {name}")

    image_size = None
    try:
        with (pass_dir / "ground_truth.json").open("r", encoding="utf-8") as json_file:
            truth = json.load(json_file)
        if not isinstance(truth, dict):
            raise ValueError("expected a JSON object")
        if manifest is _UNREAD_MANIFEST:
            manifest = read_manifest(dataset_dir)
        config = truth.get("generation_config")
        if not isinstance(config, dict):
            raise ValueError("generation_config must be an object")
        if manifest is not None:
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
            invariant = {key: value for key, value in config.items()
                         if key not in ("speeds_kmh", "angles_deg")}
            if invariant != manifest["invariant_config"]:
                issues.append("ground_truth.json invariant config != generation_manifest.json")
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
            if frame.get("file") != f"frame_{index:04d}.png":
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
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        issues.append(f"Could not validate ground_truth.json: {exc}")
    for name in sorted(actual_files):
        try:
            validate_png(pass_dir / name, image_size)
        except (OSError, ValueError) as exc:
            issues.append(f"Invalid PNG {name}: {exc}")
    return issues, len(actual_files)
