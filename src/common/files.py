"""Small file helpers shared by every pipeline step.

Standard library only: Blender's bundled Python imports this module too.
"""

import csv
import hashlib
import json
import os
import stat
import uuid
from contextlib import contextmanager
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def project_path(path, root=None):
    """Resolve a path relative to the project root (or ``root``); absolute paths are kept."""
    return ((PROJECT_ROOT if root is None else Path(root)) / path).resolve()


def file_hash(path):
    """Return a ``hashlib.sha256`` object fed with a file's bytes (1 MiB chunks).

    Use this when the raw ``.digest()`` bytes are needed or the hash is combined
    further; ``file_sha256`` returns the finished hex string.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest


def file_sha256(path):
    """Return a file's SHA-256 as a 64-character hex string."""
    return file_hash(path).hexdigest()


def json_sha256(data):
    """Return the hex SHA-256 of compact, key-sorted, strict (no NaN) JSON."""
    text = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_json(path, encoding="utf-8"):
    """Read one JSON document from a file."""
    return json.loads(Path(path).read_text(encoding=encoding))


def save_json(path, data):
    """Write indented strict JSON (no NaN/Infinity) with a trailing newline."""
    with Path(path).open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read_csv_rows(path, encoding="utf-8"):
    """Read a CSV file with a header row into a list of dicts."""
    with Path(path).open(newline="", encoding=encoding) as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fieldnames):
    """Write dict rows under a header row."""
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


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
