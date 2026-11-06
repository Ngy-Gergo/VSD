"""Pass datasets; targets stay in km/h until the training boundary."""

import copy
import csv
import hashlib
import json
import os
import uuid
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision
from PIL import Image
from torch.utils.data import Dataset

from src.dataset_tools.dataset_common import frame_count, number, project_path, relative_pass_path


TARGET_NORMALIZATION = {"center": 80.0, "scale": 50.0}
RGB_NORMALIZATION = {
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    "kinetics": ((0.43216, 0.394666, 0.37645), (0.22803, 0.22145, 0.216989)),
}
FLOW_SCALE = 20.0  # Pixels per frame; never normalize each pass independently.
FARNEBACK = dict(pyr_scale=0.5, levels=3, winsize=15, iterations=3,
                 poly_n=5, poly_sigma=1.2, flags=0)
PREPROCESSING_VERSION = 1
SAMPLE_FINGERPRINT_VERSION = 4


def make_preprocessing_spec(mode, normalization, frames_per_pass, fps, frame_selection="all"):
    mean, std = RGB_NORMALIZATION[normalization]
    return {"version": PREPROCESSING_VERSION, "mode": mode,
            "frame_selection": frame_selection, "frames_per_pass": frames_per_pass, "fps": fps,
            "image_size": [256, 256], "color_mode": "RGB", "tensor_layout": "TCHW",
            "rgb": {"normalization": normalization, "scale": 255.0,
                    "mean": list(mean), "std": list(std)},
            "angle": {"scale": 90.0}, "target_normalization": dict(TARGET_NORMALIZATION),
            "flow": {"algorithm": "farneback", "parameters": dict(FARNEBACK), "scale": FLOW_SCALE},
            "versions": {"torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
                         "opencv": str(cv2.__version__)}}


def validate_preprocessing_spec(spec):
    """Reject unknown schemas rather than silently substitute current defaults."""
    if spec.get("version") != PREPROCESSING_VERSION:
        raise ValueError(f"Unsupported preprocessing version: {spec.get('version')}")
    if spec["mode"] not in ("rgb", "flow") or spec["frame_selection"] not in ("all", "first", "middle", "last"):
        raise ValueError("Unsupported preprocessing mode/frame selection")
    if spec["color_mode"] != "RGB" or spec["tensor_layout"] != "TCHW":
        raise ValueError("Unsupported color mode/tensor layout")
    if spec["flow"]["algorithm"] != "farneback":
        raise ValueError("Unsupported flow algorithm")
    if len(spec["image_size"]) != 2 or any(frame_count(v) != v for v in spec["image_size"]):
        raise ValueError("image_size must contain two positive integers")
    frame_count(spec["frames_per_pass"])
    number(spec["fps"], "fps", positive=True)
    for name, value in (("RGB scale", spec["rgb"]["scale"]),
                        ("angle scale", spec["angle"]["scale"]),
                        ("target scale", spec["target_normalization"]["scale"]),
                        ("flow scale", spec["flow"]["scale"])):
        number(value, name, positive=True)
    number(spec["target_normalization"]["center"], "target center")
    if len(spec["rgb"]["mean"]) != 3 or len(spec["rgb"]["std"]) != 3:
        raise ValueError("RGB mean/std must contain three channels")
    for value in spec["rgb"]["mean"]:
        number(value, "RGB mean")
    for value in spec["rgb"]["std"]:
        number(value, "RGB std", positive=True)
    if spec["mode"] == "flow" and (spec["frames_per_pass"] < 2 or spec["frame_selection"] != "all"):
        raise ValueError("Flow needs at least two frames and frame_selection=all")
    # Reading these is intentional: a versioned spec must include algorithm and runtime provenance.
    if set(spec["flow"]["parameters"]) != set(FARNEBACK):
        raise ValueError("Incomplete Farneback parameters")
    for key in ("torch", "torchvision", "opencv"):
        if not isinstance(spec["versions"][key], str):
            raise ValueError(f"Missing preprocessing runtime version: {key}")


def dataset_identity(dataset_dir, rows=None):
    """Identify split render provenance; older datasets fall back to metadata bytes."""
    dataset_dir = project_path(dataset_dir)
    source = dataset_dir / "generation_manifest.json"
    if source.exists():
        manifest = json.loads(source.read_text(encoding="utf-8"))
        names = (set(manifest["models"]) if rows is None else
                 {Path(row["relative_pass_path"]).parts[0] for row in rows})
        # Grid bookkeeping and models outside this split do not change its renders.
        provenance = {"invariant_config": manifest["invariant_config"],
                      "generator_version": manifest["generator_version"],
                      "models": {name: manifest["models"][name] for name in names}}
        content = json.dumps(provenance, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode("utf-8")
    else:
        source = dataset_dir / "metadata.csv"
        content = source.read_bytes()
    return {"source": source.name, "sha256": hashlib.sha256(content).hexdigest()}


@lru_cache(maxsize=None)
def _frame_set_sha256(sources):
    """Hash an ordered full pass once while its source-file metadata is unchanged."""
    digest = hashlib.sha256()
    for path, *_ in sources:
        frame_digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                frame_digest.update(chunk)
        digest.update(path.name.encode("utf-8") + b"\0" + frame_digest.digest())
    return digest.hexdigest()


def pass_frame_sha256(pass_dir, count):
    sources = []
    for index in range(count):
        path = pass_dir / f"frame_{index:04d}.png"
        stat = path.stat()
        sources.append((path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return _frame_set_sha256(tuple(sources))


def sample_fingerprint(rows, dataset_dir, identity=None):
    """Bind a sample set to dataset provenance, metadata, and per-pass content.

    Frame selection deliberately stays outside this identity so the single-frame
    controls and temporal models can be compared on the same rendered passes.
    """
    dataset_dir = project_path(dataset_dir)
    rows = list(rows)
    identity = dataset_identity(dataset_dir, rows) if identity is None else identity
    samples = []
    for row in rows:
        path = relative_pass_path(dataset_dir, row["relative_pass_path"])
        count = frame_count(row["frames_per_pass"])
        truth_path = dataset_dir / path / "ground_truth.json"
        try:
            content = truth_path.read_bytes()
        except FileNotFoundError:
            content = None
        truth = json.loads(content) if content is not None else {}
        frames = truth.get("frames") or []
        samples.append({
            "relative_pass_path": path,
            # Canonical floats keep split CSV formatting independent of identity.
            **{key: number(row[key], key, positive=True).hex()
               for key in ("speed_kmh", "camera_angle_deg", "fps")},
            "frames_per_pass": count,
            "frames_sha256": pass_frame_sha256(dataset_dir / path, count),
            "passage_phase": truth.get("passage_phase"),
            "first_frame_position_m": frames[0].get("car_position_m") if frames else None,
            "ground_truth_sha256": hashlib.sha256(content).hexdigest() if content is not None else None,
        })
    payload = {"version": SAMPLE_FINGERPRINT_VERSION, "dataset_identity": identity,
               "samples": sorted(samples, key=lambda sample: sample["relative_pass_path"])}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def normalize_target(value, center=TARGET_NORMALIZATION["center"], scale=TARGET_NORMALIZATION["scale"]):
    return (value - center) / scale


def inverse_target(value, center=TARGET_NORMALIZATION["center"], scale=TARGET_NORMALIZATION["scale"]):
    return value * scale + center


def compute_flow(images, parameters=None):
    gray = [cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) for image in images]
    return np.stack([
        cv2.calcOpticalFlowFarneback(first, second, None,
                                   **(FARNEBACK if parameters is None else parameters))
        .transpose(2, 0, 1)
        for first, second in zip(gray, gray[1:])
    ]).astype(np.float32)


class SpeedDataset(Dataset):
    """Return normalized frames/angle, a raw km/h target, and pass metadata.

    RGB jitter shares brightness/contrast across the entire sequence. Flow is
    cached in pixels with source-file and algorithm fingerprints for invalidation.
    """

    def __init__(self, split_csv, dataset_dir, mode="rgb", augment=False,
                 normalization="imagenet", cache_dir=None, frame_selection="all",
                 fps=None, frames_per_pass=None, preprocessing_spec=None):
        if preprocessing_spec is not None:
            validate_preprocessing_spec(preprocessing_spec)
            mode = preprocessing_spec["mode"]
            normalization = preprocessing_spec["rgb"]["normalization"]
            frame_selection = preprocessing_spec["frame_selection"]
            fps = preprocessing_spec["fps"]
            frames_per_pass = preprocessing_spec["frames_per_pass"]
        if mode not in ("rgb", "flow"):
            raise ValueError(f"Unsupported dataset mode: {mode}")
        if preprocessing_spec is None and normalization not in RGB_NORMALIZATION:
            raise ValueError(f"Unsupported normalization: {normalization}")
        self.dataset_dir = project_path(dataset_dir)
        self.mode = mode
        self.augment = augment
        self.normalization = normalization
        self.frame_selection = frame_selection
        if frame_selection not in ("all", "first", "middle", "last"):
            raise ValueError(f"Unsupported frame selection: {frame_selection}")
        expected_fps = number(fps, "fps", positive=True) if fps is not None else None
        expected_frames = frame_count(frames_per_pass) if frames_per_pass is not None else None
        self.cache_dir = (project_path(cache_dir) if cache_dir else
                          self.dataset_dir / "_flow_cache")
        if self.cache_dir == self.dataset_dir:
            raise ValueError("Flow cache must be separate from pass folders.")
        with project_path(split_csv).open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            required = {"relative_pass_path", "model_name", "speed_kmh", "camera_angle_deg"}
            if not required <= set(reader.fieldnames or []):
                raise ValueError(f"Split CSV needs columns: {sorted(required)}")
            self.rows = list(reader)
        if not self.rows:
            raise ValueError(f"Empty split: {split_csv}")
        seen = set()
        for row in self.rows:
            path = relative_pass_path(self.dataset_dir, row["relative_pass_path"])
            if path in seen:
                raise ValueError(f"Duplicate pass in split: {path}")
            seen.add(path)
            row["relative_pass_path"] = path
            if Path(path).parts[0] != row["model_name"]:
                raise ValueError(f"Model/path mismatch: {path}")
            model_dir = self.dataset_dir / row["model_name"]
            if self.cache_dir.is_relative_to(model_dir):
                raise ValueError("Flow cache must be separate from source model/pass folders.")
            for key in ("speed_kmh", "camera_angle_deg"):
                row[key] = number(row[key], key, positive=True)
            if row["camera_angle_deg"] > 90:
                raise ValueError("camera_angle_deg must be <= 90")
            for key, expected, parse in (("fps", expected_fps, lambda v: number(v, "fps", positive=True)),
                                         ("frames_per_pass", expected_frames, frame_count)):
                value = row.get(key) or expected
                if value is None:
                    raise ValueError(f"Split CSV or config must provide {key}")
                row[key] = parse(value)
                if expected is not None and row[key] != expected:
                    raise ValueError(f"Split {key}={row[key]} differs from expected {expected}")
            if row is self.rows[0]:
                expected_fps, expected_frames = row["fps"], row["frames_per_pass"]
        self.fps, self.frames_per_pass = expected_fps, expected_frames
        self.preprocessing_spec = copy.deepcopy(preprocessing_spec) if preprocessing_spec is not None else (
            make_preprocessing_spec(mode, normalization, self.frames_per_pass, self.fps, frame_selection))
        validate_preprocessing_spec(self.preprocessing_spec)
        self.image_size = tuple(self.preprocessing_spec["image_size"])
        self.flow_parameters = self.preprocessing_spec["flow"]["parameters"]

    def __len__(self):
        return len(self.rows)

    def frame_paths(self, row):
        # For an even sequence, use the later of the two central frames.
        selected = {"first": 0, "middle": self.frames_per_pass // 2, "last": self.frames_per_pass - 1}
        indices = range(self.frames_per_pass) if self.frame_selection == "all" else [selected[self.frame_selection]]
        return [self.dataset_dir / row["relative_pass_path"] / f"frame_{i:04d}.png"
                for i in indices]

    def read_images(self, paths):
        images = []
        for path in paths:
            with Image.open(path) as image:
                if image.size != self.image_size or image.mode != "RGB":
                    raise ValueError(f"Expected {self.image_size} RGB PNG: {path}")
                images.append(np.array(image))
        return images

    def flow_cache_path(self, row, paths):
        # Size+mtime is a fast invalidation key, not a content hash. Touch/rebuild the
        # cache if source bytes are replaced while preserving both size and mtime.
        signature = {"algorithm": self.flow_parameters, "opencv": cv2.__version__, "version": 1,
                     "image_size": self.image_size,
                     "dataset_dir": str(self.dataset_dir),
                     "sources": [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in paths]}
        digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:20]
        return self.cache_dir / row["relative_pass_path"] / f"flow_{digest}.npy"

    def load_flow(self, row, paths):
        cache = self.flow_cache_path(row, paths)
        if cache.is_file():
            try:
                flow = np.load(cache, allow_pickle=False)
                width, height = self.image_size
                if (flow.shape == (self.frames_per_pass - 1, 2, height, width)
                        and flow.dtype == np.float32 and np.isfinite(flow).all()):
                    return flow
            except (OSError, ValueError, EOFError):
                pass
        flow = compute_flow(self.read_images(paths), self.flow_parameters)
        cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache.with_name(f".{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("wb") as stream:
                np.save(stream, flow, allow_pickle=False)
            os.replace(temporary, cache)
        finally:
            temporary.unlink(missing_ok=True)
        return flow

    def __getitem__(self, index):
        row = self.rows[index]
        paths = self.frame_paths(row)
        if self.mode == "flow":
            frames = torch.from_numpy(self.load_flow(row, paths)) / self.preprocessing_spec["flow"]["scale"]
        else:
            rgb = self.preprocessing_spec["rgb"]
            frames = torch.from_numpy(np.stack(self.read_images(paths))).permute(0, 3, 1, 2).float() / rgb["scale"]
            if self.augment:
                brightness, contrast = torch.empty(2).uniform_(0.9, 1.1)
                frames = ((frames - 0.5) * contrast + 0.5).mul(brightness).clamp(0, 1)
            mean, std = rgb["mean"], rgb["std"]
            frames = (frames - torch.tensor(mean)[None, :, None, None]) / torch.tensor(std)[None, :, None, None]
        return {"frames": frames.contiguous(),
                "angle": torch.tensor([row["camera_angle_deg"] / self.preprocessing_spec["angle"]["scale"]],
                                      dtype=torch.float32),
                "target": torch.tensor(row["speed_kmh"], dtype=torch.float32),
                "meta": {key: row[key] for key in
                         ("relative_pass_path", "model_name", "speed_kmh", "camera_angle_deg")}}
