"""Pass datasets; targets stay in km/h until the training boundary."""

import copy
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

from src.common.files import file_hash, json_sha256, project_path, read_json
from src.dataset.dataset_common import (
    claim_pass_path, frame_count, frame_name, number, read_dataset_csv, relative_pass_path,
)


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


def runtime_versions():
    """Library versions that can change preprocessing results."""
    return {"torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
            "opencv": str(cv2.__version__)}


def make_preprocessing_spec(mode, normalization, frames_per_pass, fps, frame_selection="all"):
    """Describe every preprocessing choice so evaluation can restore it exactly."""
    mean, std = RGB_NORMALIZATION[normalization]
    return {"version": PREPROCESSING_VERSION, "mode": mode,
            "frame_selection": frame_selection, "frames_per_pass": frames_per_pass, "fps": fps,
            "image_size": [256, 256], "color_mode": "RGB", "tensor_layout": "TCHW",
            "rgb": {"normalization": normalization, "scale": 255.0,
                    "mean": list(mean), "std": list(std)},
            "angle": {"scale": 90.0}, "target_normalization": dict(TARGET_NORMALIZATION),
            "flow": {"algorithm": "farneback", "parameters": dict(FARNEBACK), "scale": FLOW_SCALE},
            "versions": runtime_versions()}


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
    if not source.exists():
        source = dataset_dir / "metadata.csv"
        return {"source": source.name, "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    manifest = read_json(source)
    if rows is None:
        names = set(manifest["models"])
    else:
        names = {Path(row["relative_pass_path"]).parts[0] for row in rows}
    # Grid bookkeeping and models outside this split do not change its renders.
    provenance = {"invariant_config": manifest["invariant_config"],
                  "generator_version": manifest["generator_version"],
                  "models": {name: manifest["models"][name] for name in names}}
    return {"source": source.name, "sha256": json_sha256(provenance)}


@lru_cache(maxsize=None)
def _frame_set_sha256(sources):
    """Hash an ordered full pass once while its source-file metadata is unchanged.

    ``sources`` holds ``(path, size, mtime_ns, ctime_ns)``; only the stat values make
    the cache key change when a file is replaced.
    """
    digest = hashlib.sha256()
    for path, *_ in sources:
        digest.update(path.name.encode("utf-8") + b"\0" + file_hash(path).digest())
    return digest.hexdigest()


def pass_frame_sha256(pass_dir, count):
    """Content hash of a pass's ``count`` frame PNGs in order."""
    sources = []
    for index in range(count):
        path = pass_dir / frame_name(index)
        stat = path.stat()
        sources.append((path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return _frame_set_sha256(tuple(sources))


def _sample_identity(dataset_dir, row):
    """Identity of one pass: metadata, frame bytes and ground-truth content."""
    path = relative_pass_path(dataset_dir, row["relative_pass_path"])
    count = frame_count(row["frames_per_pass"])
    try:
        truth_bytes = (dataset_dir / path / "ground_truth.json").read_bytes()
    except FileNotFoundError:
        truth_bytes = None
    truth = json.loads(truth_bytes) if truth_bytes is not None else {}
    frames = truth.get("frames") or []
    sample = {"relative_pass_path": path}
    # Canonical floats keep split CSV formatting independent of identity.
    for key in ("speed_kmh", "camera_angle_deg", "fps"):
        sample[key] = number(row[key], key, positive=True).hex()
    sample.update({
        "frames_per_pass": count,
        "frames_sha256": pass_frame_sha256(dataset_dir / path, count),
        "passage_phase": truth.get("passage_phase"),
        "first_frame_position_m": frames[0].get("car_position_m") if frames else None,
        "ground_truth_sha256": hashlib.sha256(truth_bytes).hexdigest() if truth_bytes is not None else None,
    })
    return sample


def sample_fingerprint(rows, dataset_dir, identity=None):
    """Bind a sample set to dataset provenance, metadata, and per-pass content.

    Frame selection deliberately stays outside this identity so the single-frame
    controls and temporal models can be compared on the same rendered passes.
    """
    dataset_dir = project_path(dataset_dir)
    rows = list(rows)
    if identity is None:
        identity = dataset_identity(dataset_dir, rows)
    samples = [_sample_identity(dataset_dir, row) for row in rows]
    payload = {"version": SAMPLE_FINGERPRINT_VERSION, "dataset_identity": identity,
               "samples": sorted(samples, key=lambda sample: sample["relative_pass_path"])}
    return json_sha256(payload)


def normalize_target(value, center=TARGET_NORMALIZATION["center"], scale=TARGET_NORMALIZATION["scale"]):
    return (value - center) / scale


def inverse_target(value, center=TARGET_NORMALIZATION["center"], scale=TARGET_NORMALIZATION["scale"]):
    return value * scale + center


def compute_flow(images, parameters=None):
    """Farneback flow between consecutive RGB images, shape ``[T-1, 2, H, W]`` in pixels."""
    if parameters is None:
        parameters = FARNEBACK
    gray = [cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) for image in images]
    flows = []
    for first, second in zip(gray, gray[1:]):
        flow = cv2.calcOpticalFlowFarneback(first, second, None, **parameters)
        flows.append(flow.transpose(2, 0, 1))
    return np.stack(flows).astype(np.float32)


def _shared_timing(row, key, expected, parse):
    """Parse ``row[key]`` (or fall back to ``expected``); it must equal ``expected`` when set."""
    value = row.get(key) or expected
    if value is None:
        raise ValueError(f"Split CSV or config must provide {key}")
    parsed = parse(value)
    if expected is not None and parsed != expected:
        raise ValueError(f"Split {key}={parsed} differs from expected {expected}")
    return parsed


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
        self.cache_dir = project_path(cache_dir) if cache_dir else self.dataset_dir / "_flow_cache"
        if self.cache_dir == self.dataset_dir:
            raise ValueError("Flow cache must be separate from pass folders.")
        required = {"relative_pass_path", "model_name", "speed_kmh", "camera_angle_deg"}
        # The message lists every required column (no "{missing}" placeholder).
        self.rows = read_dataset_csv(project_path(split_csv), required,
                                     f"Split CSV needs columns: {sorted(required)}")
        if not self.rows:
            raise ValueError(f"Empty split: {split_csv}")
        self.fps, self.frames_per_pass = self._parse_rows(expected_fps, expected_frames)
        if preprocessing_spec is not None:
            self.preprocessing_spec = copy.deepcopy(preprocessing_spec)
        else:
            self.preprocessing_spec = make_preprocessing_spec(
                mode, normalization, self.frames_per_pass, self.fps, frame_selection)
        validate_preprocessing_spec(self.preprocessing_spec)
        self.image_size = tuple(self.preprocessing_spec["image_size"])
        self.flow_parameters = self.preprocessing_spec["flow"]["parameters"]

    def _parse_rows(self, fps, frames_per_pass):
        """Validate and convert every split row in place; return the shared fps and frame count.

        ``fps``/``frames_per_pass`` are the expected values (or ``None``); otherwise the
        first row fixes them and every later row must agree.
        """
        seen = set()
        for row in self.rows:
            row["relative_pass_path"] = claim_pass_path(
                self.dataset_dir, row, seen, "Duplicate pass in split")
            if self.cache_dir.is_relative_to(self.dataset_dir / row["model_name"]):
                raise ValueError("Flow cache must be separate from source model/pass folders.")
            for key in ("speed_kmh", "camera_angle_deg"):
                row[key] = number(row[key], key, positive=True)
            if row["camera_angle_deg"] > 90:
                raise ValueError("camera_angle_deg must be <= 90")
            row["fps"] = _shared_timing(row, "fps", fps, lambda value: number(value, "fps", positive=True))
            row["frames_per_pass"] = _shared_timing(row, "frames_per_pass", frames_per_pass, frame_count)
            fps, frames_per_pass = row["fps"], row["frames_per_pass"]
        return fps, frames_per_pass

    def __len__(self):
        return len(self.rows)

    def frame_paths(self, row):
        # For an even sequence, "middle" is the later of the two central frames.
        selected = {"first": 0, "middle": self.frames_per_pass // 2, "last": self.frames_per_pass - 1}
        indices = range(self.frames_per_pass) if self.frame_selection == "all" else [selected[self.frame_selection]]
        return [self.dataset_dir / row["relative_pass_path"] / frame_name(index) for index in indices]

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
        """Cached flow in pixels; an unreadable or mismatching cache file is recomputed."""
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

    def load_rgb(self, paths):
        """Scaled, optionally jittered and normalized RGB frames, shape ``[T, 3, H, W]``."""
        rgb = self.preprocessing_spec["rgb"]
        frames = torch.from_numpy(np.stack(self.read_images(paths))).permute(0, 3, 1, 2).float() / rgb["scale"]
        if self.augment:
            # One brightness/contrast pair for the whole sequence preserves motion cues.
            brightness, contrast = torch.empty(2).uniform_(0.9, 1.1)
            frames = ((frames - 0.5) * contrast + 0.5).mul(brightness).clamp(0, 1)
        mean = torch.tensor(rgb["mean"])[None, :, None, None]
        std = torch.tensor(rgb["std"])[None, :, None, None]
        return (frames - mean) / std

    def __getitem__(self, index):
        row = self.rows[index]
        paths = self.frame_paths(row)
        if self.mode == "flow":
            frames = torch.from_numpy(self.load_flow(row, paths)) / self.preprocessing_spec["flow"]["scale"]
        else:
            frames = self.load_rgb(paths)
        angle = row["camera_angle_deg"] / self.preprocessing_spec["angle"]["scale"]
        return {"frames": frames.contiguous(),
                "angle": torch.tensor([angle], dtype=torch.float32),
                "target": torch.tensor(row["speed_kmh"], dtype=torch.float32),
                "meta": {key: row[key] for key in
                         ("relative_pass_path", "model_name", "speed_kmh", "camera_angle_deg")}}
