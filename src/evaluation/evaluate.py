"""Evaluate a saved run with speed errors in km/h."""

import argparse
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from src.common.files import file_sha256, project_path, save_json, write_csv
from src.training.speed_dataset import (
    SAMPLE_FINGERPRINT_VERSION, dataset_identity, inverse_target, runtime_versions, sample_fingerprint,
    validate_preprocessing_spec,
)
from src.training.model import build_model
from src.training.train import build_loader, dataset_split_membership, resolve_device


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate a speed-regression run.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-dir", type=Path)
    source.add_argument("--checkpoint", type=Path)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--splits-dir", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--static-input", action="store_true",
                        help="remove motion: repeat the middle RGB frame or feed zero optical flow")
    args = parser.parse_args(argv)
    if args.num_workers < 0 or (args.batch_size is not None and args.batch_size < 1):
        parser.error("batch-size must be positive and num-workers nonnegative")
    return args


def load_model(checkpoint_path, device):
    """Rebuild the checkpoint's model in eval mode; return ``(model, checkpoint)``."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if "preprocessing_spec" not in checkpoint:
        raise ValueError("Checkpoint has no versioned preprocessing spec; retrain it with the current training code.")
    spec = checkpoint["preprocessing_spec"]
    validate_preprocessing_spec(spec)
    model = build_model(checkpoint["model_name"], pretrained=False, frames_per_pass=spec["frames_per_pass"])
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), checkpoint


def regression_metrics(targets, predictions):
    """MAE, RMSE, MAPE (over nonzero targets), R2 and max error in km/h."""
    targets = np.asarray(targets, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    if targets.ndim != 1 or targets.shape != predictions.shape or not targets.size:
        raise ValueError("Expected matching nonempty vectors of targets and predictions")
    if not np.isfinite(targets).all() or not np.isfinite(predictions).all():
        raise ValueError("Evaluation values must be finite")
    error = predictions - targets
    absolute = np.abs(error)
    variance = np.square(targets - targets.mean()).sum()
    nonzero = targets != 0
    mape = float((np.abs(error[nonzero] / targets[nonzero])).mean() * 100) if nonzero.any() else None
    return {"count": int(targets.size),
            "mae_kmh": float(absolute.mean()),
            "rmse_kmh": float(np.sqrt(np.square(error).mean())),
            "mape_percent": mape,
            "mape_count": int(nonzero.sum()),
            "r2": float(1 - np.square(error).sum() / variance) if variance > 0 else None,
            "max_error_kmh": float(absolute.max())}


def grouped_mae(predictions, key):
    """MAE per value of ``key``; numeric labels use ``:g`` and are ordered numerically."""
    groups = defaultdict(list)
    for row in predictions:
        value = row[key]
        label = f"{value:g}" if isinstance(value, (int, float)) else value
        groups[label].append(abs(row["error_kmh"]))
    numeric = key in ("speed_kmh", "camera_angle_deg")
    ordered = sorted(groups.items(), key=lambda item: float(item[0]) if numeric else item[0])
    return {label: float(np.mean(values)) for label, values in ordered}


def static_frames(frames, mode):
    """Remove motion from a B x T x C x H x W batch: zero flow, or the middle RGB frame repeated."""
    if mode == "flow":
        return torch.zeros_like(frames)
    if mode != "rgb":
        raise ValueError(f"Unsupported static input mode: {mode}")
    middle = frames.shape[1] // 2  # Later central frame for even counts, as in the dataset.
    return frames[:, middle:middle + 1].expand_as(frames).contiguous()


def evaluate(model, dataloader, device, target_normalization, train_mean_speed_kmh, amp=False,
             static_input=None):
    """Predict every sample; return ``(metrics, prediction rows)``.

    static_input: None for the real input, or the preprocessing mode ("rgb"/"flow") to remove motion.
    """
    predictions = []
    with torch.inference_mode():
        for batch in dataloader:
            frames = static_frames(batch["frames"], static_input) if static_input else batch["frames"]
            with torch.autocast(device_type=device.type, enabled=amp):
                output = model(frames.to(device), batch["angle"].to(device))
            speeds = inverse_target(output.float(), **target_normalization).cpu().tolist()
            meta = batch["meta"]
            for index, predicted in enumerate(speeds):
                speed = float(meta["speed_kmh"][index])
                predictions.append({"relative_pass_path": meta["relative_pass_path"][index],
                                    "model_name": meta["model_name"][index],
                                    "camera_angle_deg": float(meta["camera_angle_deg"][index]),
                                    "speed_kmh": speed, "predicted_kmh": predicted,
                                    "error_kmh": predicted - speed,
                                    "mean_baseline_kmh": train_mean_speed_kmh,
                                    "mean_baseline_error_kmh": train_mean_speed_kmh - speed})
    metrics = regression_metrics([row["speed_kmh"] for row in predictions],
                                 [row["predicted_kmh"] for row in predictions])
    baseline_errors = [abs(row["mean_baseline_error_kmh"]) for row in predictions]
    metrics.update(mae_per_camera_angle=grouped_mae(predictions, "camera_angle_deg"),
                   mae_per_speed=grouped_mae(predictions, "speed_kmh"),
                   mae_per_model_name=grouped_mae(predictions, "model_name"),
                   train_mean_speed_kmh=train_mean_speed_kmh,
                   mean_baseline_mae_kmh=float(np.mean(baseline_errors)))
    return metrics, predictions


def evaluation_suffix(split, checkpoint_path, static_input=False):
    """Output suffix: ``<split>[_<checkpoint stem>][_static]`` (no stem for best_model.pt)."""
    suffix = split if checkpoint_path.name == "best_model.pt" else f"{split}_{checkpoint_path.stem}"
    return f"{suffix}_static" if static_input else suffix


def validate_evaluation_split(dataset, split, checkpoint):
    """Reject an evaluation split that shares cars with the checkpoint's original splits."""
    membership = checkpoint.get("split_membership")
    if not membership or not {"train", "val"} <= membership.keys():
        raise ValueError("Checkpoint has no original split membership; retrain it with the current training code.")
    current = dataset_split_membership(dataset)
    # An explicit training-set evaluation is allowed only for the original membership.
    if split == "train" and all(current[key] == membership["train"][key]
                                for key in ("model_names", "pass_list_sha256")):
        return
    for original in (("train", "val") if split == "test" else ("train",)):
        saved = membership[original]
        overlap = set(current["model_names"]) & set(saved["model_names"])
        directories = set(current["model_dirs"]) & set(saved["model_dirs"])
        if overlap or directories:
            raise ValueError(f"Evaluation {split} overlaps checkpoint {original} cars: "
                             f"{sorted(overlap or directories)}")


def main(argv=None):
    args = parse_args(argv)
    if args.checkpoint:
        checkpoint_path = project_path(args.checkpoint)
    else:
        checkpoint_path = project_path(args.run_dir) / "best_model.pt"
    device = resolve_device(args.device)
    model, checkpoint = load_model(checkpoint_path, device)
    config = checkpoint["training_config"]
    spec = checkpoint["preprocessing_spec"]
    if args.static_input and spec["frame_selection"] != "all":
        raise ValueError(f"--static-input needs a multi-frame model; frame_selection={spec['frame_selection']} "
                         "has no motion to remove")
    static_input = spec["mode"] if args.static_input else None
    versions = runtime_versions()
    if versions != spec["versions"]:
        warnings.warn(f"Evaluation runtime versions differ from checkpoint: saved={spec['versions']}, current={versions}")
    amp = (config.get("amp", False) if args.amp is None else args.amp) and device.type == "cuda"
    dataset_dir = project_path(args.dataset_dir or config["dataset_dir"])
    splits_dir = project_path(args.splits_dir or config["splits_dir"])
    split_csv = splits_dir / f"{args.split}.csv"
    loader = build_loader(dataset_dir, split_csv, checkpoint["model_name"],
                          args.batch_size or config["batch_size"], args.num_workers,
                          cache_dir=args.cache_dir or config.get("cache_dir"), pin_memory=device.type == "cuda",
                          preprocessing_spec=spec)
    validate_evaluation_split(loader.dataset, args.split, checkpoint)
    identity = dataset_identity(dataset_dir, loader.dataset.rows)
    fingerprint = sample_fingerprint(loader.dataset.rows, dataset_dir, identity)
    metrics, predictions = evaluate(model, loader, device, spec["target_normalization"],
                                    checkpoint["train_mean_speed_kmh"], amp=amp, static_input=static_input)
    metrics.update(model_name=checkpoint["model_name"], input_check="static" if static_input else "none",
                   checkpoint=str(checkpoint_path),
                   checkpoint_sha256=file_sha256(checkpoint_path),
                   checkpoint_epoch=checkpoint["epoch"], split=args.split, device=str(device),
                   amp=amp, preprocessing_spec=spec, frame_selection=spec["frame_selection"], runtime_versions=versions,
                   sample_fingerprint=fingerprint, sample_fingerprint_version=SAMPLE_FINGERPRINT_VERSION,
                   dataset_identity=identity,
                   dataset_dir=str(dataset_dir), split_csv=str(split_csv))
    run_dir = checkpoint_path.parent
    suffix = evaluation_suffix(args.split, checkpoint_path, static_input=bool(static_input))
    evaluation_path = run_dir / f"evaluation_{suffix}.json"
    save_json(evaluation_path, metrics)
    write_csv(run_dir / f"predictions_{suffix}.csv", predictions, list(predictions[0]))
    label = f"{args.split} (static input: {static_input})" if static_input else args.split
    print(f"[Device] {device}; {label}: MAE={metrics['mae_kmh']:.3f}, "
          f"RMSE={metrics['rmse_kmh']:.3f}, mean baseline MAE={metrics['mean_baseline_mae_kmh']:.3f} km/h\n"
          f"Evaluation written to: {evaluation_path}")


if __name__ == "__main__":
    main()
