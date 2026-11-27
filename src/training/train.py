"""Train speed regressors and save self-contained run artifacts."""

import argparse
import math
import os
import random
import time
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.common.files import json_sha256, project_path, read_json, save_json, write_csv
from src.training.speed_dataset import (
    SAMPLE_FINGERPRINT_VERSION, SpeedDataset, dataset_identity, inverse_target, normalize_target,
    sample_fingerprint,
)
from src.training.model import SUPPORTED_MODELS, build_model, dataset_options


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train an angle-conditioned speed regressor.")
    parser.add_argument("--model", choices=SUPPORTED_MODELS, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/training_config.json"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("generated_dataset"))
    parser.add_argument("--splits-dir", type=Path, default=Path("splits"))
    parser.add_argument("--output-root", type=Path, default=Path("training_runs"))
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--run-name")
    parser.add_argument("--frame-index", dest="frame_selection", choices=("first", "middle", "last"),
                        help="Frame used by single_frame (default: first).")
    for name, kind in (("epochs", int), ("batch-size", int), ("lr", float),
                       ("weight-decay", float), ("patience", int), ("fps", float),
                       ("frames-per-pass", int)):
        parser.add_argument(f"--{name}", type=kind)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--loss", choices=("smooth_l1", "mse"), default="smooth_l1")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    args = parser.parse_args(argv)

    # Options left out on the command line come from the model's config section.
    defaults = read_json(project_path(args.config))[args.model]
    for key in ("epochs", "batch_size", "lr", "weight_decay", "patience"):
        if getattr(args, key) is None:
            setattr(args, key, defaults[key])
    for key, fallback in (("fps", None), ("frames_per_pass", None), ("amp", False),
                          ("frame_selection", "first" if args.model == "single_frame" else "all")):
        if getattr(args, key) is None:
            setattr(args, key, defaults.get(key, fallback))

    try:
        dataset_options(args.model, args.frame_selection)
    except ValueError as exc:
        parser.error(str(exc))
    if (args.epochs < 1 or args.batch_size < 1 or not math.isfinite(args.lr)
            or args.lr <= 0 or not math.isfinite(args.weight_decay) or args.weight_decay < 0):
        parser.error("epochs/batch-size/lr must be positive; weight-decay must be nonnegative")
    if args.num_workers < 0 or args.patience < 1:
        parser.error("num-workers must be nonnegative and patience must be positive")
    if args.fps is not None and (not math.isfinite(args.fps) or args.fps <= 0):
        parser.error("fps must be positive")
    if args.frames_per_pass is not None and args.frames_per_pass < 1:
        parser.error("frames-per-pass must be positive")
    if not isinstance(args.amp, bool):
        parser.error("amp must be a boolean")
    return args


def set_random_seeds(seed):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def seed_worker(worker_id):
    """DataLoader ``worker_init_fn``: derive Python/NumPy seeds from the worker's torch seed."""
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)
    # Avoid oversubscribing OpenCV threads in Windows DataLoader workers.
    cv2.setNumThreads(1)


def resolve_device(value="auto"):
    if value == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    return device


def create_run_dir(output_root, model_name, run_name=None, frame_selection=None):
    """Create ``run_name`` or the next free ``<model>_run_NNN`` folder under ``output_root``."""
    output_root = project_path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    if run_name and (Path(run_name).name != run_name or run_name in (".", "..") or ":" in run_name):
        raise ValueError("run-name must be a single folder name")
    if model_name == "single_frame":
        selection = dataset_options(model_name, frame_selection)["frame_selection"]
        model_name = f"{model_name}_{selection}"
    if run_name:
        run_dir = output_root / run_name
        run_dir.mkdir(exist_ok=False)
        return run_dir
    index = 1
    while True:
        run_dir = output_root / f"{model_name}_run_{index:03d}"
        try:
            run_dir.mkdir(exist_ok=False)
            return run_dir
        except FileExistsError:
            index += 1


def build_loader(dataset_dir, split_csv, model_name, batch_size, num_workers=0,
                 shuffle=False, seed=42, cache_dir=None, pin_memory=False,
                 preprocessing_spec=None, fps=None, frames_per_pass=None, frame_selection=None):
    """DataLoader over one split; ``shuffle`` also enables training augmentation."""
    dataset = SpeedDataset(split_csv, dataset_dir, augment=shuffle, cache_dir=cache_dir,
                           preprocessing_spec=preprocessing_spec, fps=fps, frames_per_pass=frames_per_pass,
                           **dataset_options(model_name, frame_selection))
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, worker_init_fn=seed_worker,
                      generator=generator, pin_memory=pin_memory)


def split_path_identities(dataset, key):
    """Resolved, case-normalized paths of ``dataset_dir / row[key]`` for every row."""
    return {os.path.normcase(str((dataset.dataset_dir / row[key]).resolve()))
            for row in dataset.rows}


def dataset_split_membership(dataset):
    """Car names, car folders and a pass-list hash that identify a split's membership."""
    root = dataset.dataset_dir.resolve()
    passes = sorted(
        os.path.normcase((root / row["relative_pass_path"]).resolve().relative_to(root).as_posix())
        for row in dataset.rows
    )
    return {"model_names": sorted({os.path.normcase(row["model_name"]) for row in dataset.rows}),
            "model_dirs": sorted(split_path_identities(dataset, "model_name")),
            "pass_list_sha256": json_sha256(passes)}


def validate_split_disjointness(datasets):
    """Reject any pair of splits that share a pass or a car folder."""
    for (first, left), (second, right) in combinations(datasets.items(), 2):
        for key in ("relative_pass_path", "model_name"):
            overlap = split_path_identities(left, key) & split_path_identities(right, key)
            if overlap:
                raise ValueError(f"{first}/{second} splits overlap on {key}: {sorted(overlap)}")


def build_optimizer(model, args):
    return torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)


def run_epoch(model, dataloader, criterion, device, optimizer=None, scaler=None, amp=False,
              target_normalization=None):
    """Run one pass over ``dataloader`` (training when ``optimizer`` is given).

    Returns the mean loss and the km/h MAE/RMSE over all samples.
    """
    if target_normalization is None:
        target_normalization = dataloader.dataset.preprocessing_spec["target_normalization"]
    training = optimizer is not None
    model.train(training)
    total_loss = total_absolute = total_squared = 0.0
    total = 0
    for batch in dataloader:
        frames = batch["frames"].to(device, non_blocking=True)
        angle = batch["angle"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast(device_type=device.type, enabled=amp):
            output = model(frames, angle)
            loss = criterion(output, normalize_target(target, **target_normalization))
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite loss; inspect inputs or reduce learning rate.")
        if training:
            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
        errors = inverse_target(output.detach().float(), **target_normalization) - target
        count = target.numel()
        total_loss += loss.item() * count
        total_absolute += errors.abs().sum().item()
        total_squared += errors.square().sum().item()
        total += count
    if not total:
        raise ValueError("Cannot run an empty dataloader")
    return {"loss": total_loss / total, "mae_kmh": total_absolute / total,
            "rmse_kmh": (total_squared / total) ** 0.5}


def save_checkpoint(path, model, optimizer, scheduler, scaler, config, epoch, val_mae):
    torch.save({"model_name": config["model"], "epoch": epoch, "val_mae_kmh": val_mae,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "preprocessing_spec": config["preprocessing_spec"],
                "target_normalization": config["preprocessing_spec"]["target_normalization"],
                "train_mean_speed_kmh": config["train_mean_speed_kmh"],
                "split_membership": config["split_membership"],
                "training_config": config}, path)


def main(argv=None):
    args = parse_args(argv)
    set_random_seeds(args.seed)
    device = resolve_device(args.device)
    amp = args.amp and device.type == "cuda"
    print(f"[Device] {device}; AMP={amp}", flush=True)
    if device.type == "cuda":
        print(f"[GPU] {torch.cuda.get_device_name(device)}", flush=True)
    dataset_dir, splits_dir = project_path(args.dataset_dir), project_path(args.splits_dir)
    pin_memory = device.type == "cuda"
    train_loader = build_loader(dataset_dir, splits_dir / "train.csv", args.model,
                                args.batch_size, args.num_workers, shuffle=True,
                                seed=args.seed, cache_dir=args.cache_dir, pin_memory=pin_memory,
                                fps=args.fps, frames_per_pass=args.frames_per_pass,
                                frame_selection=args.frame_selection)
    train_dataset = train_loader.dataset
    spec = train_dataset.preprocessing_spec
    val_loader = build_loader(dataset_dir, splits_dir / "val.csv", args.model,
                              args.batch_size, args.num_workers, cache_dir=args.cache_dir,
                              pin_memory=pin_memory, preprocessing_spec=spec)
    # Test samples are loaded only for the overlap guard, never for training or selection.
    datasets = {"train": train_dataset, "val": val_loader.dataset}
    if (splits_dir / "test.csv").is_file():
        datasets["test"] = SpeedDataset(splits_dir / "test.csv", dataset_dir, cache_dir=args.cache_dir,
                                        preprocessing_spec=spec)
    validate_split_disjointness(datasets)
    identity = dataset_identity(dataset_dir, train_dataset.rows)
    train_fingerprint = sample_fingerprint(train_dataset.rows, dataset_dir, identity)
    train_mean = sum(row["speed_kmh"] for row in train_dataset.rows) / len(train_dataset)

    model = build_model(args.model, pretrained=not args.no_pretrained,
                        frames_per_pass=train_dataset.frames_per_pass).to(device)
    criterion = nn.SmoothL1Loss() if args.loss == "smooth_l1" else nn.MSELoss()
    optimizer = build_optimizer(model, args)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    run_dir = create_run_dir(args.output_root, args.model, args.run_name, args.frame_selection)

    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(
        dataset_dir=str(dataset_dir), splits_dir=str(splits_dir), output_dir=str(run_dir),
        cache_dir=str(train_dataset.cache_dir), device=str(device), amp=amp,
        pretrained=not args.no_pretrained and args.model != "flow_cnn",
        target_normalization=spec["target_normalization"], preprocessing_spec=spec,
        fps=train_dataset.fps, frames_per_pass=train_dataset.frames_per_pass,
        train_mean_speed_kmh=train_mean,
        split_membership={name: dataset_split_membership(dataset) for name, dataset in datasets.items()},
        dataset_identity=identity, sample_fingerprint_version=SAMPLE_FINGERPRINT_VERSION,
        train_sample_fingerprint=train_fingerprint,
        dataset_options=dataset_options(args.model, args.frame_selection),
    )
    save_json(run_dir / "training_config.json", config)

    best_mae, stale = float("inf"), 0
    metrics = []
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        lr = optimizer.param_groups[0]["lr"]
        train = run_epoch(model, train_loader, criterion, device, optimizer, scaler, amp)
        val = run_epoch(model, val_loader, criterion, device, amp=amp)
        scheduler.step()
        row = dict(epoch=epoch, train_loss=train["loss"], val_loss=val["loss"],
                   val_mae_kmh=val["mae_kmh"], val_rmse_kmh=val["rmse_kmh"],
                   lr=lr, time=time.perf_counter() - start)
        metrics.append(row)
        write_csv(run_dir / "metrics.csv", metrics, list(row))
        save_checkpoint(run_dir / "last_model.pt", model, optimizer, scheduler, scaler, config, epoch, val["mae_kmh"])
        if val["mae_kmh"] < best_mae:
            best_mae, stale = val["mae_kmh"], 0
            save_checkpoint(run_dir / "best_model.pt", model, optimizer, scheduler, scaler, config, epoch, best_mae)
        else:
            stale += 1
        print(f"Epoch {epoch:03d}/{args.epochs:03d} train_loss={train['loss']:.4f} "
              f"val_loss={val['loss']:.4f} MAE={val['mae_kmh']:.3f} "
              f"RMSE={val['rmse_kmh']:.3f} km/h ({row['time']:.1f}s)", flush=True)
        if stale >= args.patience:
            print(f"[Early stop] No validation MAE improvement for {stale} epochs.")
            break
    print(f"Best validation MAE: {best_mae:.3f} km/h\nOutputs written to: {run_dir}")


if __name__ == "__main__":
    main()
