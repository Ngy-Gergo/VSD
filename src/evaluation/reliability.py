"""Paired pass-level bootstrap of compared runs, plus a per-model seed summary."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from src.common.files import read_csv_rows, read_json


def predictions_path(evaluation_json):
    """The predictions CSV written next to ``evaluation_<suffix>.json``."""
    path = Path(evaluation_json)
    suffix = path.name.removeprefix("evaluation_").removesuffix(".json")
    return path.with_name(f"predictions_{suffix}.csv")


def load_errors(summary):
    """Return pass paths and absolute model/baseline errors sorted by relative_pass_path.

    The errors must reproduce the MAEs saved in the evaluation JSON, else they are stale.
    """
    path = predictions_path(summary["evaluation_json"])
    rows = sorted(read_csv_rows(path), key=lambda row: row["relative_pass_path"])
    passes = [row["relative_pass_path"] for row in rows]
    if not passes or len(set(passes)) != len(passes):
        raise ValueError(f"{path}: empty or duplicate relative_pass_path rows")
    errors = np.abs(np.array([float(row["error_kmh"]) for row in rows]))
    baseline = np.abs(np.array([float(row["mean_baseline_error_kmh"]) for row in rows]))
    for name, values, key in (("MAE", errors, "mae_kmh"), ("baseline MAE", baseline, "mean_baseline_mae_kmh")):
        if abs(values.mean() - summary[key]) > 1e-6:
            raise ValueError(f"{path}: {name} {values.mean():.6f} differs from {summary['evaluation_json']} "
                             f"{key}={summary[key]:.6f}; predictions are stale")
    return passes, errors, baseline


BOOTSTRAP = {"resamples": 10000, "seed": 0, "confidence": 0.95, "unit": "pass", "method": "percentile, paired"}


def percentile_ci(samples):
    """Two-sided percentile confidence interval ``[low, high]`` of bootstrap samples."""
    tail = (1 - BOOTSTRAP["confidence"]) / 2 * 100
    return [float(value) for value in np.percentile(samples, [tail, 100 - tail])]


def seed_summary(summaries, split):
    """MAE statistics over repeated runs (seeds) of each model, frame selection and checkpoint."""
    groups = defaultdict(list)
    for row in summaries:
        groups[(row["model_name"], row["frame_selection"], Path(row["checkpoint"]).name)].append(row)
    result = []
    for (model_name, frame_selection, checkpoint), rows in groups.items():
        mae = np.array([row["mae_kmh"] for row in rows])
        seeds = [read_json(Path(row["run_dir"]) / "training_config.json").get("seed") for row in rows]
        result.append({
            "model_name": model_name,
            "frame_selection": frame_selection,
            "checkpoint": checkpoint,
            "n": len(rows),
            "seeds": seeds,
            "runs": [row["run_dir"] for row in rows],
            f"{split}_mae_mean": float(mae.mean()),
            f"{split}_mae_std": float(mae.std(ddof=1)) if len(rows) > 1 else None,
            f"{split}_mae_min": float(mae.min()),
            f"{split}_mae_max": float(mae.max()),
            "best_val_mae_mean": float(np.mean([row["best_validation_mae_kmh"] for row in rows])),
        })
    return result


def reliability(summaries, split):
    """Paired pass-level bootstrap of MAE, baseline delta and pairwise deltas for one sample set.

    Every run is resampled with the same pass indices, so differences between runs are paired.
    """
    loaded = [load_errors(row) for row in summaries]
    passes = loaded[0][0]
    for row, (other_passes, _, _) in zip(summaries[1:], loaded[1:]):
        if other_passes != passes:
            raise ValueError(f"{row['evaluation_json']} has a different pass set than "
                             f"{summaries[0]['evaluation_json']}; cannot run a paired bootstrap")
    rng = np.random.default_rng(BOOTSTRAP["seed"])
    index = rng.integers(0, len(passes), size=(BOOTSTRAP["resamples"], len(passes)))

    runs = []
    mae_samples = []
    for row, (_, errors, baseline) in zip(summaries, loaded):
        mae, baseline_mae = errors.mean(), baseline.mean()
        samples = errors[index].mean(axis=1)
        baseline_samples = baseline[index].mean(axis=1)
        mae_samples.append(samples)
        runs.append({
            "run": Path(row["run_dir"]).name,
            "run_dir": row["run_dir"],
            "model_name": row["model_name"],
            "frame_selection": row["frame_selection"],
            "evaluation_json": row["evaluation_json"],
            "mae_kmh": float(mae),
            "mae_ci95": percentile_ci(samples),
            "mean_baseline_mae_kmh": float(baseline_mae),
            "delta_vs_baseline_kmh": float(mae - baseline_mae),
            "delta_vs_baseline_ci95": percentile_ci(samples - baseline_samples),
        })

    # Each run against every run with a higher MAE (stable order by point MAE).
    order = sorted(range(len(runs)), key=lambda i: runs[i]["mae_kmh"])
    pairs = []
    for position, better in enumerate(order):
        for worse in order[position + 1:]:
            pairs.append({
                "better": runs[better]["evaluation_json"],
                "worse": runs[worse]["evaluation_json"],
                "better_run": runs[better]["run"],
                "worse_run": runs[worse]["run"],
                "delta_mae_kmh": runs[better]["mae_kmh"] - runs[worse]["mae_kmh"],
                "delta_ci95": percentile_ci(mae_samples[better] - mae_samples[worse]),
            })
    return {"split": split, "sample_fingerprint": summaries[0]["sample_fingerprint"], "count": len(passes),
            "bootstrap": dict(BOOTSTRAP), "runs": runs, "pairs": pairs,
            "seed_summary": seed_summary(summaries, split)}


def print_reliability(report):
    """Print each run's MAE and baseline delta with their 95% CIs."""
    print(f"Reliability (paired pass bootstrap, {BOOTSTRAP['resamples']} resamples, 95% CI):")
    for run in report["runs"]:
        low, high = run["mae_ci95"]
        delta_low, delta_high = run["delta_vs_baseline_ci95"]
        print(f"{run['model_name']:<20} {run['frame_selection'] or 'unknown':<8} "
              f"MAE {run['mae_kmh']:7.3f} [{low:.3f}, {high:.3f}]  vs baseline "
              f"{run['delta_vs_baseline_kmh']:+8.3f} [{delta_low:+.3f}, {delta_high:+.3f}]  {run['run']}")
