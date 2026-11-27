"""Hungarian labels, colors and ordering of the runs shown in the figures."""

import hashlib
import textwrap
from collections import Counter

import matplotlib
import matplotlib.colors


SPLIT_LABELS = {"train": "Tanítóhalmaz", "val": "Validációs halmaz", "test": "Teszthalmaz"}
SPLIT_COLORS = {
    "train": "#4c78a8", "val": "#f2a541", "test": "#59a14f", "unassigned": "#bab0ac",
}
# Key order is also the display order of the models in comparison figures.
MODEL_COLORS = {
    "resnet18_gru": "#4c78a8", "r2plus1d_18": "#f28e2b", "flow_cnn": "#59a14f",
    "single_frame:first": "#8c6bb1", "single_frame:middle": "#b07aa1",
    "single_frame:last": "#79706e",
}
MODEL_LABELS = {
    "resnet18_gru": "ResNet-18 + GRU", "r2plus1d_18": "R(2+1)D-18",
    "flow_cnn": "Optikai áramlás + CNN",
}
FRAME_LABELS = {"first": "első", "middle": "középső", "last": "utolsó"}
MODEL_ORDER = {key: index for index, key in enumerate(MODEL_COLORS)}


def split_title(title, split):
    return f"{title} – {SPLIT_LABELS[split].lower()}"


def comparison_title(title, split, fingerprint):
    return f"{split_title(title, split)}\nMintaazonosító: {fingerprint[:12]}"


def run_color(model_key):
    """Known models use fixed colors; unknown ones get a stable hash-based tab20 color."""
    digest = int(hashlib.sha256(model_key.encode("utf-8")).hexdigest()[:8], 16)
    return MODEL_COLORS.get(model_key, matplotlib.colormaps["tab20"](digest % 20))


def run_label(run):
    if run["is_control"]:
        frame = FRAME_LABELS.get(run["frame_selection"], "ismeretlen")
        return f"Egy képkocka – {frame} (kontroll)"
    return MODEL_LABELS.get(run["model_name"], run["model_name"])


def parent_and_folder_name(run):
    return f"{run['run_dir'].parent.name}/{run['run_dir'].name}"


def disambiguate_labels(runs):
    """Suffix colliding labels with parent/run folder, then with the unique safe run name."""
    # Runs may share a folder name under different output roots (e.g. cars10/cars20);
    # the path digest in safe_run_name is the last-resort unique suffix.
    for suffix_of in (parent_and_folder_name, lambda run: run["safe_run_name"]):
        counts = Counter(run["label"] for run in runs)
        for run in runs:
            if counts[run["label"]] > 1:
                run["label"] += f" [{suffix_of(run)}]"


MARKERS = ("o", "s", "^", "D")


def shade(color, step):
    """The model color for the first run, progressively darker for repeated runs."""
    red, green, blue = matplotlib.colors.to_rgb(color)
    factor = max(0.3, 1 - 0.35 * step)
    return matplotlib.colors.to_hex((red * factor, green * factor, blue * factor))


def set_run_styles(runs):
    """Color by model; repeated runs of one model differ in shade and marker (in run-folder order)."""
    repeats = Counter()
    for run in sorted(runs, key=lambda run: str(run["run_dir"])):
        step = repeats[run["model_key"]]
        repeats[run["model_key"]] += 1
        run["color"] = shade(run_color(run["model_key"]), step)
        run["marker"] = MARKERS[step % len(MARKERS)]
        run["label"] = run_label(run)
    disambiguate_labels(runs)


def run_display_order(run):
    """Sort key: models before controls, known models in MODEL_COLORS order."""
    known = MODEL_ORDER.get(run["model_key"], len(MODEL_ORDER))
    return run["is_control"], known, run["model_key"], str(run["run_dir"])


def comparison_tick_label(run):
    """Bar label: model words wrapped; a "[parent/run]" suffix gets its own short lines."""
    label, _, suffix = run["label"].partition(" [")
    lines = [textwrap.fill(part, width=10, break_long_words=False) for part in label.split(" – ")]
    if suffix:
        pieces = f"[{suffix}".split("/")
        pieces = [piece + "/" for piece in pieces[:-1]] + pieces[-1:]
        lines += [textwrap.fill(piece.replace("_run_", "\nrun_"), width=12) for piece in pieces]
    return "\n".join(lines)


def bar_style(run):
    """Hatched, dark-edged bars mark the single-frame controls."""
    if run["is_control"]:
        return {"hatch": "///", "edgecolor": "#333333"}
    return {"hatch": None, "edgecolor": "white"}
