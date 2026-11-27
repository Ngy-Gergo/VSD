"""Build presentation contact sheets, slowed animations and a flow figure from real dataset frames."""

import argparse
from io import BytesIO
import math
import os
from pathlib import Path
import stat
import uuid

import cv2
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

from src.training.speed_dataset import FLOW_SCALE, compute_flow


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS = {
    "audi_a7": "Audi A7",
    "audi_r8_v10_plus_2016": "Audi R8 V10\nPlus 2016",
    "bmw_7_alpine": "BMW 7 Alpine",
    "bmw_e30": "BMW E30",
    "bmw_m4_competition": "BMW M4\nCompetition",
    "bugatti_chiron": "Bugatti Chiron",
    "ferrari_f40": "Ferrari F40",
    "ford_bronco_raptor": "Ford Bronco\nRaptor",
    "lamborgini_gallardo": "Lamborghini\nGallardo",
    "lancia_delta_integrale_evo": "Lancia Delta\nIntegrale Evo",
    "mclaren_720s": "McLaren 720S",
    "mercedes_benz_180_ev2": "Mercedes-Benz\n180 EV2",
    "mercedes_benz_eqs": "Mercedes-Benz EQS",
    "porsche_911_carrera_4": "Porsche 911\nCarrera 4",
    "rolls_royce_ghost_2021": "Rolls-Royce\nGhost 2021",
    "tesla_cybertruck": "Tesla Cybertruck",
    "toyota_land_cruiser_200": "Toyota Land\nCruiser 200",
    "volkswagen_beetle": "Volkswagen Beetle",
    "volkswagen_kombi_1973": "Volkswagen\nKombi 1973",
    "volvo_s90": "Volvo S90",
}
FRAMES_PER_PASS = 5
SOURCE_SIZE = (256, 256)
BACKGROUND = "#ffffff"
FOREGROUND = "#172b3a"

# Contact sheet: every car at GRID_SPEED, middle frame, one column per angle.
GRID_PANELS = 2
ANGLES = (30, 60, 90)
GRID_SPEED = 80
GRID_FRAME = 2
GRID_MARGIN = 24
GRID_LABEL_WIDTH = 288
GRID_CELL = 128
GRID_GAP = 10
GRID_HEADER = 128
GRID_PANEL_GAP = 48

# Animations: (speed, angle) passes of one car; the last frame is held longer.
ANIMATION_MODEL = "audi_a7"
ANIMATIONS = ((50, 60), (130, 60), (90, 30), (90, 60), (90, 90))
DURATIONS = (250, 250, 250, 250, 1000)
ANIMATION_SIZE = 512
CAPTION_HEIGHT = 42

# Flow media: frame, Farneback flow as arrows and as colours; still = middle frame with the
# mean of the four pairs, animation = frame k with pair k -> k+1.
FLOW_PASS = (90, 90)
FLOW_LEGEND = 88
ARROW_STEP = 16  # Source pixels between arrow samples.
ARROW_MIN = 1.0  # Pixels per frame; slower samples get no arrow.
ARROW_SCALE = 2  # Arrow length = displacement per frame x ARROW_SCALE.
ACCENT = (242, 142, 43)


def _check_path(path):
    """Check original path components before resolution can hide aliases."""
    path = Path(path)
    if ".." in path.parts:
        raise ValueError(f"Parent traversal is not allowed: {path}")
    absolute = path.absolute()
    for component in (absolute, *absolute.parents):
        try:
            info = component.lstat()
        except FileNotFoundError:
            continue
        if (stat.S_ISLNK(info.st_mode) or
                getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
            raise ValueError(f"Symlink/junction is not allowed: {component}")
    return absolute.resolve()


def _output_path(dataset_dir, output_dir):
    """Resolved (dataset, output) dirs; output must sit inside presentation/ and apart from data."""
    dataset_dir = _check_path(dataset_dir)
    output_dir = _check_path(output_dir)
    presentation_dir = _check_path(PROJECT_ROOT / "presentation")
    if output_dir == presentation_dir or not output_dir.is_relative_to(presentation_dir):
        raise ValueError(f"Output must be a subdirectory of {presentation_dir}: {output_dir}")
    if dataset_dir.is_relative_to(output_dir) or output_dir.is_relative_to(dataset_dir):
        raise ValueError(f"Output and dataset must not overlap: {output_dir}, {dataset_dir}")
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"Output is not a directory: {output_dir}")
    return dataset_dir, output_dir


def source_path(dataset_dir, model, speed, angle, frame):
    return (dataset_dir / model / f"speed_{speed:03d}_angle_{angle:02d}" /
            f"frame_{frame:04d}.png")


def _font(size, bold=False):
    candidates = (
        Path("C:/Windows/Fonts") / ("arialbd.ttf" if bold else "arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu") /
        ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"),
    )
    for candidate in candidates:
        if candidate.is_file():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default(size=size)


def _panel_width():
    return GRID_LABEL_WIDTH + len(ANGLES) * GRID_CELL + (len(ANGLES) - 1) * GRID_GAP


def _panel_left(panel):
    return GRID_MARGIN + panel * (_panel_width() + GRID_PANEL_GAP)


def _cell_left(panel_left, column):
    return panel_left + GRID_LABEL_WIDTH + column * (GRID_CELL + GRID_GAP)


def _draw_grid_header(draw):
    draw.text((GRID_MARGIN, 14), f"{len(MODELS)} autómodell, három kameraszög",
              font=_font(28, True), fill=FOREGROUND)
    draw.text((GRID_MARGIN, 60),
              f"{GRID_SPEED} km/h, középső képkocka ({GRID_FRAME + 1}/{FRAMES_PER_PASS})",
              font=_font(25), fill=FOREGROUND)
    for panel in range(GRID_PANELS):
        left = _panel_left(panel)
        draw.text((left, 98), "Autómodell", font=_font(22, True), fill=FOREGROUND)
        for column, angle in enumerate(ANGLES):
            draw.text((_cell_left(left, column) + GRID_CELL // 2, 108), f"{angle}°", anchor="mm",
                      font=_font(24, True), fill=FOREGROUND)


def _grid(sources, dataset_dir):
    """Alphabetical car rows split column-wise into side-by-side panels."""
    rows = math.ceil(len(MODELS) / GRID_PANELS)
    width = 2 * GRID_MARGIN + GRID_PANELS * _panel_width() + (GRID_PANELS - 1) * GRID_PANEL_GAP
    height = GRID_HEADER + rows * (GRID_CELL + GRID_GAP) + GRID_MARGIN
    result = Image.new("RGB", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(result)
    _draw_grid_header(draw)
    for index, (model, label) in enumerate(sorted(MODELS.items())):
        panel, row = divmod(index, rows)
        left = _panel_left(panel)
        top = GRID_HEADER + row * (GRID_CELL + GRID_GAP)
        draw.multiline_text((left, top + GRID_CELL // 2), label, anchor="lm", spacing=6,
                            font=_font(24, True), fill=FOREGROUND)
        for column, angle in enumerate(ANGLES):
            frame = sources[source_path(dataset_dir, model, GRID_SPEED, angle, GRID_FRAME)]
            result.paste(frame.resize((GRID_CELL, GRID_CELL), Image.Resampling.NEAREST),
                         (_cell_left(left, column), top))
    return result


def _animation(sources, dataset_dir, speed, angle):
    """Upscaled frames of one pass, each with a caption strip below the image."""
    frames = []
    caption_center = (ANIMATION_SIZE // 2, ANIMATION_SIZE + CAPTION_HEIGHT // 2)
    for index in range(FRAMES_PER_PASS):
        source = sources[source_path(dataset_dir, ANIMATION_MODEL, speed, angle, index)]
        frame = Image.new("RGB", (ANIMATION_SIZE, ANIMATION_SIZE + CAPTION_HEIGHT), BACKGROUND)
        frame.paste(source.resize((ANIMATION_SIZE, ANIMATION_SIZE), Image.Resampling.NEAREST),
                    (0, 0))
        caption = (f"{MODELS[ANIMATION_MODEL]}   {speed} km/h   {angle}°   "
                   f"képkocka: {index + 1}/{FRAMES_PER_PASS}")
        ImageDraw.Draw(frame).text(caption_center, caption, anchor="mm", font=_font(20),
                                   fill=FOREGROUND)
        frames.append(frame)
    return frames


def _flow_colors(flow):
    """HSV coding of a [2, H, W] flow: hue = direction, value = magnitude up to FLOW_SCALE."""
    magnitude, direction = cv2.cartToPolar(flow[0], flow[1], angleInDegrees=True)
    hsv = np.full((*magnitude.shape, 3), 255, np.uint8)
    hsv[..., 0] = (direction / 2).astype(np.uint8)
    hsv[..., 2] = np.round(np.clip(magnitude / FLOW_SCALE, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))


def _flow_media(sources, dataset_dir):
    """Still figure (mean flow on the middle frame) and animation (frame k with pair k->k+1)."""
    speed, angle = FLOW_PASS
    frames = [sources[source_path(dataset_dir, ANIMATION_MODEL, speed, angle, index)]
              for index in range(FRAMES_PER_PASS)]
    flows = compute_flow([np.asarray(frame) for frame in frames])
    still = _flow_figure(frames[FRAMES_PER_PASS // 2], flows.mean(axis=0))
    # Octree palettes keep the legend wheel's hues; the GIF default posterizes them.
    return still, [_flow_figure(frame, flow).quantize(method=Image.Quantize.FASTOCTREE)
                   for frame, flow in zip(frames, flows)]


def _flow_figure(frame, flow):
    """RGB frame, the same frame with flow arrows, and the fixed-scale colour coding."""
    speed, angle = FLOW_PASS
    size = (ANIMATION_SIZE, ANIMATION_SIZE)
    frame_panel = frame.resize(size, Image.Resampling.NEAREST)
    # Arrows on a regular source grid, drawn in display pixels with a dark outline.
    arrows = np.array(frame_panel)
    zoom = ANIMATION_SIZE / SOURCE_SIZE[0]
    outline = ImageColor.getrgb(FOREGROUND)
    for y in range(ARROW_STEP // 2, SOURCE_SIZE[1], ARROW_STEP):
        for x in range(ARROW_STEP // 2, SOURCE_SIZE[0], ARROW_STEP):
            dx, dy = map(float, flow[:, y, x])
            if math.hypot(dx, dy) > ARROW_MIN:
                start = (round(x * zoom), round(y * zoom))
                end = (round((x + dx * ARROW_SCALE) * zoom), round((y + dy * ARROW_SCALE) * zoom))
                for color, thickness in ((outline, 5), (ACCENT, 2)):
                    cv2.arrowedLine(arrows, start, end, color, thickness, cv2.LINE_AA,
                                    tipLength=0.35)
    arrow_panel = Image.fromarray(arrows)
    flow_panel = _flow_colors(flow).resize(size, Image.Resampling.NEAREST)
    # Legend wheel: the colour each displacement gets; its rim is FLOW_SCALE px/frame.
    radius = FLOW_LEGEND / 2
    y, x = np.mgrid[:FLOW_LEGEND, :FLOW_LEGEND].astype(np.float32) - radius + 0.5
    wheel = _flow_colors(np.stack([x, y]) * (FLOW_SCALE / radius))
    disc = Image.fromarray(np.where(x ** 2 + y ** 2 <= radius ** 2, 255, 0).astype(np.uint8))
    legend_left = ANIMATION_SIZE - FLOW_LEGEND - 12
    flow_panel.paste(wheel, (legend_left, 12), disc)
    ImageDraw.Draw(flow_panel).text((legend_left + FLOW_LEGEND // 2, FLOW_LEGEND + 28),
                                    f"{FLOW_SCALE:.0f} px/képkocka", anchor="mm",
                                    font=_font(16), fill=BACKGROUND)
    panels = {f"Képkocka ({speed} km/h, {angle}°)": frame_panel,
              f"Elmozdulás nyilakkal (×{ARROW_SCALE})": arrow_panel,
              "Színkód: szín = irány, fényesség = mérték": flow_panel}
    result = Image.new("RGB", ((len(panels) + 1) * GRID_MARGIN + len(panels) * ANIMATION_SIZE,
                               2 * GRID_MARGIN + ANIMATION_SIZE + CAPTION_HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(result)
    for index, (caption, panel) in enumerate(panels.items()):
        left = GRID_MARGIN + index * (ANIMATION_SIZE + GRID_MARGIN)
        result.paste(panel, (left, GRID_MARGIN))
        draw.text((left + ANIMATION_SIZE // 2, GRID_MARGIN + ANIMATION_SIZE + CAPTION_HEIGHT // 2),
                  caption, anchor="mm", font=_font(20), fill=FOREGROUND)
    return result


def _atomic_publish(target, payload):
    """Publish only a fixed-name artifact through a private sibling file."""
    _check_path(target)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    _check_path(temporary)
    created = False
    try:
        with temporary.open("xb") as handle:
            created = True
            handle.write(payload)
        _check_path(target)
        _check_path(temporary)
        os.replace(temporary, target)
    finally:
        if created and temporary.exists():
            _check_path(temporary)
            temporary.unlink()


def _check_destinations(output_dir, names):
    for name in names:
        target = _check_path(output_dir / name)
        if target.exists() and not target.is_file():
            raise ValueError(f"Artifact destination is not a file: {target}")


def _load_sources(paths):
    """Decode every source frame up front; each must be a 256 x 256 PNG."""
    sources = {}
    for path in sorted(paths):
        _check_path(path)
        if not path.is_file():
            raise ValueError(f"Missing source frame: {path}")
        try:
            with Image.open(path) as image:
                if image.format != "PNG" or image.size != SOURCE_SIZE:
                    raise ValueError(f"Expected a 256 x 256 PNG source: {path}")
                sources[path] = image.convert("RGB")
        except OSError as exc:
            raise ValueError(f"Cannot decode source frame: {path}: {exc}") from exc
    return sources


def build_media(dataset_dir, output_dir):
    """Write the car grid, pass GIFs and flow PNG/GIF; preflight everything before publishing."""
    dataset_dir, output_dir = _output_path(dataset_dir, output_dir)
    required = {source_path(dataset_dir, model, GRID_SPEED, angle, GRID_FRAME)
                for model in MODELS for angle in ANGLES}
    required |= {source_path(dataset_dir, ANIMATION_MODEL, speed, angle, frame)
                 for speed, angle in (*ANIMATIONS, FLOW_PASS) for frame in range(FRAMES_PER_PASS)}
    animation_names = [f"pass_{ANIMATION_MODEL}_{speed:03d}_{angle:02d}.gif"
                       for speed, angle in ANIMATIONS]
    flow_stem = f"flow_{ANIMATION_MODEL}_{FLOW_PASS[0]:03d}_{FLOW_PASS[1]:02d}"
    names = ["car_grid.png", *animation_names, f"{flow_stem}.png", f"{flow_stem}.gif"]
    _check_destinations(output_dir, names)
    sources = _load_sources(required)
    flow_still, flow_frames = _flow_media(sources, dataset_dir)
    artifacts = {}
    for name, image in (("car_grid.png", _grid(sources, dataset_dir)),
                        (f"{flow_stem}.png", flow_still)):
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        artifacts[name] = buffer.getvalue()
    animations = {name: (_animation(sources, dataset_dir, speed, angle), DURATIONS)
                  for name, (speed, angle) in zip(animation_names, ANIMATIONS)}
    animations[f"{flow_stem}.gif"] = (flow_frames, DURATIONS[:len(flow_frames)])
    for name, (frames, durations) in animations.items():
        buffer = BytesIO()
        frames[0].save(buffer, format="GIF", save_all=True, append_images=frames[1:],
                       duration=list(durations), loop=0, disposal=2, optimize=False)
        artifacts[name] = buffer.getvalue()
    _check_path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        _atomic_publish(output_dir / name, artifacts[name])
        print(f"{output_dir / name} ({len(artifacts[name])} bytes)")
    return [output_dir / name for name in names]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("generated_dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("presentation/media"),
                        help="Artifact subdirectory within the project's presentation directory.")
    args = parser.parse_args(argv)
    try:
        build_media(args.dataset_dir, args.output_dir)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Media generation failed: {exc}\n")


if __name__ == "__main__":
    main()
