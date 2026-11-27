import hashlib

import numpy as np
from PIL import Image
import pytest

from conftest import ALIAS_KINDS, make_alias
from src.reporting import make_presentation_media as media


@pytest.fixture
def media_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(media, "PROJECT_ROOT", tmp_path)
    dataset = tmp_path / "dataset"
    # Grid frames get a per-model red channel so misplaced rows/panels are detected.
    specs = {(model, 80, angle, 2, 100 + ordinal)
             for ordinal, model in enumerate(media.MODELS) for angle in media.ANGLES}
    specs.update(("audi_a7", speed, angle, index, 30 + index * 35)
                 for speed, angle in media.ANIMATIONS for index in range(5))
    for model, speed, angle, index, red in sorted(specs):
        path = media.source_path(dataset, model, speed, angle, index)
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (256, 256), (red, speed, angle)).save(path)
    return dataset, tmp_path / "presentation" / "media"


def test_real_frame_selection_timing_and_reproducibility(media_dataset):
    dataset, output = media_dataset
    originals = {path: path.read_bytes() for path in dataset.rglob("*.png")}
    paths = media.build_media(dataset, output)
    hashes = {path: hashlib.sha256(path.read_bytes()).digest() for path in paths}
    assert len(paths) == 8
    assert len(media.MODELS) == 20 and list(media.MODELS) == sorted(media.MODELS)
    with Image.open(output / "car_grid.png") as grid:
        assert grid.size == (1480, 1532)
        for index, model in enumerate(media.MODELS):
            panel, row = divmod(index, 10)
            for column, angle in enumerate(media.ANGLES):
                with Image.open(media.source_path(dataset, model, 80, angle, 2)) as source:
                    xy = (312 + panel * 740 + column * 138, 128 + row * 138)
                    assert grid.getpixel(xy) == source.getpixel((0, 0))
    for speed, angle in media.ANIMATIONS:
        with Image.open(output / f"pass_audi_a7_{speed:03d}_{angle:02d}.gif") as gif:
            assert gif.size == (512, 554)
            assert gif.n_frames == 5
            assert gif.info["loop"] == 0
            for index, duration in enumerate(media.DURATIONS):
                gif.seek(index)
                assert gif.info["duration"] == duration
                assert gif.convert("RGB").getpixel((100, 100)) == (30 + index * 35, speed, angle)
    media.build_media(dataset, output)
    assert {path: hashlib.sha256(path.read_bytes()).digest() for path in paths} == hashes
    assert {path: path.read_bytes() for path in originals} == originals
    assert not list(output.glob("*.tmp"))


def test_flow_figure_shows_fixed_scale_motion(media_dataset):
    dataset, output = media_dataset
    # A textured square moves 4 px/frame to the right over a flat background.
    texture = np.random.default_rng(0).integers(0, 256, (48, 48, 3), dtype=np.uint8)
    frames = []
    for index in range(5):
        frame = np.full((256, 256, 3), 90, np.uint8)
        frame[100:148, 60 + 4 * index:108 + 4 * index] = texture
        Image.fromarray(frame).save(media.source_path(dataset, "audi_a7", 90, 90, index))
        frames.append(frame)
    targets = [output / "flow_audi_a7_090_90.png", output / "flow_audi_a7_090_90.gif"]
    paths = media.build_media(dataset, output)
    assert all(target in paths for target in targets)
    first = [target.read_bytes() for target in targets]
    media.build_media(dataset, output)
    assert [target.read_bytes() for target in targets] == first
    with Image.open(targets[0]) as still:
        figure = np.asarray(still.convert("RGB")).astype(int)
    # Panels start at x = 24 (frame), 560 (arrows), 1096 (colours); 2x upscaled from 256 px.
    assert figure.shape == (602, 1632, 3)
    with Image.open(media.source_path(dataset, "audi_a7", 90, 90, 2)) as middle:
        assert tuple(figure[24 + 2 * 120, 24 + 2 * 90]) == middle.getpixel((90, 120))
    # Arrows only change the frame around the square's path (x 60..124, y 100..148).
    changed = np.abs(figure[24:536, 560:1072] - figure[24:536, 24:536]).sum(axis=2) > 0
    rows, columns = np.nonzero(changed)
    assert rows.size and 2 * 92 <= rows.min() and rows.max() < 2 * 164
    assert 2 * 48 <= columns.min() and columns.max() < 2 * 136
    # Rightward motion: accent pixels lie right of the arrows' grid start points on average.
    flow = media.compute_flow(frames).mean(axis=0)
    grid = np.arange(media.ARROW_STEP // 2, 256, media.ARROW_STEP)
    starts = [x for y in grid for x in grid if np.hypot(*flow[:, y, x]) > media.ARROW_MIN]
    accent = np.nonzero((figure[24:536, 560:1072] == media.ACCENT).all(axis=2))[1]
    assert starts and accent.size and accent.mean() > 2 * np.mean(starts) + 4
    # 4 px/frame of FLOW_SCALE 20 -> value ~51, hue red; no motion stays black.
    red, green, blue = figure[24 + 2 * 124, 1096 + 2 * 92]
    assert red >= 30 and red > green and red > blue
    assert tuple(figure[24 + 2 * 220, 1096 + 2 * 30]) == (0, 0, 0)
    with Image.open(targets[1]) as gif:
        assert gif.size == (1632, 602)
        assert gif.n_frames == 4
        assert gif.info["loop"] == 0
        for index in range(4):
            gif.seek(index)
            assert gif.info["duration"] == media.DURATIONS[index]


@pytest.mark.parametrize("vector, expected", [
    ((20, 0), (255, 0, 0)),      # +x (right): hue 0, red
    ((0, 20), (127, 255, 0)),    # +y (down in image): hue 90 deg, yellow-green
    ((-20, 0), (0, 255, 255)),   # -x (left): hue 180 deg, cyan
    ((0, -20), (128, 0, 255)),   # -y (up): hue 270 deg, violet
])
def test_flow_colors_follow_opencv_hue_convention(vector, expected):
    flow = np.zeros((2, 4, 4), np.float32)
    flow[0], flow[1] = vector
    colours = np.asarray(media._flow_colors(flow)).reshape(-1, 3)
    assert (colours == expected).all()


@pytest.mark.parametrize("failure", ["missing", "corrupt", "dataset_output", "outside_output", "directory_target"])
def test_preflight_preserves_existing_files(media_dataset, failure):
    dataset, output = media_dataset
    output.mkdir(parents=True)
    sentinel = output / "car_grid.png"
    sentinel.write_bytes(b"existing output")
    source = media.source_path(dataset, "volvo_s90", 80, 90, 2)
    if failure == "missing":
        source.unlink()
    elif failure == "corrupt":
        source.write_bytes(b"not a PNG")
    elif failure == "dataset_output":
        output = dataset / "media"
    elif failure == "outside_output":
        output = dataset.parent / "src"
    else:
        (output / "pass_audi_a7_090_90.gif").mkdir()
    before = {path.relative_to(dataset.parent): path.read_bytes()
              for path in dataset.parent.rglob("*") if path.is_file()}
    with pytest.raises(ValueError):
        media.build_media(dataset, output)
    after = {path.relative_to(dataset.parent): path.read_bytes()
             for path in dataset.parent.rglob("*") if path.is_file()}
    assert after == before
    assert sentinel.read_bytes() == b"existing output"


@pytest.mark.parametrize("kind", ALIAS_KINDS)
def test_output_alias_is_rejected_before_writes(media_dataset, kind):
    dataset, output = media_dataset
    output.parent.mkdir(parents=True)
    foreign = dataset.parent / "foreign"
    foreign.mkdir()
    sentinel = foreign / "car_grid.png"
    sentinel.write_bytes(b"foreign bytes")
    make_alias(kind, output, foreign)
    with pytest.raises(ValueError, match="Symlink/junction"):
        media.build_media(dataset, output)
    assert sentinel.read_bytes() == b"foreign bytes"
    assert list(foreign.iterdir()) == [sentinel]


def test_failed_atomic_publication_keeps_old_bytes(tmp_path, monkeypatch):
    target = tmp_path / "car_grid.png"
    target.write_bytes(b"old bytes")

    def fail_replace(*args):
        raise OSError("publication interrupted")

    monkeypatch.setattr(media.os, "replace", fail_replace)
    with pytest.raises(OSError, match="publication interrupted"):
        media._atomic_publish(target, b"new bytes")
    assert target.read_bytes() == b"old bytes"
    assert list(tmp_path.iterdir()) == [target]
