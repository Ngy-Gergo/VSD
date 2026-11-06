import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import build_dataset, edit_json, png_bytes, read_csv
from src.dataset_tools.dataset_common import OUTPUT_COLUMNS
from src.training import split_dataset as sd

FILES = ("train.csv", "val.csv", "test.csv", "split_summary.json")
ASYMMETRIC = [
    ("tr1", 30, 30), ("tr1", 50, 30), ("tr2", 70, 60), ("tr2", 70, 90),
    ("va", 40, 40), ("va", 40, 80), ("te", 90, 70), ("te", 110, 70),
]


def write_cfg(tmp_path, train, val, test):
    path = tmp_path / "split.json"
    path.write_text(json.dumps({"train": train, "val": val, "test": test}), encoding="utf-8")
    return path


def run(monkeypatch, ds, cfg, out, *extra):
    monkeypatch.setattr(sys, "argv", ["split_dataset.py", "--dataset-dir", str(ds),
                                     "--split-config", str(cfg), "--output-dir", str(out), *extra])
    return sd.main()


@pytest.fixture
def ready(dataset, tmp_path):
    build_dataset(dataset, [(m, s, a) for m in "abcd" for s in (30, 40) for a in (30, 90)])
    return dataset, write_cfg(tmp_path, ["a", "b"], ["c"], ["d"]), tmp_path / "out"


@pytest.fixture
def asymmetric(dataset, tmp_path):
    build_dataset(dataset, ASYMMETRIC)
    return dataset, write_cfg(tmp_path, ["tr1", "tr2"], ["va"], ["te"]), tmp_path / "out"


def test_split_preserves_every_value_and_publishes_deterministically(monkeypatch, asymmetric):
    ds, cfg, out = asymmetric
    assert run(monkeypatch, ds, cfg, out) == 0
    paths = []
    for name, specs in zip(("train", "val", "test"), (ASYMMETRIC[:4], ASYMMETRIC[4:6], ASYMMETRIC[6:])):
        header, rows = read_csv(out / f"{name}.csv")
        assert tuple(header) == OUTPUT_COLUMNS
        assert rows == [dict(relative_pass_path=f"{m}/speed_{s:03d}_angle_{a:02d}", model_name=m,
                             speed_kmh=str(s), camera_angle_deg=str(a), camera_height_m="5.0",
                             fps="30", frames_per_pass="5") for m, s, a in specs]
        keys = [(r["model_name"], r["relative_pass_path"]) for r in rows]
        assert keys == sorted(keys)
        assert all("/" in r["relative_pass_path"] and "\\" not in r["relative_pass_path"] for r in rows)
        paths.append({r["relative_pass_path"] for r in rows})
    assert not (paths[0] & paths[1] or paths[0] & paths[2] or paths[1] & paths[2])
    assert len(set.union(*paths)) == 8
    summary = json.loads((out / "split_summary.json").read_text())
    assert summary == {"skipped_fully_visible_false": 0, "splits": {
        "train": {"passes": 4, "frames": 20, "per_model": {"tr1": 2, "tr2": 2},
                  "per_speed": {"30": 1, "50": 1, "70": 2}, "per_angle": {"30": 2, "60": 1, "90": 1}},
        "val": {"passes": 2, "frames": 10, "per_model": {"va": 2},
                "per_speed": {"40": 2}, "per_angle": {"40": 1, "80": 1}},
        "test": {"passes": 2, "frames": 10, "per_model": {"te": 2},
                 "per_speed": {"90": 1, "110": 1}, "per_angle": {"70": 2}},
    }}
    assert list(summary["splits"]["test"]["per_speed"]) == ["90", "110"]
    before = {n: (out / n).read_bytes() for n in FILES}
    assert run(monkeypatch, ds, cfg, out) == 0
    assert {n: (out / n).read_bytes() for n in FILES} == before
    assert sorted(p.name for p in out.iterdir()) == sorted(FILES)


def test_second_publication_swaps_rows_and_summary_consistently(monkeypatch, asymmetric, tmp_path):
    ds, cfg, out = asymmetric
    assert run(monkeypatch, ds, cfg, out) == 0
    swapped = write_cfg(tmp_path, ["te"], ["tr1", "tr2"], ["va"])
    assert run(monkeypatch, ds, swapped, out) == 0
    assert [r["model_name"] for r in read_csv(out / "train.csv")[1]] == ["te", "te"]
    assert [r["relative_pass_path"] for r in read_csv(out / "val.csv")[1]] == [
        "tr1/speed_030_angle_30", "tr1/speed_050_angle_30", "tr2/speed_070_angle_60", "tr2/speed_070_angle_90"]
    assert [r["camera_angle_deg"] for r in read_csv(out / "test.csv")[1]] == ["40", "80"]
    assert json.loads((out / "split_summary.json").read_text())["splits"]["val"]["per_model"] == {"tr1": 2, "tr2": 2}


@pytest.mark.parametrize("train,val,test,fragment", [
    (["a", "b", "ghost"], ["c"], ["d"], "ghost"),
    (["a"], ["c"], ["d"], "b"),
    (["a", "b"], ["b", "c"], ["d"], "more than once"),
    (["a", "a", "b"], ["c"], ["d"], "more than once"),
])
def test_split_config_errors_leave_no_output(monkeypatch, ready, capsys, tmp_path, train, val, test, fragment):
    ds, _, out = ready
    assert run(monkeypatch, ds, write_cfg(tmp_path, train, val, test), out) == 1
    assert fragment in capsys.readouterr().err
    assert not (out / "train.csv").exists()


@pytest.mark.parametrize("config,fragments", [
    ({"train": ["a", "b", "ghost"], "val": ["c"], "test": []}, ("ghost", "d")),
    ({"train": ["a"], "val": ["b"]}, ()),
    ({"train": ["a"], "val": ["b"], "test": [], "extra": []}, ()),
])
def test_config_requires_exact_keys_and_reports_unknown_and_missing_models(tmp_path, config, fragments):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError) as exc:
        sd.read_split_config(path, {"a", "b", "c", "d"})
    assert all(fragment in str(exc.value) for fragment in fragments)


@pytest.mark.parametrize("invisible", [False, True])
def test_empty_and_invisible_test_models(monkeypatch, dataset, tmp_path, invisible):
    specs = [(m, s, a) for m in "ab" for s in (30, 40) for a in (30, 90)]
    if invisible:
        specs += [("a", 50, 30, False), ("c", 50, 30, False)]
    build_dataset(dataset, specs)
    out = tmp_path / "out"
    cfg = write_cfg(tmp_path, ["a"], ["b"], ["c"] if invisible else [])
    assert run(monkeypatch, dataset, cfg, out) == 0
    assert read_csv(out / "test.csv")[1] == []
    assert all("speed_050" not in r["relative_pass_path"] for n in ("train", "val", "test")
               for r in read_csv(out / f"{n}.csv")[1])
    summary = json.loads((out / "split_summary.json").read_text())
    assert summary["skipped_fully_visible_false"] == (2 if invisible else 0)
    assert summary["splits"]["train"]["passes"] == 4
    assert summary["splits"]["test"]["per_model"] == ({"c": 0} if invisible else {})
    assert summary["splits"]["test"]["passes"] == 0


@pytest.mark.parametrize("damage,fragment", [
    ("missing_frame", "Missing PNG"), ("corrupt_png", "frame_0003.png"),
    ("dimensions", "dimensions 9x9"), ("duplicate_row", "Duplicate"),
    ("missing_metadata", "metadata.csv"),
])
def test_invalid_dataset_preserves_published_outputs(monkeypatch, asymmetric, capsys, damage, fragment):
    ds, cfg, out = asymmetric
    assert run(monkeypatch, ds, cfg, out) == 0
    capsys.readouterr()
    before = {n: (out / n).read_bytes() for n in FILES}
    frame = ds / "tr2" / "speed_070_angle_60" / "frame_0003.png"
    if damage == "missing_frame":
        frame.unlink()
    elif damage == "corrupt_png":
        frame.write_bytes(frame.read_bytes()[:-9])
    elif damage == "dimensions":
        frame.write_bytes(png_bytes(9))
    elif damage == "missing_metadata":
        (ds / "metadata.csv").unlink()
    else:
        path = ds / "metadata.csv"
        lines = path.read_text().splitlines()
        path.write_text("\n".join(lines + [lines[1]]) + "\n")
    assert run(monkeypatch, ds, cfg, out) == 1
    assert fragment in capsys.readouterr().err
    assert {n: (out / n).read_bytes() for n in FILES} == before


def test_missing_manifest_warns_and_strict_mode_writes_nothing(monkeypatch, asymmetric, capsys):
    ds, cfg, out = asymmetric
    assert run(monkeypatch, ds, cfg, out) == 0
    assert "missing generation_manifest.json" in capsys.readouterr().err
    before = (out / "train.csv").read_bytes()
    assert run(monkeypatch, ds, cfg, out / "strict", "--require-manifest") == 1
    assert "--require-manifest" in capsys.readouterr().err
    assert not (out / "strict").exists() and (out / "train.csv").read_bytes() == before


@pytest.mark.parametrize("mismatch", [False, True])
def test_manifest_validation_gates_publication(monkeypatch, dataset, tmp_path, capsys, mismatch):
    build_dataset(dataset, ASYMMETRIC, manifest=True)
    if mismatch:
        edit_json(dataset / "va" / "speed_040_angle_40" / "ground_truth.json",
                  lambda data: data.update(model_sha256="0" * 64))
    out = tmp_path / "out"
    cfg = write_cfg(tmp_path, ["tr1", "tr2"], ["va"], ["te"])
    assert run(monkeypatch, dataset, cfg, out, "--require-manifest") == int(mismatch)
    if mismatch:
        assert "model_sha256" in capsys.readouterr().err
        assert not out.exists()
    else:
        assert len(read_csv(out / "test.csv")[1]) == 2


def test_failed_publication_rolls_back_existing_and_new_files(monkeypatch, asymmetric, capsys):
    ds, cfg, out = asymmetric
    out.mkdir()
    for name in ("train", "val"):
        (out / f"{name}.csv").write_text(f"old {name}\n")
    real_replace = os.replace

    def replace(src, dst):
        if Path(src).name == "test.csv" and Path(src).parent.name.startswith(".split-"):
            raise OSError("cannot publish test.csv")
        return real_replace(src, dst)

    monkeypatch.setattr(sd, "os", SimpleNamespace(replace=replace))
    assert run(monkeypatch, ds, cfg, out) == 1
    assert "cannot publish test.csv" in capsys.readouterr().err
    assert {p.name: p.read_text() for p in out.iterdir()} == {"train.csv": "old train\n", "val.csv": "old val\n"}
