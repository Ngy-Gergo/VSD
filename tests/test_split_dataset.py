import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import build_dataset, edit_json, png_bytes, read_csv
from src.dataset.dataset_common import OUTPUT_COLUMNS
from src.dataset import split_dataset as sd

FILES = ("train.csv", "val.csv", "test.csv", "split_summary.json")
ASYMMETRIC = [
    ("tr1", 30, 30), ("tr1", 50, 30), ("tr2", 70, 60), ("tr2", 70, 90),
    ("va", 40, 40), ("va", 40, 80), ("te", 90, 70), ("te", 110, 70),
]


def write_cfg(tmp_path, train, val, test, unused=None):
    path = tmp_path / "split.json"
    config = {"train": train, "val": val, "test": test}
    if unused is not None:
        config["unused"] = unused
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def run(monkeypatch, ds, cfg, out, *extra):
    monkeypatch.setattr(sys, "argv", ["split_dataset.py", "--dataset-dir", str(ds),
                                     "--split-config", str(cfg), "--output-dir", str(out), *extra])
    return sd.main()


def windows_dacl(path):
    """Read inheritance from the actual security descriptor, not POSIX mode bits."""
    import ctypes
    from ctypes import wintypes

    class ACL(ctypes.Structure):
        _fields_ = [("revision", wintypes.BYTE), ("reserved", wintypes.BYTE),
                    ("size", wintypes.WORD), ("ace_count", wintypes.WORD),
                    ("reserved2", wintypes.WORD)]

    api = ctypes.WinDLL("advapi32", use_last_error=True)
    pointer = ctypes.POINTER(ctypes.c_void_p)
    api.GetNamedSecurityInfoW.argtypes = [wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD,
                                          pointer, pointer, pointer, pointer, pointer]
    api.GetNamedSecurityInfoW.restype = wintypes.DWORD
    api.GetSecurityDescriptorControl.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.WORD),
                                                 ctypes.POINTER(wintypes.DWORD)]
    api.GetSecurityDescriptorControl.restype = wintypes.BOOL
    api.GetAce.argtypes = [ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(ctypes.c_void_p)]
    api.GetAce.restype = wintypes.BOOL
    api.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.LPWSTR)]
    api.ConvertSidToStringSidW.restype = wintypes.BOOL
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    kernel.LocalFree.restype = ctypes.c_void_p

    descriptor, dacl = ctypes.c_void_p(), ctypes.c_void_p()
    error = api.GetNamedSecurityInfoW(str(path), 1, 0x4, None, None, ctypes.byref(dacl), None,
                                     ctypes.byref(descriptor))  # SE_FILE_OBJECT, DACL_SECURITY_INFORMATION
    if error:
        raise ctypes.WinError(error)
    try:
        control, revision = wintypes.WORD(), wintypes.DWORD()
        if not api.GetSecurityDescriptorControl(descriptor, ctypes.byref(control), ctypes.byref(revision)):
            raise ctypes.WinError(ctypes.get_last_error())
        assert dacl.value, f"Missing DACL: {path}"
        entries = []
        for index in range(ctypes.cast(dacl, ctypes.POINTER(ACL)).contents.ace_count):
            ace = ctypes.c_void_p()
            if not api.GetAce(dacl, index, ctypes.byref(ace)):
                raise ctypes.WinError(ctypes.get_last_error())
            header = ctypes.cast(ace, ctypes.POINTER(wintypes.BYTE))
            trustee = None
            if header[0] == 0:  # ACCESS_ALLOWED_ACE: SID follows the header and access mask.
                sid = wintypes.LPWSTR()
                if not api.ConvertSidToStringSidW(ace.value + 8, ctypes.byref(sid)):
                    raise ctypes.WinError(ctypes.get_last_error())
                try:
                    trustee = sid.value
                finally:
                    kernel.LocalFree(ctypes.cast(sid, ctypes.c_void_p))
            entries.append((header[1], trustee))
        return control.value, entries
    finally:
        kernel.LocalFree(descriptor)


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
    assert summary == {"skipped_fully_visible_false": 0, "unused_models": [], "splits": {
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


@pytest.mark.skipif(sys.platform != "win32", reason="Windows DACL inheritance")
@pytest.mark.parametrize("publication", ["first", "replacement", "rollback"])
def test_split_publication_preserves_windows_acl_inheritance(monkeypatch, asymmetric, capsys, publication):
    ds, cfg, out = asymmetric
    # pytest's private temp ACL alone cannot distinguish normal mkdir from mkdtemp.
    # Add a recognizable inheritable reader grant only inside this test's scratch tree.
    subprocess.run(["icacls", str(out.parent), "/grant", "*S-1-5-11:(OI)(CI)(R)"],
                   check=True, capture_output=True)
    before = {name: f"old {name}\n".encode() for name in FILES}
    if publication != "first":
        out.mkdir()
        for name, content in before.items():
            (out / name).write_bytes(content)
    if publication == "rollback":
        real_replace = os.replace

        def replace(src, dst):
            if Path(dst) == out / "split_summary.json":
                raise OSError("cannot publish split_summary.json")
            return real_replace(src, dst)

        monkeypatch.setattr(sd, "os", SimpleNamespace(replace=replace))
    assert run(monkeypatch, ds, cfg, out) == int(publication == "rollback")
    if publication == "rollback":
        assert "cannot publish split_summary.json" in capsys.readouterr().err
        assert {name: (out / name).read_bytes() for name in FILES} == before
    else:
        assert json.loads((out / "split_summary.json").read_text())["splits"]["train"]["passes"] == 4
    assert sorted(path.name for path in out.iterdir()) == sorted(FILES)
    for path in [out, *(out / name for name in FILES)]:
        control, entries = windows_dacl(path)
        assert not control & 0x1000, f"Protected DACL: {path}"  # SE_DACL_PROTECTED
        assert any(flags & 0x10 and sid == "S-1-5-11" for flags, sid in entries), (
            f"Missing inherited Authenticated Users reader grant: {path}"  # INHERITED_ACE
        )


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
    ({"train": ["a"], "val": ["b"]}, ("missing: test", "unexpected: none")),
    ({"train": ["a"], "val": ["b"], "test": [], "extra": []}, ("unexpected: extra", "missing: none")),
    ({"train": ["a", "b"], "val": ["c"], "test": ["d"], "unused": ["ghost"]}, ("Unknown models", "ghost")),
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


def test_read_split_config_returns_assignments_and_sorted_unused(tmp_path):
    path = write_cfg(tmp_path, ["a"], ["b"], ["c"], ["e", "d"])
    assignments, unused = sd.read_split_config(path, set("abcde"))
    assert assignments == {"a": "train", "b": "val", "c": "test"}
    assert unused == ["d", "e"]
    assert sd.read_split_config(write_cfg(tmp_path, ["a"], ["b"], ["c"]), set("abc"))[1] == []


@pytest.fixture
def with_unused(dataset, tmp_path):
    specs = [(m, s, a) for m in "abcd" for s in (30, 40) for a in (30, 90)]
    specs += [("u", 30, 30), ("u", 40, 30), ("u", 50, 30, False)]
    build_dataset(dataset, specs)
    return dataset, write_cfg(tmp_path, ["a", "b"], ["c"], ["d"], ["u"]), tmp_path / "out"


def test_unused_models_are_in_no_split_and_not_counted_as_skipped(monkeypatch, with_unused):
    ds, cfg, out = with_unused
    assert run(monkeypatch, ds, cfg, out) == 0
    for name in ("train", "val", "test"):
        assert all(r["model_name"] != "u" for r in read_csv(out / f"{name}.csv")[1])
    summary = json.loads((out / "split_summary.json").read_text())
    assert summary["unused_models"] == ["u"]
    assert summary["skipped_fully_visible_false"] == 0
    assert all("u" not in counts["per_model"] for counts in summary["splits"].values())
    assert summary["splits"]["train"]["passes"] == 8


def test_broken_unused_pass_still_raises(monkeypatch, with_unused, capsys):
    ds, cfg, out = with_unused
    (ds / "u" / "speed_030_angle_30" / "frame_0003.png").unlink()
    assert run(monkeypatch, ds, cfg, out) == 1
    assert "Missing PNG" in capsys.readouterr().err
    assert not out.exists()


def test_visible_false_row_in_a_split_is_still_counted_with_unused_present(monkeypatch, dataset, tmp_path):
    specs = [("a", 30, 30), ("b", 30, 30), ("c", 30, 30), ("a", 50, 30, False), ("u", 50, 30, False)]
    build_dataset(dataset, specs)
    out = tmp_path / "out"
    assert run(monkeypatch, dataset, write_cfg(tmp_path, ["a"], ["b"], ["c"], ["u"]), out) == 0
    assert json.loads((out / "split_summary.json").read_text())["skipped_fully_visible_false"] == 1


@pytest.mark.parametrize("train,unused,fragment", [
    (["a", "b", "u"], ["u"], "more than once"),     # in both a split and unused
    (["a"], ["u"], "missing models"),        # b absent from every list
    (["a", "b"], ["u", "ghost"], "ghost"),   # unknown name inside unused
])
def test_unused_config_errors(monkeypatch, with_unused, capsys, tmp_path, train, unused, fragment):
    ds, _, out = with_unused
    assert run(monkeypatch, ds, write_cfg(tmp_path, train, ["c"], ["d"], unused), out) == 1
    assert fragment in capsys.readouterr().err
    assert not out.exists()


def test_real_split_configs_are_consistent():
    configs = Path(__file__).resolve().parents[1] / "configs"
    ten = json.loads((configs / "split_config.json").read_text(encoding="utf-8"))
    twenty = json.loads((configs / "split_config_20.json").read_text(encoding="utf-8"))
    assert set(ten["val"]) == set(twenty["val"]) and set(ten["test"]) == set(twenty["test"])
    assert not set(ten["train"]) & set(ten["unused"])
    assert set(twenty["train"]) == set(ten["train"]) | set(ten["unused"])
    assert twenty.get("unused", []) == []
    assert [len(ten[k]) for k in ("train", "val", "test")] == [6, 2, 2]
    assert [len(twenty[k]) for k in ("train", "val", "test")] == [16, 2, 2]
