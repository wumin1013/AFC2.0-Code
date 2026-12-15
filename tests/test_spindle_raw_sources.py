"""Raw ZIP handling is independent of signal decoding or training."""
import io
from pathlib import Path
import stat
import sys
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "jishu"))
import raw_sources
from raw_sources import discover, raw_root


def _zip(entries):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, value in entries.items():
            archive.writestr(name, value)
    return out.getvalue()


def _local(folder):
    folder.mkdir(parents=True)
    for file in ("O123.NC", "O123.txt", "工况信息.json"):
        (folder / file).write_bytes(b"{}")
    scope = folder / "实测数据" / "R01" / "scope.csv"
    scope.parent.mkdir(parents=True)
    scope.write_bytes(b"<SmplInfo>,0,1000\n<ChannelInfo>,0,0\n")
    return scope


def test_in_place_local_scope_and_receipts(tmp_path):
    job = tmp_path.joinpath(*["d"] * 25, "local")
    scope = _local(job)
    idle = tmp_path / "idle"
    idle.mkdir()
    (idle / "idle.CSV").write_text(scope.read_text(encoding="utf-8"), encoding="utf-16")
    (tmp_path / "receipt.json").write_text("{}", encoding="utf-8")
    (tmp_path / "ProcessInfo.csv").write_bytes(b"N,ap,ae,F")
    with raw_root(tmp_path) as root:
        assert root == tmp_path
        assert set(discover(root)) == {job, idle}
    assert scope.is_file()


def test_zip_of_raw_zips_and_mixed_inputs(tmp_path):
    _local(tmp_path / "local")
    digital = {"samples/123/description.xml": b"<Sample/>", "samples/123/input/one.NC": b"NC",
               "samples/123/output/current.SPL": b"measurement", "samples/123/input/two.NC": b"NC2"}
    opaque = _zip({"../never_opened": b"PT container"})
    top = _zip({"x/part.zip": _zip(digital), "x/model.pt": opaque, "x/other.json": "{}"})
    (tmp_path / "group.zip").write_bytes(top)
    (tmp_path / "567.ZIP").write_bytes(_zip({"description.xml": b"<Sample/>"}))
    with raw_root(tmp_path) as root:
        assert root != tmp_path
        assert {p.name for p in discover(root)} == {"123", "567", "local"}
        assert next(root.rglob("model.pt")).read_bytes() == opaque
        assert next(root.rglob("current.SPL")).read_bytes() == b"measurement"
        assert not list(root.rglob("*.zip"))
    assert not root.exists() and (tmp_path / "group.zip").read_bytes() == top


def test_prediction_never_opens_measurements(tmp_path, monkeypatch):
    path = tmp_path / "sample.zip"
    path.write_bytes(_zip({"one/description.xml": b"x", "one/input/X.SPL": b"x", "two/idle.csv": b"x"}))
    original = zipfile.ZipFile.open

    def guard(archive, item, *args, **kwargs):
        assert not item.filename.casefold().endswith((".csv", ".spl"))
        return original(archive, item, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", guard)
    with raw_root(path, prediction=True) as root:
        assert [p.name for p in discover(root, prediction=True)] == ["one"]
        assert [p.name for p in root.rglob("*") if p.is_file()] == ["description.xml"]
    local = tmp_path / "local"
    _local(local)
    (local / "extra.csv").write_bytes(b"x")
    monkeypatch.setattr(raw_sources, "_scope", lambda _: pytest.fail("Read a Scope CSV"))
    with raw_root(local, prediction=True) as root:
        assert discover(root, prediction=True) == [local]


@pytest.mark.parametrize("cfg", ['{"mode":"predict"}', '{"mode":"prepare","observe":false}'])
def test_task_hidden_in_nested_zip_prevents_early_signal_reads(tmp_path, monkeypatch, cfg):
    path = tmp_path / "sample.zip"
    part = _zip({"output/current.spl": b"corrupt", "description.xml": b"x", "afc_raw.json": cfg})
    path.write_bytes(_zip({"first/idle.CSV": b"corrupt", "latest.zip": part}))
    old_open = zipfile.ZipFile.open

    def guard(archive, item, *args, **kwargs):
        assert not item.filename.casefold().endswith((".csv", ".spl"))
        return old_open(archive, item, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "open", guard)
    with raw_root(path) as root:
        assert [p.name for p in discover(root)] == ["latest"]
        assert {p.name for p in root.rglob("*") if p.is_file()} == {"description.xml", "afc_raw.json"}


@pytest.mark.parametrize("entry", ["../../outside", "a/../b", "D:/folder/file", "C:relative",
                                   "/root", "a//b", "a/file:stream", "a/b.", "a/b ", "NUL.txt", r"a\..\b"])
def test_unsafe_nested_zip_names(tmp_path, entry):
    path = tmp_path / "bundle.zip"
    path.write_bytes(_zip({"source.zip": _zip({entry: b"x"})}))
    with pytest.raises(ValueError, match="Unsafe"):
        with raw_root(path):
            pytest.fail("Unsafe name accepted")


@pytest.mark.parametrize("names", [("a/one", "A/two"), ("a/file", "a/FILE"), ("a", "a/b")])
def test_case_and_type_conflicts(tmp_path, names):
    path = tmp_path / "bundle.zip"
    path.write_bytes(_zip(dict.fromkeys(names, b"x")))
    with pytest.raises(ValueError, match="collide"):
        with raw_root(path):
            pytest.fail("Name collision accepted")


def test_reject_links_in_source_or_archive(tmp_path):
    path = tmp_path / "bundle.zip"
    link = zipfile.ZipInfo("link")
    link.create_system = 3
    link.external_attr = (stat.S_IFLNK | 0o777) << 16
    path.write_bytes(_zip({link: b"elsewhere"}))
    with pytest.raises(ValueError, match="Unsafe ZIP"):
        with raw_root(path):
            pytest.fail("ZIP link accepted")
    (tmp_path / "alias").hardlink_to(path)
    with pytest.raises(ValueError, match="Links"):
        with raw_root(tmp_path):
            pytest.fail("Hard link accepted")


def test_shared_nested_budget_and_depth(tmp_path, monkeypatch):
    path = tmp_path / "bundle.zip"
    part = _zip({"oversized.txt": b"x" * 5000})
    path.write_bytes(_zip({"sub.zip": part}))
    monkeypatch.setattr(raw_sources, "MAX_TOTAL_BYTES", len(part) + 4999)
    with pytest.raises(ValueError, match="expansion limit"):
        with raw_root(path):
            pytest.fail("Aggregate limit ignored")
    monkeypatch.setattr(raw_sources, "MAX_ZIP_DEPTH", 1)
    with pytest.raises(ValueError, match="nesting limit"):
        with raw_root(path):
            pytest.fail("Nesting limit ignored")


def test_incomplete_jobs_are_not_dropped(tmp_path):
    (tmp_path / "one.nc").touch()
    with pytest.raises(ValueError, match="Missing.*one.nc"):
        discover(tmp_path)
    (tmp_path / "two.NC").touch()
    with pytest.raises(ValueError, match="Multiple NC.*one.nc.*two.NC"):
        discover(tmp_path)
