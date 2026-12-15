"""Synthetic packets only. No Torch, NumPy or Jishu client needed by the parser."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "jishu" / "import_spindle_v2.py"
sys.path.insert(0, str(SCRIPT.parent))
from import_spindle_v2 import process_samples


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _index(folder, index):
    data = json.dumps(index, ensure_ascii=False).encode("utf-8")
    (folder / "afc_v2.json").write_bytes(data)
    return {"index_sha256": _hash(data)}


def _dataset(folder):
    files = {"jobs/pre.json": b'{"plan":"plan.json"}', "jobs/update.json": b"{}",
             "工况/历史/models/parent.pt": b"not a serialized model\x00",
             "工况/计划/plan.npz": b"\x00" * (1024 * 1024 + 3)}
    for name, data in files.items():
        path = folder / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
    (folder / "unlisted.json").write_bytes(b"{}")
    (folder / "extra.py").write_bytes(b"raise RuntimeError")
    jobs = [dict(mode=mode, path=path, sha256=_hash(files[path]))
            for mode, path in (("predict", "jobs/pre.json"), ("update", "jobs/update.json"))]
    return dict(schema="afc.autonomous_input.2", synthetic=True, jobs=jobs,
                files={name: _hash(data) for name, data in files.items()})


@pytest.mark.parametrize("wrapped", [False, True])
def test_standalone_parser_and_exact_copy(tmp_path, wrapped):
    src, out = tmp_path / "input", tmp_path / "output"
    folder = src / "数据集" if wrapped else src
    index = _dataset(folder)
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(dict(params=_index(folder, index), sample_files=["extra.py"])), encoding="utf-8")
    env = dict(os.environ, PARSE_CONFIG_PATH=str(cfg), INPUT_DIR=str(src), OUTPUT_DIR=str(out))
    subprocess.run([sys.executable, "-I", "-S", "-B", str(SCRIPT)], cwd=tmp_path, env=env, check=True)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["synthetic"] is True and manifest["sample_count"] == 2
    assert manifest["index_sha256"] == _hash((folder / "afc_v2.json").read_bytes())
    assert manifest["samples"] == [
        dict(record_id="job-000001", file="jobs/pre.json", mode="predict"),
        dict(record_id="job-000002", file="jobs/update.json", mode="update")]
    assert {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()} == {
        *index["files"], "manifest.json"}
    for name, sha in index["files"].items():
        assert _hash((out / name).read_bytes()) == sha


@pytest.mark.parametrize("invalid", [
    "../other.pt", "/other.pt", r"C:\other.pt", r"data\other.json", "a//b.json",
    "a/./b.json", "a/../b.json", "other.py", "manifest.json", "afc_v2.json", "a:b.pt",
])
def test_forbidden_paths(tmp_path, invalid):
    src, out = tmp_path / "input", tmp_path / "output"
    index = _dataset(src)
    index["files"][invalid] = "0" * 64
    with pytest.raises(ValueError, match="relative"):
        process_samples(src, out, _index(src, index))
    assert not out.exists()


@pytest.mark.parametrize("issue", ["index", "job", "file", "schema", "synthetic", "duplicate_job", "mode"])
def test_invalid_packet_does_not_publish_partial_data(tmp_path, issue):
    src, out = tmp_path / "input", tmp_path / "output"
    index = _dataset(src)
    if issue == "job":
        index["jobs"][0]["sha256"] = "0" * 64
    if issue == "schema":
        index["schema"] = "old"
    if issue == "synthetic":
        index["synthetic"] = 1
    if issue == "duplicate_job":
        index["jobs"].append(index["jobs"][0])
    if issue == "mode":
        index["jobs"][0]["mode"] = "unknown"
    params = _index(src, index)
    if issue == "index":
        params["index_sha256"] = "0" * 64
    if issue == "file":
        (src / "工况/计划/plan.npz").write_bytes(b"changed")
    with pytest.raises(ValueError):
        process_samples(src, out, params)
    assert not out.exists() or not any(out.iterdir())


def test_reject_duplicate_indexes_and_nonempty_output(tmp_path):
    src, out = tmp_path / "input", tmp_path / "output"
    index = _dataset(src)
    index["synthetic"] = False
    params = _index(src, index)
    manifest = process_samples(src, out, params)
    assert manifest["synthetic"] is False
    with pytest.raises(ValueError, match="empty"):
        process_samples(src, out, params)
    _index(src / "jobs", index)
    with pytest.raises(ValueError, match="exactly one"):
        process_samples(src, tmp_path / "other", params)


def test_reject_linked_file_even_with_identical_hash(tmp_path):
    src = tmp_path / "input"
    index = _dataset(src)
    os.link(src / "jobs/pre.json", tmp_path / "alias.json")
    with pytest.raises(ValueError, match="Links"):
        process_samples(src, tmp_path / "out", _index(src, index))
