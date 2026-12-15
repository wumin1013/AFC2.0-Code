"""Raw parser in the same isolated, NumPy/pandas-only form used on Jishu."""
from pathlib import Path
import json
import os
import subprocess
import sys
import zipfile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts/jishu"), str(ROOT / "scripts/verification"), str(ROOT / "src")]
from autonomous_fixture import scope_files
from build_spindle_parser import build
from fixture_raw_v2 import make_digital
from import_spindle_v2 import process_samples
from parser_filters import median_filter, savgol_filter
from spindle_power.autonomous import records


def test_packaged_parser_uses_no_training_dependencies(tmp_path):
    src = make_digital(tmp_path / "source")
    native = tmp_path / "local"
    ref = process_samples(src, native, {})
    archive = tmp_path / "samples.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for file in src.rglob("*"):
            if file.is_file():
                z.write(file, "samples/" + file.relative_to(src).as_posix())
    bundle = tmp_path / "parser.py"
    assert build(bundle) == build(tmp_path / "second.py")
    out, cfg = tmp_path / "parsed", tmp_path / "config.json"
    out.mkdir()
    mount = out.stat().st_ino
    cfg.write_text('{"params":{}}', encoding="utf-8")
    env = dict(os.environ, PARSE_CONFIG_PATH=str(cfg), INPUT_DIR=str(archive), OUTPUT_DIR=str(out))
    code = """
import runpy, sys
class Reject:
    def find_spec(self, name, *args):
        if name.split('.')[0] in ('torch', 'scipy'):
            raise ImportError(name)
sys.meta_path.insert(0, Reject())
runpy.run_path(sys.argv[1], run_name='__main__')
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", code, str(bundle)],
                   cwd=tmp_path, env=env, check=True)
    assert records.read(out / "manifest.json") == ref
    assert out.stat().st_ino == mount
    audit = records.read(out / ref["samples"][0]["file"])
    assert audit["points"] == 320 and audit["segmentation"]["interval_count"] == 13
    assert audit["steady"] == 52 and audit["alignment"]["aligned_cutting_points"] == 80
    assert len(audit["acquisition"]["channels"]) == 13
    for p in native.rglob("*"):
        if p.is_file():
            assert p.read_bytes() == (out / p.relative_to(native)).read_bytes()


@pytest.mark.parametrize("window", [5, 11, 41, 101])
def test_numpy_speed_matches_scipy(window):
    from scipy import ndimage, signal
    x = np.random.default_rng(79).normal(3000, 200, 270)
    raw = median_filter(x, 3)
    np.testing.assert_array_equal(raw, ndimage.median_filter(x, size=3))
    y = savgol_filter(raw, window, 2)
    ref = signal.savgol_filter(raw, window, 2)
    np.testing.assert_allclose(y, ref, rtol=1e-10, atol=1e-8)
    np.testing.assert_allclose(savgol_filter(y, window, 2, 1, .001),
                               signal.savgol_filter(ref, window, 2, 1, .001), rtol=1e-8, atol=1e-6)


def test_raw_prepare_cannot_imply_review_or_forge_a_job(tmp_path):
    raw = tmp_path / "raw"
    _, _, _, csv = scope_files(raw)
    output = tmp_path / "prepared"
    manifest = process_samples(raw, output, {})
    item, = manifest["samples"]
    assert item["mode"] == "prepare" and not (output / "jobs").exists()
    audit = records.read(output / item["file"])
    assert set(audit["missing"]) == {"machine_sn", "part", "purpose", "quality", "order", "tool", "material"}
    assert audit["quality"] == {}
    csv.write_bytes(b"not a measurement")
    entry = process_samples(raw, tmp_path / "unseen", {"raw_json": '{"observe":false}'})
    assert "feedback" not in records.read(tmp_path / "unseen" / entry["samples"][0]["file"])["job"]
    with pytest.raises(ValueError, match="supply event"):
        process_samples(raw, tmp_path / "failed", {"mode": "build"})
    assert not (tmp_path / "failed/manifest.json").exists()
    (raw / "afc_v2.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="index_sha256"):
        process_samples(raw, tmp_path / "mixed", {})


def test_sample_rejects_different_machine_and_incomplete_quality(tmp_path):
    folder = make_digital(tmp_path / "digital")
    config = folder / "afc_raw.json"
    opts = json.loads(config.read_text(encoding="utf-8"))
    opts["machine_sn"] = "OTHER"
    config.write_text(json.dumps(opts), encoding="utf-8")
    with pytest.raises(ValueError, match="Machine SN"):
        process_samples(folder, tmp_path / "out", {})
    opts["machine_sn"] = "SYNTHETIC"
    opts["quality"].pop("no_alarm")
    config.write_text(json.dumps(opts), encoding="utf-8")
    with pytest.raises(ValueError, match="no_alarm"):
        process_samples(folder, tmp_path / "out2", {})
