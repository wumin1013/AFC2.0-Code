"""All process files, signals and checksums are synthetic."""
import io
import json
from pathlib import Path
import struct
import sys
import zipfile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "verification"))
from fixture_raw_v2 import digital_fixture, make_batch, make_digital
from spindle_power.autonomous import business
from spindle_power.autonomous.digital import read_digital
from spindle_power.load_prediction.feed_samples import extract_measured_feed
from spindle_power.load_prediction.measurement import read_measurement


def test_plan_reads_no_signals_and_xml_binds_tool(tmp_path):
    directory = make_digital(tmp_path) / "9990001"
    for path in directory.rglob("*.spl"):
        path.unlink()
    result = read_digital(directory, observe=False)
    assert result["measurement"] is result["source_sha256"] is None
    assert result["machine_sn"] == "SYNTHETIC" and result["sample_id"] == "9990001"
    assert result["acquired_at"] == "2026-12-07T16:05:32+08:00"
    assert result["context"]["tool"] == dict(name="D10Z3", diameter_mm=10, flutes=3)
    assert result["context"]["workpiece"]["material"] == "6061铝"
    assert result["nc"].name == "O123.NC" and result["process"].name == "O123.txt"
    with pytest.raises(ValueError, match="Missing sample file"):
        read_digital(directory)


@pytest.mark.parametrize("business_file", ["O123.NC", "O123.txt", "process_info.xml"])
def test_plan_rejects_signal_as_business_file(tmp_path, business_file):
    directory = digital_fixture(tmp_path)
    doc = directory / "description.xml"
    xml = doc.read_text(encoding="utf-8").replace(business_file, "slut0_ch1.spl", 1)
    doc.write_text(xml, encoding="utf-8")
    with pytest.raises(ValueError, match="business file"):
        read_digital(directory, observe=False)


def test_plan_rejects_signal_alias_even_with_xml_extension(tmp_path):
    directory = digital_fixture(tmp_path)
    doc = directory / "description.xml"
    xml = doc.read_text(encoding="utf-8").replace("slut0_ch1.spl", "PROCESS_INFO.XML", 1)
    doc.write_text(xml, encoding="utf-8")
    with pytest.raises(ValueError, match="reused signal path"):
        read_digital(directory, observe=False)


def test_digital_measurement_and_synthetic_alignment(tmp_path):
    directory = digital_fixture(tmp_path)
    data = read_digital(directory)
    record = data["measurement"]
    assert len(record.time_s) == 3201 and len(record.metadata["channels"]) == 13
    assert record.time_s[-1] == 3.2 and record.valid.all()
    assert record.values["command_x_mm"][0] == -19 and record.values["command_x_mm"][-1] == 13
    assert record.values["spindle_power_w"].max() == 550
    np.testing.assert_array_equal(record.values["spindle_speed_rpm"], 6000.)
    feed, valid, source = extract_measured_feed(record)
    assert source == "actual_axis_velocity_norm" and valid.all()
    np.testing.assert_array_equal(feed, 600.)
    a, meta = business.prepare(data["context"], data["nc"], data["process"])
    audit = {}
    measured = business.observe(a, meta, record, audit=audit)
    assert audit["measurement_line_offset"] == 0
    np.testing.assert_allclose(audit["position_offset_mm"], [1, 2, 3], atol=.02)
    assert measured["steady"].sum() == 52 and measured["residual"].sum() == 80


def test_archived_idle_measurement_does_not_require_nc(tmp_path):
    directory = digital_fixture(tmp_path / "777", idle=True)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for path in directory.rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(tmp_path).as_posix())
    with zipfile.ZipFile(buf) as archive:
        folder = zipfile.Path(archive, "777/")
        data = read_digital(folder, options={"idle": True})
    assert data["nc"] is data["process"] is None
    assert len(data["measurement"].time_s) == 9000
    assert data["measurement"].values["spindle_power_w"].min() == -500
    assert data["source_sha256"] == read_digital(directory, options={"idle": True})["source_sha256"]
    with pytest.raises(ValueError, match="GCode"):
        read_digital(directory)


@pytest.mark.parametrize("kind,reason", [("header", "header"), ("length", "count"),
                                          ("checksum", "checksum"), ("lines", "line sequence")])
def test_spl_corruption_is_not_dropped(tmp_path, kind, reason):
    directory = digital_fixture(tmp_path)
    path = directory / "output/slut0_ch13.spl"
    raw = bytearray(path.read_bytes())
    if kind == "header":
        raw[0] ^= 1
    elif kind == "length":
        del raw[-8:]
    elif kind == "checksum":
        raw[-1] ^= 1
    else:
        raw[272] ^= 1
        struct.pack_into("<I", raw, 268, sum(raw[272:]) & 0xffffffff)
    path.write_bytes(raw)
    with pytest.raises(ValueError, match=reason):
        read_digital(directory)


@pytest.mark.parametrize("before,after,reason", [
    ("O123.NC", "../O123.NC", "filename"),
    ('SampleRate="1000"', 'SampleRate="2000"', "SampleRate"),
    ('SN="SYNTHETIC"', 'SN="OTHER"', "SN"),
    ('Name="X轴实际速度"', 'Name="X轴指令位置"', "Unsupported SPL channel"),
])
def test_xml_does_not_silently_rebind_channels(tmp_path, before, after, reason):
    directory = digital_fixture(tmp_path)
    doc = directory / "description.xml"
    doc.write_text(doc.read_text(encoding="utf-8").replace(before, after, 1), encoding="utf-8")
    with pytest.raises(ValueError, match=reason):
        read_digital(directory)


def test_raw_batch_distinct_files_and_chronology(tmp_path):
    folder = make_batch(tmp_path)
    cfg = json.loads((folder / "afc_raw.json").read_text(encoding="utf-8"))
    assert cfg["synthetic"] and cfg["mode"] == "build"
    samples = cfg["samples"]
    assert [samples[k]["idle_role"] for k in ("idle1", "idle2")] == ["train", "validation"]
    assert [samples[k]["event"]["order"] for k in ("round1", "round2", "round3")] == [3, 4, 5]
    assert len({p.read_bytes() for p in folder.glob("*/*.csv")}) == 5
    for name in ("idle1", "idle2"):
        record = read_measurement(folder / name / "idle.csv")
        assert len(record.time_s) == 9000 and record.valid.all()
