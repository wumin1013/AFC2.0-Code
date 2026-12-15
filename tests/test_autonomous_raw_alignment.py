"""Synthetic command-domain checks for the local raw measurement adapter."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "verification"))
from autonomous_fixture import scope_files
from spindle_power.autonomous import business, records
from spindle_power.load_prediction.measurement import read_measurement


def _job(root):
    context, nc, process, csv = scope_files(root)
    return json.loads(context.read_text(encoding="utf-8")), nc, process, read_measurement(csv)


@pytest.mark.parametrize("base", [0, 1])
def test_line_base_and_shift_from_command_only(tmp_path, base):
    context, nc, process, record = _job(tmp_path)
    del context["measurement_line_offset"], context["position_offset_mm"]
    context["name"] = "铝合金"
    arrays, meta = business.prepare(context, nc, process)
    assert meta["context_file_sha256"] == records.digest(dict(reversed(list(context.items()))))
    record.values["program_line_raw"] += base
    record.values["command_y_mm"] -= 30.12345
    original = records.encode(meta)
    audit = {}
    obs = business.observe(arrays, meta, record, audit=audit)
    assert audit["line_source"] == "program_line_raw"
    assert audit["measurement_line_offset"] == 1 - base
    assert audit["aligned_points"] == 320 and audit["aligned_cutting_points"] == 80
    np.testing.assert_allclose(audit["position_offset_mm"], [1, -28.12345, 3])
    np.testing.assert_array_equal(obs["measured_w"][arrays["expected"]], np.repeat([500., 550.], 40))
    assert records.encode(meta) == original


def test_recorded_line_not_silently_replaced(tmp_path):
    context, nc, process, record = _job(tmp_path)
    arrays, meta = business.prepare(context, nc, process)
    with pytest.raises(ValueError, match="program_line_raw"):
        business.observe(arrays, dict(meta, measurement_line_offset=0), record)
    record.values["program_line_raw"] += 40
    with pytest.raises(ValueError, match="program_line_raw"):
        business.observe(arrays, meta, record)


def test_missing_line_uses_only_unique_command_projection(tmp_path):
    context, nc, process, record = _job(tmp_path)
    arrays, meta = business.prepare(context, nc, process)
    del record.values["program_line_raw"]
    record.values["actual_x_mm"] = record.values["command_x_mm"] + 5.
    audit = {}
    obs = business.observe(arrays, meta, record, audit)
    assert audit["line_source"] == "command_xyz_nc_order" and audit["measurement_line_offset"] is None
    assert audit["ambiguous_samples"] == 3 and audit["aligned_cutting_points"] == 78
    assert "program_line_raw" not in record.values and record.valid.all()
    assert not obs["score"][[199, 239, 279]].any()
    np.testing.assert_array_equal(obs["measured_w"][obs["residual"]], np.repeat([500., 550.], 39))
    with pytest.raises(ValueError, match="position_offset_mm"):
        business.observe(arrays, dict(meta, position_offset_mm=None), record)
    # Repeat the entire cutting geometry at distinct physical lines.
    repeated = [dict(x, line=x["line"] + 20) for x in meta["projection"] if x["line"] in (5, 6)]
    with pytest.raises(ValueError, match="No reliable aligned cutting"):
        business.observe(arrays, dict(meta, projection=meta["projection"] + repeated), record, audit)
    assert audit["aligned_points"] and audit["aligned_cutting_points"] == 0


def test_no_line_turns_calibrate_lateral_shift_and_exclude_gap(tmp_path):
    context, nc, process, record = _job(tmp_path)
    del context["position_offset_mm"]
    arrays, meta = business.prepare(context, nc, process)
    del record.values["program_line_raw"]
    y = record.values["command_y_mm"]
    x = record.values["command_x_mm"]
    y[2400:] = 2. + np.arange(len(y) - 2400) * .01
    x[2400:] = 5.
    for segment in meta["projection"]:
        if segment["line"] in (6, 7):
            segment.update(start_x_mm=4., end_x_mm=4., start_y_mm=4. * (segment["line"] - 6),
                           end_y_mm=4. * (segment["line"] - 5))
    record.valid[2140:2161] = False
    audit = {}
    obs = business.observe(arrays, meta, record, audit)
    np.testing.assert_allclose(audit["position_offset_mm"], [1., 2., 3.])
    assert 70 < audit["aligned_cutting_points"] < 80
    assert not obs["score"][213:216].any() and obs["score"][[210, 220, 270]].all()


def test_all_idle_is_not_a_cutting_alignment(tmp_path):
    context, nc, process, record = _job(tmp_path)
    arrays, meta = business.prepare(context, nc, process)
    record.valid &= record.values["program_line_raw"] == 3
    with pytest.raises(ValueError, match="No reliable aligned cutting"):
        business.observe(arrays, meta, record)
