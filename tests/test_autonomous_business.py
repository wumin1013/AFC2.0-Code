"""Through the local Scope reader, whole-sequence model and RG writer, on synthetic data."""
from pathlib import Path
import json
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "verification"))
from spindle_power.autonomous import business
from spindle_power.spindle_runtime.package import file_sha256, load_package, save_package
from spindle_power.spindle_runtime.sequence_request import prepare_sequence_request, predict_sequence_request
from autonomous_fixture import scope_files


def test_scope_alignment_reference_and_mrr(tmp_path):
    context, nc, process, csv = scope_files(tmp_path)
    arrays, meta = business.prepare(context, nc, process)
    assert arrays["expected"].sum() == arrays["feature_valid"].sum() == 80
    assert not {"measured_w", "rpm_measured", "feed_measured", "score"} & arrays.keys()
    obs = business.observe(arrays, meta, csv)
    mask = arrays["expected"]
    candidate = arrays["steady_candidate"]
    np.testing.assert_array_equal(obs["steady"], candidate)
    assert 0 < candidate.sum() < mask.sum()
    assert (arrays["state_code"][candidate] == 2).all()
    np.testing.assert_array_equal(obs["residual"], mask)
    np.testing.assert_array_equal(obs["reference_w"][mask], 200.)
    np.testing.assert_array_equal(obs["measured_w"][mask], np.repeat([500., 550.], 40))
    assert obs["score"].all() and (obs["idle_state"] == 0).any()
    np.testing.assert_array_equal(business.observe(arrays, dict(meta, steady_lines=[]), csv)["steady"], candidate)
    ramp = business.observe(arrays, meta, scope_files(tmp_path / "ramp", ramp=True)[-1])
    np.testing.assert_array_equal(ramp["steady"], candidate & (arrays["line"] == 6))
    np.testing.assert_array_equal(ramp["residual"], mask)
    np.testing.assert_array_equal(arrays["features"][mask, 2], 600.)
    with pytest.raises(ValueError, match="No reliable aligned"):
        business.observe(arrays, dict(meta, position_offset_mm=[0, 0, 0]), csv)


def test_no_fabricated_reference_or_actual_feed(tmp_path):
    context, nc, process, csv = scope_files(tmp_path)
    arrays, meta = business.prepare(context, nc, process)
    # Shaking idle platform, missing actual feed, stable cutting measurements.
    samples = csv.read_text(encoding="utf-8").replace("实际进给", "未知量").splitlines()
    samples = [line.replace(">,200.0,", ">,300.0,") if i % 2 else line for i, line in enumerate(samples)]
    csv.write_text("\n".join(samples), encoding="utf-8")
    obs = business.observe(arrays, meta, csv)
    assert obs["score"].all()
    assert np.isnan(obs["reference_w"]).all()
    assert np.isnan(obs["feed_measured"]).all()
    assert not obs["residual"].any() and not obs["steady"].any()


def test_record_and_operation_boundaries(tmp_path):
    context, nc, process, _ = scope_files(tmp_path)
    job = json.loads(context.read_text(encoding="utf-8"))
    job["records"] = [dict(first_line=4, last_line=5, operation=7), dict(first_line=6, last_line=7, operation=7)]
    context.write_text(json.dumps(job), encoding="utf-8")
    arrays, _ = business.prepare(context, nc, process)
    np.testing.assert_array_equal(arrays["record_id"], arrays["line"] >= 6)
    np.testing.assert_array_equal(arrays["operation"], 7)
    job["records"][0]["last_line"] = 6
    context.write_text(json.dumps(job), encoding="utf-8")
    with pytest.raises(ValueError, match="overlapping"):
        business.prepare(context, nc, process)


def test_bound_prediction_and_export(tmp_path):
    from test_autonomous_fit import synthetic_model

    context, nc, process, csv = scope_files(tmp_path)
    arrays, meta = business.prepare(context, nc, process)
    obs = business.observe(arrays, meta, csv)
    package = synthetic_model()
    path = tmp_path / "model.pt"
    sha = save_package(path, package["state"], package["profile"], package["base_component"])["sha256"]
    request, spec = prepare_sequence_request(context, nc, process, load_package(path)["profile"])
    original, valid, original_trace = predict_sequence_request(request, spec, path)
    assert valid.all()
    power, trace = business.infer(arrays, meta, path, arrays["feature_valid"] * 9.)
    expected = original.copy()
    expected[np.ix_(arrays["feature_valid"], [0, 1, 2, 4])] += 9.
    np.testing.assert_array_equal(power, expected)
    samples = trace["command_trace"]["samples"]
    assert samples[:65] == original_trace["command_trace"]["samples"][:65]
    assert samples[0]["kind"] == "startup" and len(samples) == 65 + len(power)
    np.testing.assert_array_equal([s["total_power_w"] for s in samples[65:]], power[:, 0])
    assert file_sha256(path) == sha
    with pytest.raises(ValueError, match="outside known"):
        business.infer(arrays, meta, path, np.ones(len(power)))

    out = tmp_path / "out"
    with pytest.raises(ValueError, match="Command trace differs"):
        business.export(arrays, meta, original, trace, out, process_path=process)
    status = business.export(arrays, meta, power, trace, out, obs, process_path=process)
    assert status["status"] == "completed" and status["process_rows"] == len(power)
    assert status["optimization_interval_count"] > 0
    for name in ("sampledata.rg", "processinfo.csv"):
        assert file_sha256(out / name) == status["outputs"][name]["sha256"]
    result = json.loads((out / "prediction.json").read_text(encoding="utf-8"))
    assert "parameter_coverage" not in result["metadata"]
    assert [r["base_is_extrapolation"] for r in result["rows"]] == trace["row_base_is_extrapolation"]
    assert [r["state_code"] for r in result["rows"]] == arrays["state_code"].tolist()
    assert result["rows"][200]["measured_w"] == 500.
    assert result["command_trace"] == trace["command_trace"]
    with pytest.raises(FileExistsError):
        business.export(arrays, meta, power, trace, out, process_path=process)
    process.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="Process file changed"):
        business.export(arrays, meta, power, trace, tmp_path / "other", process_path=process)
