"""Point identity, cold start and feedback checks with a synthetic process only."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "verification"))
from autonomous_fixture import scope_files
from interval_analysis.interval_process_io import read_interval_process
from interval_analysis.segmentation import SegmentationPipeline
from spindle_power.autonomous import business, records, segmentation


EVENT = dict(machine_sn="synthetic", tool="D10Z3", material="A", program="O123", parameter_group="F600",
             event_id="cut1", part="part1", order=1, purpose="development")


def test_plan_without_power_preserves_source_ids_and_matches_interval_tool(tmp_path):
    context, nc, process, scope = scope_files(tmp_path)
    scope.unlink()
    rows = process.read_text(encoding="utf-8").splitlines()
    # Keep the original one-based source ids. The MRR column is deliberately wrong.
    for i in range(1, len(rows)):
        row = rows[i].split(maxsplit=8)
        row[0], row[5] = str(i), "0"
        rows[i] = " ".join(row)
    process.write_text("\n".join(rows), encoding="utf-8")
    a, meta = business.prepare(context, nc, process)
    original = read_interval_process(process)
    original["input_path_cumulative"] = original.s
    reference = SegmentationPipeline().run(original)
    points = reference.point_labels
    np.testing.assert_array_equal(a["source_index"], points.source_index + 1)
    np.testing.assert_array_equal(a["line"], points.line_no_raw + 1)
    np.testing.assert_array_equal(a["point_index0"], points.line_point_index)
    np.testing.assert_array_equal(a["path_mm"], points.path_end)
    np.testing.assert_array_equal(a["state_code"], points.state_code)
    np.testing.assert_array_equal(a["interval_id"], points.interval_id.str[3:].astype(int))
    assert set(a["state_code"][a["line"] == 5]) == {1, 2, 3, 4}
    assert set(a["state_code"][a["line"] == 6]) == {2, 3, 4, 5}
    np.testing.assert_array_equal(np.flatnonzero(a["steady_candidate"]), np.r_[207:233, 247:273])
    assert meta["segmentation"]["steady_candidate_points"] == 52
    assert meta["segmentation"]["interval_count"] == 13
    # Legacy whole-line annotations cannot add or remove candidate points.
    context.write_text(json.dumps(dict(records.read(context), steady_lines=[4, 5])), encoding="utf-8")
    legacy, _ = business.prepare(context, nc, process)
    np.testing.assert_array_equal(legacy["steady_candidate"], a["steady_candidate"])


def test_cutting_width_changes_within_one_nc_block(tmp_path):
    context, nc, process, _ = scope_files(tmp_path)
    rows = process.read_text(encoding="utf-8").splitlines()
    # On the 200 points of the same G1 command, ae changes from 0 to 1 to 0.
    for i in range(60, 140):
        row = rows[i + 1].split(maxsplit=8)
        row[3], row[5] = "1", "600"
        rows[i + 1] = " ".join(row)
    process.write_text("\n".join(rows), encoding="utf-8")
    a, _ = business.prepare(context, nc, process)
    line = a["line"] == 4
    np.testing.assert_array_equal(a["expected"][line], np.r_[np.zeros(60), np.ones(80), np.zeros(60)])
    assert a["steady_candidate"][100] and a["state_code"][100] == 2
    assert not a["steady_candidate"][line & ~a["expected"]].any()
    assert {0, 1, 2, 5} <= set(a["state_code"][line])
    assert (line & a["expected"] & ~a["steady_candidate"]).any()


def test_consecutive_points_cannot_cross_a_gap_record_or_visit(tmp_path):
    context, nc, process, scope = scope_files(tmp_path)
    a, meta = business.prepare(context, nc, process)
    obs = business.observe(a, meta, scope)
    expected = a["steady_candidate"] & (a["line"] == 6)
    for k in ("score", "spindle_stable", "residual"):
        mask = obs[k].copy()
        mask[220] = False
        np.testing.assert_array_equal(business.measured_steady(a, dict(obs, **{k: mask})), expected)
    # A change of line number alone must not turn a 26-point plateau into
    # two runs of 13 points below the minimum length.
    line = a["line"].copy()
    line[220:233] += 100
    np.testing.assert_array_equal(business.measured_steady(dict(a, line=line), obs), obs["steady"])
    for k in ("interval_id", "sequence_id", "execution_instance", "record_id", "command_rpm"):
        split = a[k].copy()
        split[220:233] += 1
        np.testing.assert_array_equal(business.measured_steady(dict(a, **{k: split}), obs), expected)
    invalid = dict(meta, projection=meta["projection"] + meta["projection"][:1])
    with pytest.raises(ValueError, match="duplicate"):
        business.observe(a, invalid, scope)


def test_repeated_physical_line_requires_original_visit_number(tmp_path):
    a, _ = business.prepare(*scope_files(tmp_path)[:3])
    line = a["line"].copy()
    line[line == 7] = 4
    revisited = dict(a, line=line)
    with pytest.raises(ValueError, match="execution_instance"):
        segmentation.segment_plan(revisited)
    revisited["execution_instance"] = (a["line"] == 7).astype(np.int64)
    labels, _ = segmentation.segment_plan(revisited)
    np.testing.assert_array_equal(labels["state_code"], a["state_code"])
    with pytest.raises(ValueError, match="path_mm"):
        segmentation.segment_plan(dict(a, path_mm=np.zeros_like(a["path_mm"])))
    with pytest.raises(ValueError, match="line_point_index"):
        segmentation.segment_plan(dict(a, point_index0=np.zeros_like(a["point_index0"])))


def test_recomputed_plan_and_feedback_reject_resealed_masks(tmp_path):
    context, nc, process, scope = scope_files(tmp_path)
    a, meta = business.prepare(context, nc, process)
    sha = records.plan_packet(tmp_path, EVENT, a, meta)
    entry, verified = records.plan(tmp_path / "plan.json", sha)
    for key in ("state_code", "steady_candidate", "review_required", "interval_id"):
        forged = a[key].copy()
        forged[200] = not forged[200] if forged.dtype.kind == "b" else 2
        if key == "interval_id":
            forged[200] = 42
        changed = records.plan_packet(tmp_path / key, EVENT, dict(a, **{key: forged}), meta)
        with pytest.raises(ValueError, match=key):
            records.plan(tmp_path / key / "plan.json", changed)
    with pytest.raises(ValueError, match="metadata"):
        segmentation.verify_plan(a, dict(meta, segmentation={}))
    obs = business.observe(verified, meta, scope)
    obs["steady"] = a["expected"].copy()
    feedback = records.feedback_packet(tmp_path, sha, obs, dict.fromkeys(records.QUALITY, True),
                                       records.file_sha256(scope))
    with pytest.raises(ValueError, match="Feedback steady"):
        records.observation(tmp_path / "feedback.json", feedback, entry, verified)


def test_plan_csv_matches_gui_contract_before_prediction(tmp_path):
    context, nc, process, scope = scope_files(tmp_path)
    scope.unlink()
    text = process.read_text(encoding="utf-8").replace(" 0.1 6000 ", " 0.100000 6000 ", 1)
    process.write_text(text, encoding="utf-8")
    a, meta = business.prepare(context, nc, process)
    out = tmp_path / "plan" / "ProcessInfo.csv"
    assert business.export_plan_csv(process, a, meta, out) == records.file_sha256(out)
    assert out.read_bytes().startswith(b"\xef\xbb\xbf")
    with out.open(encoding="utf-8-sig", newline="") as stream:
        header, *rows = csv.reader(stream)
    assert header == ["N", "S(r/min)", "ap(mm)", "ae(mm)", "F(mm/min)", "s(mm)", "MRR(mm3/s)", "G", "state_code"]
    assert rows[0][5] == "0.100000"
    assert rows[207] == ["N5", "6000", "1", "1", "600", "20.8", "10", "G1 X4 F600", "2"]
    table = read_interval_process(out)
    np.testing.assert_array_equal(table.line_no_raw + 1, a["line"])
    np.testing.assert_array_equal(table.s, a["path_mm"])
    np.testing.assert_array_equal(table.source_state_code, a["state_code"])
    assert list(out.parent.iterdir()) == [out]
    with pytest.raises(FileExistsError):
        business.export_plan_csv(process, a, meta, out)
    bad = out.with_name("invalid.csv")
    with pytest.raises(ValueError, match="source_sequence"):
        business.export_plan_csv(process, dict(a, source_index=a["source_index"][::-1]), meta, bad)
    process.write_text(text + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Process file changed"):
        business.export_plan_csv(process, a, meta, bad)
    assert not bad.exists()
