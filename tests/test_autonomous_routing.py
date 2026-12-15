"""Synthetic programmed-parameter changes, no production models or data."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/verification"))
from autonomous_fixture import scope_files
from verify_autonomous_spindle import Demo, POLICY, QUALITY, prepare_job, reference
from spindle_power.autonomous import business, decisions, records, versions


@pytest.mark.parametrize("commands", [
    [(600, 6000)], [(2400, 6000)], [(600, 5000)], [(600, 6000), (3000, 8000)],
])
def test_selection_uses_same_condition_shared_version(commands):
    features = np.array([[1., 2., f, s, 10., 3.] for f, s in commands])
    a = dict(features=features, feature_valid=np.ones(len(features), bool),
             expected=np.ones(len(features), bool))
    state = records.empty_machine("SN", POLICY)
    entry = dict(condition="tool+material", route="new", event=dict(
        machine_sn="SN", tool="D10Z3", material="synthetic", program="D", order=7,
        part="piece", purpose="development"),
        metadata=dict(nc_file_sha256="new-nc", diameter_mm=10, teeth=3))
    c = records.condition_for(state, entry)
    c.update(active={"old": "private"}, shared="shared", initial="initial")
    state["conditions"][entry["condition"]] = c
    state["versions"]["shared"] = dict(scopes=[[3, 0]])
    active = decisions.selection(state, entry, a)["active"]
    assert active == "shared"
    assert state["versions"]["shared"]["scopes"] == [[3, 0]]
    assert versions.current(state, c, "old", [[3, 0]]) == "private"

    changed = dict(entry, condition="other", event=dict(entry["event"], material="other"))
    other = decisions.selection(state, changed, a)
    assert other["active"] is None
    with pytest.raises(ValueError, match="Wrong machine"):
        decisions.selection(state, dict(entry, event=dict(entry["event"], machine_sn="other")), a)
    with pytest.raises(ValueError, match="Tool geometry"):
        decisions.selection(state, dict(entry, metadata=dict(entry["metadata"], teeth=4)), a)
    a["feature_valid"][:] = False
    assert decisions.selection(state, entry, a)["active"] is None


def test_new_parameter_route_does_not_reuse_position_memory():
    a = dict(line=np.array([5]), segment_mm=np.array([1.]), execution_instance=np.array([0]),
             feature_valid=np.array([True]))

    def entry(route, order):
        return dict(condition="tool+material", route=route, event=dict(tool_session="T1", order=order),
                    metadata=dict(nc_file_sha256="nc", process_file_sha256="process"))

    history = [dict(**a, entry=entry("F600", i), residual=a["feature_valid"], e=np.array([8.]))
               for i in (1, 2)]
    memory = versions.replay_memory(history, "w")
    package = dict(profile=dict(autonomous=dict(weights="w", memory=memory)))
    assert versions.offsets(package, entry("F600", 3), a).item() == 8.
    assert versions.offsets(package, entry("F2400", 3), a).item() == 0.


def test_new_speed_forecast_validation_update_and_replay(tmp_path):
    demo = Demo(tmp_path)
    demo.calibrate()
    for i in (2, 3, 4):
        row = prepare_job(tmp_path, i)
        first = demo.invoke("update", str(i), **demo.score(row, str(i), None))
    demo.accept(first, "select-initial")
    parent = demo.history

    # A different spindle speed changes the planned cell, not the tool/material.
    job = tmp_path / "new-speed"
    context, nc, process, csv = scope_files(job, rpm=5000.)
    a, meta = business.prepare(context, nc, process)
    event = dict(first["event"], order=5, event_id="new", part="P5", parameter_group="F600S5000")
    plan_sha = records.plan_packet(job, event, a, meta)
    obs = business.observe(a, meta, csv)
    records.feedback_packet(job, plan_sha, obs, QUALITY, records.file_sha256(csv))
    row = dict(plan=reference(job / "plan.json"), feedback=reference(job / "feedback.json"))
    sealed = demo.score(row, "new", demo.active)
    forecast = records.read(sealed["forecast"]["path"])
    validation = records.read(sealed["validation"]["path"])
    assert forecast["binding"] == validation["binding"]
    assert forecast["binding"]["selection"]["active"] == demo.active
    assert "parameter_coverage" not in forecast["binding"]
    score = validation["assessment"]
    assert score["qualified"] and np.isfinite(score["scores"][demo.active]["mae"])
    assert records.file_sha256(parent["path"]) == parent["sha256"]

    live = demo.invoke("update", "live", **sealed)
    assert "parameter_coverage" not in live and live["released"]
    assert live["proposal"]["required"] == {first["route"]: event["program"]}
    assert not {"init", "Ap"} & live["proposal"]["candidates"].keys()
    assert demo.state["versions"][demo.active]["scopes"] == [[3, 0]]
    offline = Demo(tmp_path)
    offline.history = parent
    replay = offline.invoke("replay", "offline", rounds=[row])["replay"][0]
    assert "parameter_coverage" not in replay and replay["selection"] == live["selection"]
    assert replay["evaluation"] == live["evaluation"]
