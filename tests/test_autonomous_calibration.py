"""Whole-machine temporal holdouts and explicit selection on synthetic files."""
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "verification"))
from autonomous_fixture import scope_files
from test_autonomous_fit import POLICY, idle_file, synthetic_model
from spindle_power.autonomous import business, calibration, criteria, decisions, records, versions
from spindle_power.spindle_runtime.package import file_sha256, load_package


@pytest.fixture
def machine():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    p = dict(POLICY, version="synthetic", eta=.01, coverage=.95, isolated_parts=[], isolated_programs=[],
             T0=10., delta0=5., epsilon0=2., epsilon={"*": 2.})
    state = records.empty_machine("A", p)
    state.update(task_id="task", code="synthetic")
    try:
        yield state
    finally:
        torch.set_num_threads(old)


def files(folder, start=1, offset=0.):
    result = []
    for i, role in enumerate(("train", "validation")):
        path = folder / f"independent-{start + i}.npz"
        np.savez(path, **idle_file(offset + i))
        result.append(dict(machine_sn="A", independent=True, path=path, role=role,
                           sha256=file_sha256(path), order=start + i))
    return result


def initialize(folder, machine):
    receipt = calibration.begin(folder, machine, files(folder))
    assert receipt["status"] == "ready" and machine["base"] is None
    assert set(receipt["checks"]) == {"steady", "startup", "braking"}
    with pytest.raises(ValueError, match="stale"):
        calibration.select_base(folder, machine, "wrong")
    return calibration.select_base(folder, machine, receipt["id"])


def test_first_base_requires_explicit_selection_and_held_out_limit(machine, tmp_path):
    initial = initialize(tmp_path, machine)
    assert initial["snapshot"] in machine["snapshots"]
    assert machine["base"]["powers_w"] == [0., 200.]
    assert machine["order"] == 2
    with pytest.raises(ValueError, match="anomaly"):
        calibration.begin(tmp_path, machine, files(tmp_path, 3, 20.))
    machine["paused"] = ["steady"]
    with pytest.raises(ValueError, match="Duplicate"):
        calibration.begin(tmp_path, machine, files(tmp_path, 3, 0.))
    frozen = deepcopy(machine["base"])
    result = calibration.begin(tmp_path, machine, files(tmp_path, 3, 2.))
    assert result["status"] == "rejected"
    assert not result["checks"]["steady"] and machine["calibration"] is None
    assert machine["base"] == frozen and machine["paused"] == ["steady"]


def test_missing_limit_cannot_authorize(machine, tmp_path):
    del machine["policy"]["T0"]
    result = calibration.begin(tmp_path, machine, files(tmp_path))
    assert result["status"] == "rejected" and machine["order"] == 2
    assert machine["base"] is None and machine["calibration"] is None


@pytest.mark.parametrize("change", [
    {"machine_sn": "B"}, {"independent": False}, {"order": 2}, {"role": "validation"}, {"sha256": "0" * 64}
])
def test_bad_identity_or_order_never_consumes_an_event(machine, tmp_path, change):
    bad = files(tmp_path)
    bad[0].update(change)
    original = deepcopy(machine)
    with pytest.raises(ValueError):
        calibration.begin(tmp_path, machine, bad)
    assert machine == original


def _released_pair(folder, machine):
    """A record with one independently referenced line and one same-file line."""
    history = []
    for order in (3, 4):
        source = folder / f"input-{order}"
        ctx, nc, process, csv = scope_files(source, power=500. + order)
        a, meta = business.prepare(ctx, nc, process)
        obs = business.observe(a, meta, csv)
        obs["reference_w"][a["line"] == 5] = np.nan
        event = dict(event_id=f"e{order}", order=order, machine_sn="A", tool="tool", material="M",
                     program="P", tool_session="S", part="X", parameter_group="G", purpose="development")
        plan_sha = records.plan_packet(source, event, a, meta)
        entry, _ = records.plan(source / "plan.json", plan_sha)
        quality = dict.fromkeys(criteria.QUALITY, True)
        obs_sha = records.feedback_packet(source, plan_sha, obs, quality, file_sha256(csv))
        doc, _ = records.observation(source / "feedback.json", obs_sha, entry)
        history.append(records.retain(folder, entry, doc, source / "plan.json", source / "feedback.json"))
    machine["order"] = 4
    c = records.condition_for(machine, entry)
    c["history"] = history
    machine["conditions"][entry["condition"]] = c
    cells = criteria.cells_of(a, machine["policy"])
    c["routes"] = {entry["route"]: dict(program="P", cells=cells), "other": dict(program="Q", cells=cells)}
    model = synthetic_model()
    rows = records.history(folder, c, machine["base"])
    key = versions.freeze(folder, machine, entry, "init", None, model, rows, cells)
    direct = versions.freeze(folder, machine, entry, "direct", None, model, [], cells, remember=False)
    c.update(initial=key, shared=key, active={entry["route"]: key}, source=dict(sha=key, direct=direct))
    return c, entry, a


def test_recalibration_replays_only_released_evidence_and_protects_fallback(machine, tmp_path):
    initialize(tmp_path, machine)
    c, entry, a = _released_pair(tmp_path, machine)
    original = c["shared"]
    source_direct = c["source"]["direct"]
    before = decisions.snapshot(machine)
    machine["paused"] = ["steady"]
    receipt = calibration.begin(tmp_path, machine, files(tmp_path, 5, 70.))
    assert receipt["status"] == "waiting_protection" and machine["base"]["powers_w"][-1] == 200.
    assert receipt["required"] == {entry["route"]: "P", "other": "Q"}
    assert set(receipt["replacements"]) == {original, source_direct}
    updated = receipt["replacements"][original]
    with pytest.raises(ValueError, match="protection"):
        calibration.select_base(tmp_path, machine, receipt["id"])
    probe = dict(entry, event=dict(entry["event"], order=7, event_id="p7"))
    old, new = (load_package(versions.artifact(tmp_path, k)) for k in (original, updated))
    assert all(torch.equal(new["state"][k], v) for k, v in old["state"].items()
               if k.startswith(("main.", "residual.")))
    old_m, new_m = (versions.offsets(model, probe, a) for model in (old, new))
    np.testing.assert_allclose(new_m[a["line"] == 6], old_m[a["line"] == 6])
    assert (new_m[a["line"] == 5] < old_m[a["line"] == 5] - 69.).all()
    for i, route in enumerate((entry["route"], "other")):
        e = dict(probe, route=route)
        chosen = decisions.selection(machine, e, a)
        assert chosen["active"] == original and chosen["base"] == updated
        scores = {original: dict(mae=10.), updated: dict(mae=12.)}
        assert decisions._base_check(machine, route, chosen, scores)
        assert machine["calibration"]["ready"] is (i == 1)
    selected = calibration.select_base(tmp_path, machine, receipt["id"])
    assert selected["status"] == "selected" and not machine["paused"]
    assert c["initial"] == original and c["shared"] == updated and c["active"][entry["route"]] == updated
    direct = load_package(versions.artifact(tmp_path, c["source"]["direct"]))
    assert direct["profile"]["autonomous"]["memory"] is None
    assert len(c["history"]) == 2 and machine["base"]["powers_w"][-1] == 270.
    decisions.rollback(machine, before)
    assert c["shared"] == original and machine["base"]["powers_w"][-1] == 200.
