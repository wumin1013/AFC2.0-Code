"""Cross-task causal regression tests. Every record and threshold is synthetic."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/verification"))
from verify_autonomous_spindle import Demo, POLICY, QUALITY, exercise, prepare_job
from spindle_power.autonomous import criteria, decisions, records, tasks, versions
from spindle_power.spindle_runtime import load_model
from spindle_power.spindle_runtime.package import load_package


@pytest.mark.parametrize("gains,old,expected", [
    ([5, 2], {}, "A0"),
    ([9, 10], {}, "Am"),
    ([6, 12, 16, 20], {"Arc": -3, "Ap": None}, "Ar"),
    ([6, 10, 16, 20], {"Arc": -2, "Ap": -4}, "Arc"),
    ([6, 10, 16, 20], {"Arc": -2, "Ap": -1}, "Ap"),
    ([6, 10, 16, 20], {}, "Ar"),
])
def test_reference_cases(gains, old, expected):
    policy = dict(POLICY, delta=5., epsilon={"original": 2.})
    paired = {"x": dict(gains=old)} if old else {}
    values = dict(zip(criteria.ACTIONS, gains))
    assert criteria.choose(values, paired, {"x": "original"}, policy)[0] == expected
    policy.pop("lambda")
    assert criteria.choose(values, paired, {"x": "original"}, policy)[0] == "A0"


def test_manual_full_cycle(tmp_path):
    result = exercise(tmp_path)
    out = tmp_path / "out"
    h = records.read(out / "6/history.json")
    entry = h["events"]["event-6"]
    sha = entry["decisions"][0]["sha"]
    assert entry["selection"]["active"] == result["restored"]
    assert "event-6" not in h["versions"][sha]["history"]
    assert records.file_sha256(out / "select-6/selected.pt") == sha
    assert load_package(out / "select-6/selected.pt")["profile"]["artifact"]["kind"] == "afc.spindle_package.4"
    with pytest.raises(ValueError, match="snapshot"):
        load_model(out / "select-6/selected.pt")
    assert "event-7" not in h["events"]
    # A new session sees the complete underlying model with no inherited offset.
    row = prepare_job(tmp_path, 8, session="T2")
    plan, a = records.plan(Path(row["plan"]["path"]), row["plan"]["sha256"])
    assert not versions.offsets(load_package(out / "select-6/selected.pt"), plan, a).any()


def test_shared_protection_and_per_program_scope(tmp_path):
    demo = Demo(tmp_path)
    demo.calibrate()
    for i in range(2, 8):
        row = prepare_job(tmp_path, i, "O123" if i in (2, 3, 4, 7) else "O456")
        item = demo.invoke("update", str(i), **demo.score(row, str(i), demo.active))
        if i == 4:
            demo.accept(item, "first")
        elif i == 5:
            assert item["selection"]["active"] == demo.active
            assert "Am" not in item["proposal"]["candidates"]
        elif i == 6:
            d = item["route"]
            joint = item["proposal"]["candidates"]
            assert set(joint) == {"Am", "Ar", "Arc", "Ap"}, item["proposal"]
            assert list(item["proposal"]["required"].values()) == ["O123"]
            # Arriving target before any protected return closes this copy immediately.
            c = records.read(demo.history["path"])["conditions"][item["condition"]]
            action = decisions._judge(c, dict(route=d, event=dict(event_id="early", tool_session="T1")),
                                      {"active": demo.active}, {demo.active: {"mae": 999},
                                      **{v: {"mae": 3 if k == "Ap" else 30} for k, v in joint.items()}}, POLICY)
            assert action[0]["action"] == "Am" and "missing_protection" in action[0]["reasons"].values()
            assert d not in c["pending"]
        elif i == 7:
            assert item["decisions"][0]["status"] == "protection"
            c = demo.state["conditions"][item["condition"]]
            assert c["pending"][d]["protection"][item["route"]]["event_id"] == "event-7"
    row = prepare_job(tmp_path, 8, "O456")
    target = demo.invoke("update", "8", **demo.score(row, "8", demo.active))
    verdict = next(x for x in target["decisions"] if x["owner"] == "event-6")
    assert verdict["protection"][item["route"]]["event_id"] == "event-7"
    assert "missing_protection" not in verdict["reasons"].values()


def test_prospective_quarantine_and_history_integrity(tmp_path):
    demo = Demo(tmp_path)
    demo.calibrate()
    held = prepare_job(tmp_path, 2, quality=dict(QUALITY, healthy=False))
    assert demo.invoke("update", "bad", **held)["status"] == "unqualified"
    assert not demo.state["conditions"]
    with pytest.raises(ValueError, match="order"):
        demo.invoke("update", "dup", **held)
    assert not (tmp_path / "out/dup").exists()
    excluded = prepare_job(tmp_path, 3, "blind")
    with pytest.raises(ValueError, match="Isolated"):
        demo.invoke("update", "leak", **excluded)
    job = prepare_job(tmp_path, 4)
    scored = demo.score(job, "4", None)
    before = records.file_sha256(demo.history["path"])
    other = prepare_job(tmp_path, 5)
    with pytest.raises(ValueError, match="plan"):
        demo.invoke("update", "wrong", **dict(scored, plan=other["plan"]))
    path = Path(scored["validation"]["path"])
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        demo.invoke("update", "tampered", **scored)
    assert before == records.file_sha256(demo.history["path"])
    with pytest.raises(ValueError, match="not allowed"):
        tasks.run("prediction", dict(mode="update", execute=True))
    with pytest.raises(ValueError, match="not allowed"):
        tasks.run("prediction", dict(mode="validate", execute=True))


def test_time_replay_and_coverage(tmp_path):
    demo = Demo(tmp_path)
    demo.calibrate()
    rows = [prepare_job(tmp_path, i) for i in (5, 3, 4, 2)]
    result = demo.invoke("replay", "offline", rounds=rows)
    assert [r["event"]["order"] for r in result["replay"]] == [2, 3, 4, 5]
    assert result["replay"][2]["simulated"]["action"] == "init"
    with pytest.raises(ValueError, match="Replay"):
        demo.invoke("predict", "live", plan=rows[0]["plan"])
    packet = rows[0]
    entry, a = records.plan(Path(packet["plan"]["path"]), packet["plan"]["sha256"])
    doc, observed = records.observation(Path(packet["feedback"]["path"]), packet["feedback"]["sha256"], entry)
    data = criteria.feedback(a, observed, None)
    power = np.ones((len(a["line"]), 5))
    power[a["expected"], 1] = np.nan
    score = criteria.scores(data, {"x": power}, doc["quality"], POLICY)
    assert score["points"] == score["expected"] == 80 and score["scores"]["x"]["mae"] is not None
    assert score["scores"]["x"]["coverage90"] is None and score["qualified"]
    data["valid"][np.flatnonzero(a["expected"])[:12]] = False
    score = criteria.scores(data, {"x": power}, QUALITY, POLICY)
    assert score["coverage"] == 68 / 80 and score["scores"]["x"]["mae"] is not None
    assert not score["qualified"] and score["feedback_eligible"]


def test_nominal_rank_and_position_limits():
    x = np.array([[1., 1., 700., 6000., 10., 3.], [1., 1., 900., 6000., 10., 3.]])
    matrix = np.array([[1., 1.], [2., 1.]])
    assert not criteria.identifiable(matrix, x, .05)["ok"]
    x[1, 1] = 2.
    assert criteria.identifiable(matrix, x, .05)["ok"]
    matrix[1, 1] = 2.01
    assert not criteria.identifiable(matrix, x, .05)["ok"]
    assert criteria.direction([2., 3.], 2.) == criteria.direction([3., -3.], 2.) == 0


def test_target_machine_transfer_and_verified_source(tmp_path):
    from test_autonomous_fit import synthetic_model
    from spindle_power.spindle_runtime.package import save_package
    from verify_autonomous_spindle import reference

    demo = Demo(tmp_path)
    demo.calibrate()
    source = synthetic_model(7500.)
    paths = [tmp_path / "one.pt", tmp_path / "two.pt"]
    keys = [save_package(p, source["state"], source["profile"], source["base_component"])["sha256"]
            for p in paths]
    assert keys[0] == keys[1]
    evidence_path = tmp_path / "provenance.json"
    records.write(evidence_path, dict(task_id="previous", model_sha256=keys[0], machine_sn="other",
                                     condition="test-source", cells=[[3, 0]], training_events=["s1", "s2"],
                                     normalization_events=["s1", "s2"], available_before_order=2,
                                     accepted=True, isolated_excluded=True))
    src = dict(reference(paths[0], "previous"), evidence=reference(evidence_path, "previous"))
    job = prepare_job(tmp_path, 2)
    with pytest.raises(ValueError, match="matching"):
        demo.invoke("bind", "wrong-machine", plan=job["plan"], source_artifact=src)
    demo.invoke("transfer", "choose-source", plan=job["plan"], source_artifact=src)
    row = demo.invoke("update", "trial1", **demo.score(job, "one", None))
    direct = row["selection"]["direct"]
    assert direct != keys[0] and row["selection"]["active"] is None
    package = load_package(tmp_path / "out/choose-source/models" / (direct + ".pt"))
    assert package["base_component"]["speeds_rpm"][-1] == 6000.
    assert package["profile"]["autonomous"]["memory"] is None
    row = demo.invoke("update", "trial2", **demo.score(prepare_job(tmp_path, 3), "two", None))
    assert set(row["proposal"]["candidates"]) == {"init", "transfer"}


def test_two_same_sign_idle_rounds_invalidate_pending():
    c = dict(pending={"r": {}}, offers={"o": {}})
    state = dict(policy={"b0": 10.}, conditions={"c": c}, idle_bias={}, calibration=None, paused=[])
    chosen = {"active": "old"}
    for value in (15., -11., -13.):
        paused = decisions._base_check(state, "r", chosen, {"old": {"idle_bias": {"steady/6000": value}}})
        assert paused == (value == -13.)
    assert state["paused"] == ["steady"] and not c["pending"] and not c["offers"]
