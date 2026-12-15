"""Sealed inputs and batch construction with synthetic observations only."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/verification"))
from autonomous_fixture import scope_files
from verify_autonomous_spindle import Demo, MACHINE, POLICY, QUALITY, idle_files, prepare_job, reference
from spindle_power.autonomous import business, ledger, records, segmentation, tasks, versions
from spindle_power.spindle_runtime.package import load_package


def forbid_parsing(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("Task code must not run sample preparation")
    monkeypatch.setattr(segmentation, "segment_plan", unexpected)
    for name in ("measured_steady", "prepare", "observe"):
        monkeypatch.setattr(business, name, unexpected)


def test_task_consumes_sealed_packets_and_validates_masks(tmp_path, monkeypatch):
    row = prepare_job(tmp_path, 2)
    forbid_parsing(monkeypatch)
    assert tasks.run("prediction", {})["check"]["steady"] == 52
    path, entry, a = tasks._read_plan(tmp_path, row)
    _, doc, obs = tasks._read_feedback(tmp_path, row, entry, a)
    with pytest.raises(AssertionError):
        records.plan(path, entry["plan_sha256"])
    with pytest.raises(AssertionError):
        records.observation(Path(row["feedback"]["path"]), row["feedback"]["sha256"], entry, a)
    for key, value in (("state_code", 7), ("steady_candidate", True), ("interval_id", 0)):
        array = a[key].copy()
        array[0] = value
        folder = tmp_path / key
        sha = records.plan_packet(folder, entry["event"], {**a, key: array}, entry["metadata"])
        with pytest.raises(ValueError, match=key):
            records.plan(folder / "plan.json", sha, verify_source=False)
    info = dict(entry["metadata"]["segmentation"], rule_version="other")
    with pytest.raises(ValueError, match="version"):
        segmentation.check_sealed(a, dict(entry["metadata"], segmentation=info))
    obs["steady"][0] = True
    folder = tmp_path / "wrong"
    sha = records.feedback_packet(folder, entry["plan_sha256"], obs, QUALITY, doc["source_sha256"])
    with pytest.raises(ValueError, match="steady"):
        records.observation(folder / "feedback.json", sha, entry, a, verify_source=False)


def test_manifest_single_exact_ambiguous_and_explicit(tmp_path):
    path = tmp_path / "job.json"
    sha = records.write(path, {})
    a = dict(record_id="r", task_id="job-a", mode="predict", file=path.name, sha256=sha)
    b = dict(a, record_id="s", task_id="job-b")
    samples = [a, b, dict(a, mode="validate", task_id="only"), dict(a, mode="select", sha256="0" * 64)]
    records.write(tmp_path / "manifest.json", dict(schema="afc.autonomous_samples.2", samples=samples))
    assert tasks._request(tmp_path, "validate", {}) == ("only", path, sha)
    assert tasks._request(tmp_path, "predict", dict(task_id="job-b")) == ("job-b", path, sha)
    for cfg in ({}, dict(task_id="wrong")):
        with pytest.raises(ValueError, match="exactly one"):
            tasks._request(tmp_path, "predict", cfg)
    with pytest.raises(ValueError, match="SHA-256"):
        tasks._request(tmp_path, "select", {})
    with pytest.raises(ValueError, match="together"):
        tasks._request(tmp_path, "validate", dict(request_path=path.name))
    explicit = dict(task_id="explicit", request_path=path.name, request_sha256=sha)
    assert tasks._request(tmp_path, "predict", explicit) == ("explicit", path, sha)


def test_legacy_requires_exact_code_complete_evidence_and_numeric_source(tmp_path, monkeypatch):
    demo = Demo(tmp_path)
    demo.invoke("update", "first", **prepare_job(tmp_path, 2))
    old = Path(demo.history["path"]).with_name("legacy.json")
    records.write(old, dict(demo.state, code=ledger.LEGACY_CODE))
    req = dict(machine_sn=MACHINE, history=reference(old, "first"))
    assert ledger.algorithm_id() == ledger.LEGACY_ALGORITHMS
    with monkeypatch.context() as m:
        m.setattr(ledger, "algorithm_id", lambda: "other")
        with pytest.raises(ValueError, match="frozen implementation"):
            ledger.fork(tmp_path, req)
    other = old.with_name("unaccepted.json")
    records.write(other, dict(demo.state, code="0" * 64))
    with pytest.raises(ValueError, match="frozen implementation"):
        ledger.fork(tmp_path, dict(req, history=reference(other, "first")))
    demo.history = req["history"]
    demo.invoke("update", "migrated", **prepare_job(tmp_path, 3))
    assert demo.state["code"] == ledger.code_id()
    assert demo.state["migration"]["source_code"] == ledger.LEGACY_CODE
    assert demo.state["migration"]["history"] == records.file_sha256(old)
    next((old.parent / "rounds").rglob("feedback.npz")).unlink()
    with pytest.raises(ValueError, match="Restore the complete"):
        ledger.fork(tmp_path, req)


def test_build_prefix_holdout_and_manual_selection(tmp_path, monkeypatch):
    files = idle_files(tmp_path)
    rounds = [prepare_job(tmp_path, n) for n in (2, 3, 4, 5)]
    request = dict(machine_sn=MACHINE, policy=POLICY, files=files, rounds=rounds, select_base_if_ready=True)
    sha = records.write(tmp_path / "job.json", request)
    job = dict(record_id="r", task_id="first", mode="build", file="job.json", sha256=sha)
    records.write(tmp_path / "manifest.json", dict(schema="afc.autonomous_samples.2", samples=[job]))
    cfg = dict(mode="build", execute=True, data_path=str(tmp_path), output_path=str(tmp_path / "out"))
    forbid_parsing(monkeypatch)
    read_feedback = tasks._read_feedback

    def check_freeze(root, row, entry, arrays):
        if entry["event"]["order"] == 5:
            assert len(list((tmp_path / "out").rglob("candidate.pt"))) == 1
            assert len(list((tmp_path / "out").rglob("forecast.npz"))) == 1
        return read_feedback(root, row, entry, arrays)

    monkeypatch.setattr(tasks, "_read_feedback", check_freeze)
    result = tasks.run("update", cfg)
    assert tasks.run("update", cfg) == result
    folder = tmp_path / "out/first"
    row = result["result"]
    candidate = row["candidate"]["sha256"]
    assert row["status"] == "offer" and not (folder / "selected.pt").exists()
    assert row["training_events"] == ["event-2", "event-3", "event-4"]
    state = records.read(folder / "history.json")
    assert list(state["versions"]) == [candidate]
    assert row["holdout_event"] == "event-5" and not state["events"]["event-5"]["released"]
    assert len(state["conditions"][row["condition"]]["history"]) == 3
    assert state["conditions"][row["condition"]]["shared"] is None
    model = load_package(folder / "candidate.pt", expected_sha256=candidate)
    assert model["profile"]["autonomous"]["history"] == row["training_events"]
    plan = rounds[-1]["plan"]
    entry, a = records.plan(Path(plan["path"]), plan["sha256"], verify_source=False)
    expected, _ = versions.predict(folder / "candidate.pt", entry, a)
    values = records.tensors(folder / "forecast.npz", row["forecast"]["sha256"])
    assert list(values) == ["power"] and values["power"].shape == (320, 5)
    np.testing.assert_array_equal(expected, values["power"])
    valid = records.read(folder / "validation.json")
    assert valid["assessment"]["scores"][candidate]["points"] == 80
    demo = Demo(tmp_path)
    demo.history = reference(folder / "history.json", "first")
    demo.accept(row, "manual")
    assert records.file_sha256(tmp_path / "out/manual/selected.pt") == candidate


def test_build_rejects_reuse_wrong_scope_and_order(tmp_path):
    files = idle_files(tmp_path)
    first, second = (prepare_job(tmp_path, i) for i in (2, 3))
    other = prepare_job(tmp_path, 4, "O456")
    demo = Demo(tmp_path)
    args = dict(files=files, rounds=[first, second, other])
    with pytest.raises(ValueError, match="select_base_if_ready"):
        demo.invoke("build", "implicit", **args)
    with pytest.raises(ValueError, match="fresh branch"):
        demo.invoke("build", "reuse", history={}, select_base_if_ready=True, **args)
    with pytest.raises(ValueError, match="same program"):
        demo.invoke("build", "other", select_base_if_ready=True, **args)
    with pytest.raises(ValueError, match="strictly increasing"):
        demo.invoke("build", "order", files=files, rounds=[second, first, other], select_base_if_ready=True)
    assert not list((tmp_path / "out").iterdir())


def test_build_shared_programs_and_speeds_protect_all_routes(tmp_path):
    """The holdout covers only the last route, never every fitting route."""
    demo = Demo(tmp_path)
    old = prepare_job(tmp_path, 2, "O456")
    alternate = tmp_path / "different-FS"
    context, nc, process, csv = scope_files(alternate, rpm=5000.)
    nc.write_text(nc.read_text(encoding="utf-8").replace("F600", "F900"), encoding="utf-8")
    rows = process.read_text(encoding="utf-8").splitlines()
    for i in range(1, len(rows)):
        values = rows[i].split(maxsplit=8)
        values[4], values[5] = "900", str(900 * float(values[3]))
        values[8] = values[8].replace("F600", "F900")
        rows[i] = " ".join(values)
    process.write_text("\n".join(rows), encoding="utf-8")
    csv.write_text(csv.read_text(encoding="utf-8").replace(",600,", ",900,"), encoding="utf-8")
    event = dict(records.read(old["plan"]["path"])["event"], event_id="event-3", order=3, part="P3",
                 program="O123", parameter_group="F900S5000")
    arrays, meta = business.prepare(context, nc, process)
    sha = records.plan_packet(alternate, event, arrays, meta)
    records.feedback_packet(alternate, sha, business.observe(arrays, meta, csv), QUALITY, records.file_sha256(csv))
    other = dict(plan=reference(alternate / "plan.json"), feedback=reference(alternate / "feedback.json"))
    target, holdout = (prepare_job(tmp_path, n) for n in (4, 5))
    result = demo.invoke("build", "mixed", files=idle_files(tmp_path), select_base_if_ready=True,
                         rounds=[old, other, target, holdout])
    assert result["training_events"] == ["event-2", "event-3", "event-4"]
    assert result["status"] == "offer"
    demo.accept(result, "choose")
    c = demo.state["conditions"][result["condition"]]
    assert len(c["routes"]) == 3 and set(c["active"]) == {result["route"]}
    for job in (old, other, target):
        _, entry, a = tasks._read_plan(tmp_path, job)
        active = versions.current(demo.state, c, entry["route"], c["routes"][entry["route"]]["cells"])
        assert active == demo.active == c["shared"]
        assert "parameter_coverage" not in result
    next_job = prepare_job(tmp_path, 6)
    update = demo.invoke("update", "next", **demo.score(next_job, "next", demo.active))
    assert set(update["proposal"]["required"]) == c["routes"].keys() - {result["route"]}
