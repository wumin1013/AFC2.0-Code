"""Drive four linked V2 jobs from generated data without any remote service."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts/jishu"), str(ROOT / "scripts/verification"), str(ROOT / "src")]
from autonomous_fixture import scope_files
from fixture_raw_v2 import make_batch
from import_spindle_v2 import process_samples
from linked_job import assemble
from verify_autonomous_spindle import QUALITY
from spindle_power.autonomous import records, tasks


def _run(tmp, mode, assembled):
    blob, digest = assembled
    source, parsed = tmp / ("z-" + mode), tmp / ("p-" + mode)
    with ZipFile(BytesIO(blob)) as archive:
        index = archive.read("afc_v2.json")
        assert sha256(index).hexdigest() == digest
        manifest = json.loads(index)
        assert manifest["synthetic"] is True
        assert set(archive.namelist()) == {"afc_v2.json", *manifest["files"]}
        for filename, expected in manifest["files"].items():
            assert sha256(archive.read(filename)).hexdigest() == expected
        job, = manifest["jobs"]
        assert job["mode"] == mode and job["path"] == f"jobs/{job['task_id']}.json"
        request = json.loads(archive.read(job["path"]))
        assert request["history"]["path"] == "previous/history.json"
        if mode != "select":
            assert request["plan"]["path"] == "sample/plan.json"
        if mode == "predict":
            assert "feedback" not in request
            assert {n for n in archive.namelist() if n.startswith("sample/")} == {
                "sample/plan.json", "sample/plan.npz"}
        if mode in ("validate", "update"):
            assert request["forecast"]["path"] == "forecast/receipt.json"
            assert request["feedback"]["path"] == "sample/feedback.json"
        if mode == "update":
            assert request["validation"]["path"] == "validation/receipt.json"
        assert "previous/selected.pt" not in archive.namelist()
        assert "previous/candidate.pt" not in archive.namelist()
        archive.extractall(source)
    process_samples(source, parsed, {"index_sha256": digest})
    update = mode in ("select", "update")
    cfg = dict(mode=mode, task_id=job["task_id"], execute=update, data_path=str(parsed),
               output_path=str(tmp / "out"), request_path=job["path"], request_sha256=job["sha256"])
    receipt = tasks.run("update" if update else "prediction", cfg)
    return request, receipt, tmp / "out" / job["task_id"]


def test_linked_task_history_and_prepared_sample(tmp_path, monkeypatch):
    process_samples(make_batch(tmp_path / "batch"), tmp_path / "build", {})
    built = tasks.run("update", dict(mode="build", execute=True, data_path=str(tmp_path / "build"),
                                     output_path=str(tmp_path / "out")))
    branch = tmp_path / "out" / built["task_id"]
    sha = built["result"]["candidate"]["sha256"]
    with pytest.raises(ValueError, match="offer"):
        assemble("select", "wrong", branch, choice="0" * 64, synthetic=True)
    args = assemble("select", "chosen", branch, choice=sha, synthetic=True)
    request, selected, previous = _run(tmp_path, "select", args)
    assert request["condition"] == built["result"]["condition"] and request["route"] == built["result"]["route"]
    assert selected["selected"] == sha
    records.verify(previous / "selected.pt", sha)

    raw = tmp_path / "new"
    scope_files(raw, rpm=5000., power=506.)
    event = records.read(tmp_path / "batch/afc_raw.json")["samples"]["round3"]["event"]
    event.update(event_id="event-6", part="P6", order=6, parameter_group="F600S5000")
    process_samples(raw, tmp_path / "prepared", dict(mode="prepare", event=event, quality=QUALITY, synthetic=True))
    plan = tmp_path / "prepared/tensors/sample-000001"
    assert (plan / "feedback.npz").is_file() and (plan / "audit.json").is_file()
    original = Path.open

    def prospective_only(path, *args, **kwargs):
        if path.parent == plan and path.name not in ("plan.json", "plan.npz"):
            raise AssertionError("Prediction read retrospective data: " + path.name)
        return original(path, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(Path, "open", prospective_only)
        args = assemble("predict", "pre", previous, plan, synthetic=True)
        assert args == assemble("predict", "pre", previous, plan, synthetic=True)
    predict, forecast, curves = _run(tmp_path, "predict", args)
    assert predict["source_artifact"] == dict(task_id=built["task_id"], sha256=sha)
    assert forecast["binding"]["selection"]["active"] == sha
    assert records.tensors(curves / (sha + ".npz"), forecast["curves"][sha]["power"])["power"].shape == (320, 5)
    args = assemble("validate", "score", previous, plan, curves, synthetic=True)
    validate, scored, scores = _run(tmp_path, "validate", args)
    assert scored["binding"] == forecast["binding"] and scored["assessment"]["qualified"]
    assert scored["assessment"]["scores"][sha]["points"] == 80
    args = assemble("update", "next", previous, plan, curves, scores, synthetic=True)
    update, advanced, new = _run(tmp_path, "update", args)
    assert all(update[k] == validate[k] for k in ("plan", "history", "feedback", "forecast"))
    assert advanced["result"]["evaluation"] == scored["assessment"]
    assert advanced["result"]["proposal"]["status"] == "hold" and advanced["selected"] == sha
    assert records.read(new / "history.json")["order"] == 6
    records.verify(previous / "history.json", selected["history"]["sha256"])

    # The assembled job must fail before submission when a bound sibling or receipt differs.
    bad = tmp_path / "bad"
    bad.mkdir()
    records.write(bad / "receipt.json", dict(scored, feedback="0" * 64))
    with pytest.raises(ValueError, match="Validation"):
        assemble("update", "x", previous, plan, curves, bad, synthetic=True)
    for path in (curves / (sha + ".npz"), plan / "feedback.npz", plan / "plan.npz",
                 next((previous / "rounds").glob("*/plan.npz")), previous / "models" / (sha + ".pt")):
        saved = path.read_bytes()
        path.write_bytes(b"changed")
        with pytest.raises(ValueError, match="SHA-256"):
            assemble("update", "x", previous, plan, curves, scores, synthetic=True)
        path.write_bytes(saved)


def test_linked_job_requires_explicit_choice_and_safe_task(tmp_path):
    with pytest.raises(ValueError, match="choice"):
        assemble("select", "choose", tmp_path)
    with pytest.raises(ValueError, match="task ID"):
        assemble("predict", "../job", tmp_path, tmp_path)
    with pytest.raises(ValueError, match="unexpected"):
        assemble("predict", "job", tmp_path, tmp_path, tmp_path)
