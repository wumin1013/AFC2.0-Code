"""Synthetic Scope files through the Jishu sample parser and both manual task entry points."""
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts/jishu"), str(ROOT / "scripts/verification"), str(ROOT / "src")]
from autonomous_fixture import scope_files
from fixture_raw_v2 import make_batch
from import_spindle_v2 import process_samples
from verify_autonomous_spindle import QUALITY
from spindle_power.autonomous import records, tasks


def _reference(root, path, task):
    return dict(path=path.relative_to(root).as_posix(), sha256=records.file_sha256(path), task_id=task)


def _raw_task(source, processed, out, mode, **params):
    """Only the importer knows the original inputs. The task receives a separate mount."""
    manifest = process_samples(source, processed, dict(mode=mode, **params))
    assert manifest == records.read(processed / "manifest.json")
    assert manifest["synthetic"] and manifest["sample_count"] == 1
    job, = manifest["samples"]
    assert job["mode"] == mode
    request = records.read(records.verify(processed / job["file"], job["sha256"]))
    update = mode in ("build", "update")
    config = dict(mode=mode, execute=update, data_path=str(processed), output_path=str(out))
    receipt = tasks.run("update" if update else "prediction", config)
    assert receipt["task_id"] == job["task_id"]
    assert receipt == records.read(out / job["task_id"] / "receipt.json")
    return request, receipt


def test_scope_raw_lifecycle(tmp_path):
    raw = make_batch(tmp_path / "raw")
    assert len(list(raw.rglob("*.csv"))) == 5
    assert not list(raw.rglob("*.npz")) and not list(raw.rglob("*.pt"))
    output = tmp_path / "out"
    build_input, built = _raw_task(raw, tmp_path / "b", output, "build")
    assert [f["role"] for f in build_input["files"]] == ["train", "validation"]
    assert len(build_input["rounds"]) == 3
    result, branch = built["result"], output / built["task_id"]
    assert result["training_events"] == ["event-3", "event-4"] and result["holdout_event"] == "event-5"
    assert result["status"] == "offer" and not (branch / "selected.pt").exists()
    sha = result["candidate"]["sha256"]
    records.verify(branch / "candidate.pt", sha)
    assert records.tensors(branch / "forecast.npz", result["forecast"]["sha256"])["power"].shape == (320, 5)
    validation = records.read(records.verify(branch / "validation.json", result["validation"]["sha256"]))
    assert validation["assessment"]["scores"][sha]["points"] == 80

    # Manual acceptance consumes the offer; no sample, fitted weight or tensor is supplied by the user.
    choice = dict(machine_sn=build_input["machine_sn"], condition=result["condition"], route=result["route"],
                  sha256=sha, history=_reference(tmp_path, branch / "history.json", built["task_id"]))
    select_sha = records.write(tmp_path / "select.json", choice)
    selected = tasks.run("update", dict(mode="select", execute=True, task_id="accepted",
                         data_path=str(tmp_path), output_path=str(output),
                         request_path="select.json", request_sha256=select_sha))
    assert selected["selected"] == sha
    records.verify(output / "accepted/selected.pt", sha)

    # A new S5000 round has no Scope or quality file on the pre-event mount.
    mount = tmp_path / "live"
    sample = mount / "round4"
    sample.mkdir(parents=True)
    context, nc, process, scope = scope_files(tmp_path / "new", rpm=5000., power=506.)
    for path in (context, nc, process):
        shutil.copyfile(path, sample / path.name)
    cfg = records.read(raw / "afc_raw.json")
    event = dict(cfg["samples"]["round3"]["event"], order=6, part="P6", event_id="event-6",
                 parameter_group="F600S5000")
    shutil.copytree(output / "accepted", mount / "previous")
    previous = _reference(mount, mount / "previous/history.json", "accepted")
    setup = dict(synthetic=True, samples={"round4": dict(event=event)}, history=previous)
    predict, forecast = _raw_task(mount, tmp_path / "p", output, "predict", **setup)
    assert "feedback" not in predict and not list((tmp_path / "p").rglob("feedback.json"))
    assert predict["source_artifact"] == dict(task_id=built["task_id"], sha256=sha)
    assert forecast["binding"]["selection"]["active"] == sha
    assert "parameter_coverage" not in forecast["binding"]
    frozen = output / forecast["task_id"]
    powers = records.tensors(frozen / (sha + ".npz"), forecast["curves"][sha]["power"])["power"]
    assert powers.shape == (320, 5) and np.isfinite(powers[:, 0]).all()

    # The new observation arrives after the forecast. Only previous task outputs are carried forward.
    shutil.copyfile(scope, sample / "scope.csv")
    shutil.copytree(frozen, mount / "forecast")
    setup.update(quality=QUALITY, forecast=_reference(mount, mount / "forecast/receipt.json", forecast["task_id"]))
    validate, scored = _raw_task(mount, tmp_path / "v", output, "validate", **setup)
    assert validate["plan"] == predict["plan"]
    assert scored["binding"] == forecast["binding"] and scored["assessment"]["qualified"]
    assert scored["assessment"]["scores"][sha]["points"] == 80
    shutil.copytree(output / scored["task_id"], mount / "validation")
    setup["validation"] = _reference(mount, mount / "validation/receipt.json", scored["task_id"])
    data = tmp_path / "u"
    update, advanced = _raw_task(mount, data, output, "update", **setup)
    assert all(update[k] == validate[k] for k in ("history", "plan", "forecast", "feedback"))
    assert not (data / "dependencies/history/selected.pt").exists()
    records.verify(data / "dependencies/history/models" / (sha + ".pt"), sha)
    records.verify(data / "dependencies/forecast" / (sha + ".json"), forecast["curves"][sha]["trace"])
    assert len(list((data / "dependencies/history/rounds").glob("*/feedback.npz"))) == 2
    step = advanced["result"]
    assert step["released"] and step["evaluation"] == scored["assessment"]
    assert step["proposal"]["status"] == "hold" and advanced["selected"] == sha
    state = records.read(output / advanced["task_id"] / "history.json")
    assert state["order"] == 6 and not state["events"]["event-5"]["released"]
    assert state["events"]["event-6"]["released"] and list(state["versions"]) == [sha]
    records.verify(mount / "previous/history.json", previous["sha256"])

    # A tampered sibling of the valid forecast receipt cannot become an update input.
    (mount / "forecast" / (sha + ".npz")).write_bytes(b"bad curve")
    with pytest.raises(ValueError, match="SHA-256"):
        process_samples(mount, tmp_path / "tampered", dict(mode="update", **setup))
    assert not (tmp_path / "tampered/manifest.json").exists()
