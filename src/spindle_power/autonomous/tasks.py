"""Two manual tasks with exclusive output folders and explicit SHA-bound inputs."""
from argparse import ArgumentParser
from pathlib import Path
import json
import re
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from . import criteria, decisions, ledger, records, versions
from .records import digest, file_sha256, read, write

MODES = {
    "update": ("build", "calibrate", "select_base", "bind", "transfer", "update", "select", "decline",
               "rollback", "replay"),
    "prediction": ("predict", "validate"),
}


def _read_plan(root, row):
    path = ledger.ref_path(root, row["plan"])
    entry, a = records.plan(path, row["plan"]["sha256"], verify_source=False)
    return path, entry, a


def _read_feedback(root, row, entry, a):
    path = ledger.ref_path(root, row["feedback"])
    doc, obs = records.observation(path, row["feedback"]["sha256"], entry, a, verify_source=False)
    return path, doc, obs


def _forecast(folder, output, entry, a, chosen):
    powers, curves = {}, {}
    output.mkdir(parents=True, exist_ok=True)
    for key in sorted(set(chosen.values()) - {None}):
        path = versions.artifact(folder, key)
        values, trace = versions.predict(path, entry, a)
        if trace["model_sha256"] != key:
            raise ValueError("Prediction model changed")
        powers[key] = values
        with (output / (key + ".npz")).open("xb") as stream:
            np.savez_compressed(stream, power=values)
        curves[key] = dict(power=file_sha256(output / (key + ".npz")),
                           trace=write(output / (key + ".json"), trace))
    return powers, curves


def _load_forecast(root, row, binding):
    doc, folder = ledger.receipt(root, row["forecast"])
    if doc["mode"] != "predict" or doc["binding"] != binding:
        raise ValueError("Pre-event receipt, execution plan, parent or candidate set differs")
    powers = {}
    expected = set(binding["selection"].values()) - {None}
    if doc["curves"].keys() != expected:
        raise ValueError("Missing sealed curve")
    for key, pair in doc["curves"].items():
        records.verify(folder / (key + ".json"), pair["trace"])
        powers[key] = records.tensors(folder / (key + ".npz"), pair["power"])["power"]
    return powers


def _round(mode, folder, dest, root, request, row, state, *, parent_code=None):
    plan_path, entry, a = _read_plan(root, row)
    event = entry["event"]
    if event["order"] <= state["order"] or event["event_id"] in state["events"]:
        raise ValueError("Duplicate or out-of-order event")
    chosen = decisions.selection(state, entry, a)
    binding = dict(history=request["history"]["sha256"] if request.get("history") else None,
                   plan=entry["plan_sha256"], selection=chosen, code=parent_code or state["code"])
    original = binding
    replay = mode == "replay"
    if mode == "predict":
        if "feedback" in row:
            raise ValueError("Prediction may not receive supervision")
        if chosen["active"]:
            src = row["source_artifact"]
            if (src["sha256"] != chosen["active"] or
                    src["task_id"] != state["versions"][chosen["active"]]["task_id"]):
                raise ValueError("Explicit selection differs from the active version")
        _, curves = _forecast(folder, dest, entry, a, chosen)
        return dict(binding=binding, curves=curves, replay=state["replay"])
    if replay:
        # The only place where forecasts may be reconstructed, never eligible for a live branch.
        power, curves = _forecast(folder, dest, entry, a, chosen)
        write(dest / "forecast.json", dict(binding=binding, curves=curves, replay=True))
    elif mode == "update" and not any(chosen.values()) and "forecast" not in row and "validation" not in row:
        power = {}  # No callable model exists at cold start.
    else:
        # V2.0 sealed this extra field. Verify it only on pre-existing receipts,
        # never attach it to a new forecast, assessment or update.
        if binding["code"] == ledger.LEGACY_CODE:
            previous, _ = ledger.receipt(root, row["forecast"])
            if "parameter_coverage" in previous["binding"]:
                original = dict(binding, parameter_coverage=versions.parameter_coverage(state, chosen["active"], a))
        power = _load_forecast(root, row, original)
    obs_path, doc, obs = _read_feedback(root, row, entry, a)
    record = criteria.feedback(a, obs, state["base"])
    score = criteria.scores(record, power, doc["quality"], state["policy"])
    score["gain_vs_initial"] = decisions.gain(score["scores"], chosen["initial"], chosen["active"])
    evidence = dict(binding=binding, forecast=row.get("forecast"), feedback=row["feedback"]["sha256"],
                    assessment=score, replay=state["replay"])
    if mode == "validate":
        return evidence
    if replay:
        write(dest / "validation.json", evidence)
    elif "forecast" in row:
        sealed, _ = ledger.receipt(root, row["validation"])
        if original is not binding and sealed.get("binding") == original:
            sealed = dict(sealed, binding=binding)
        if sealed["mode"] != "validate" or any(sealed.get(k) != v for k, v in evidence.items()):
            raise ValueError("Validation does not match the immutable predictions and observed tensors")
    result = decisions.advance(folder, state, entry, a, doc, score, chosen,
                               lambda: records.retain(folder, entry, doc, plan_path, obs_path),
                               simulate=replay)
    result["evidence"] = {k: row[k] for k in ("plan", "feedback", "forecast", "validation") if k in row}
    return result


def _update(mode, folder, root, req, state, *, parent_code):
    if state["replay"] and mode != "replay":
        raise ValueError("An offline replay branch cannot be used for operational updates")
    if mode == "build":
        from .batch import build
        return build(folder, root, req, state)
    if mode in ("calibrate", "select_base"):
        from . import calibration
        if mode == "calibrate":
            files = [dict(f, path=ledger.ref_path(root, f)) for f in req["files"]]
            return calibration.begin(folder, state, files)
        return calibration.select_base(folder, state, req["id"])
    if mode in ("transfer", "bind"):
        _, entry, _ = _read_plan(root, req)
        return ledger.bind(folder, state, entry, root, req["source_artifact"], mode == "transfer")
    if mode == "rollback":
        restored = decisions.rollback(state, req["snapshot"])
        if "route" in req:
            c = state["conditions"][req["condition"]]
            route = req["route"]
            restored["selected"] = versions.current(state, c, route, c["routes"][route]["cells"])
        return restored
    if mode in ("select", "decline"):
        key, route, sha = (req[k] for k in ("condition", "route", "sha256"))
        c = state["conditions"][key]
        versions.artifact(folder, sha)
        if mode == "decline":
            if c["offers"][route]["sha"] != sha:
                raise ValueError("Wrong offer")
            del c["offers"][route]
            return dict(declined=sha)
        selected = decisions.apply_offer(state, key, route, sha)
        return selected
    if mode == "replay":
        state["replay"] = True
        rows = sorted(req["rounds"], key=lambda r: _read_plan(root, r)[1]["event"]["order"])
        if not rows:
            raise ValueError("Empty replay")
        return dict(replay=[_round(mode, folder, folder / "replay" / str(i),
                                   root, req, r, state) for i, r in enumerate(rows)])
    return _round(mode, folder, folder, root, req, req, state, parent_code=parent_code)


def _perform(template, mode, root, req, task_id, dest, request_sha):
    update = template == "update"
    if mode == "build" and ("history" in req or req.get("select_base_if_ready") is not True):
        raise ValueError("build requires a fresh branch and explicit select_base_if_ready=true")
    state, folder = ledger.fork(root, req, dest if update else None)
    if update:
        # The sealed forecast identifies its original parent. Newly frozen
        # candidates and the child history must identify this implementation.
        parent_code = state["code"]
        if parent_code == ledger.LEGACY_CODE:
            state["code"] = ledger.code_id()
            state["migration"] = dict(source_code=parent_code, code=state["code"],
                                      history=req["history"]["sha256"], algorithms=ledger.LEGACY_ALGORITHMS)
        state["task_id"] = task_id
        result = _update(mode, folder, root, req, state, parent_code=parent_code)
        state["snapshot"] = decisions.snapshot(state)
        state["log"].append(dict(task_id=task_id, mode=mode, request=request_sha,
                                 parent=req.get("history"), snapshot=state["snapshot"], result=result))
        sha = write(dest / "history.json", state)
        selected = result.get("selected")
        if mode == "update":
            selected = result["selection"]["active"]
        if selected:
            shutil.copyfile(versions.artifact(folder, selected), dest / "selected.pt")
            records.verify(dest / "selected.pt", selected)
        return dict(result=result, history=dict(path="history.json", task_id=task_id, sha256=sha),
                    snapshot=state["snapshot"], selected=selected, replay=state["replay"])
    if state["replay"]:
        raise ValueError("Replay artifacts cannot be used for a live prediction")
    return _round(mode, folder, dest, root, req, req, state)


def _request(root, mode, config):
    path, sha, task_id = (config.get(k, "") for k in ("request_path", "request_sha256", "task_id"))
    if not all(isinstance(field, str) for field in (path, sha, task_id)):
        raise ValueError("Task ID, request path and SHA-256 must be strings")
    if bool(path) != bool(sha):
        raise ValueError("Explicit request_path and request_sha256 must be supplied together")
    if not path:
        manifest = read(root / "manifest.json")
        if (not isinstance(manifest, dict) or manifest.get("schema") != "afc.autonomous_samples.2"
                or not isinstance(manifest.get("samples"), list)
                or any(not isinstance(item, dict) for item in manifest["samples"])):
            raise ValueError("Expected afc.autonomous_samples.2 in manifest.json")
        matches = [s for s in manifest["samples"] if s.get("mode") == mode
                   and (not task_id or s.get("task_id") == task_id)]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one manifest job for mode={mode}, task_id={task_id!r}. "
                             "Select an exact task_id when a mode has multiple jobs")
        job = matches[0]
        task_id, path, sha = (job.get(k) for k in ("task_id", "file", "sha256"))
        if (not isinstance(path, str) or not path or Path(path).anchor or "\\" in path
                or ".." in Path(path).parts or not isinstance(sha, str)):
            raise ValueError("Invalid relative manifest file or SHA-256")
    if not isinstance(task_id, str) or not re.fullmatch("[a-zA-Z0-9_-]{1,128}", task_id):
        raise ValueError("Invalid task ID")
    if not re.fullmatch("[0-9a-f]{64}", sha):
        raise ValueError("Invalid request SHA-256")
    return task_id, ledger.ref_path(root, dict(path=path, sha256=sha)), sha


def run(template, config):
    mode = config.get("mode", "inspect")
    if template not in MODES:
        raise ValueError("Unknown template")
    if mode == "inspect":
        from .diagnostics import inspect_pipeline
        return dict(template=template, modes=list(MODES[template]), code=ledger.code_id(),
                    check=inspect_pipeline())
    if mode not in MODES[template] or config.get("execute") is not (template == "update"):
        raise ValueError("This mode or execution flag is not allowed by the template")
    root = Path(config.get("data_path", "/data")).resolve()
    parent = Path(config.get("output_path", "/output")).resolve()
    task_id, path, request_sha = _request(root, mode, config)
    request = read(path)
    signature = digest([template, mode, task_id, request_sha])
    dest = parent / task_id
    if dest.exists():
        document = read(dest / "receipt.json")
        if document["signature"] != signature:
            raise ValueError("Conflicting task ID")
        if "history" in document:
            ledger.ref_path(dest, document["history"])
        for key, pair in document.get("curves", {}).items():
            records.verify(dest / (key + ".npz"), pair["power"])
            records.verify(dest / (key + ".json"), pair["trace"])
        if document.get("selected"):
            records.verify(dest / "selected.pt", document["selected"])
        if mode == "build":
            for key in ("candidate", "forecast", "validation"):
                ledger.ref_path(dest, document["result"][key])
        return document
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent, prefix=".autonomous-") as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        result = _perform(template, mode, root, request, task_id, stage, request_sha)
        document = dict(mode=mode, task_id=task_id, signature=signature, **result)
        write(stage / "receipt.json", document)
        stage.rename(dest)
    return document


def effective(value, depth=0):
    if not isinstance(value, dict) or depth > 8:
        raise ValueError("Invalid task configuration")
    config = effective(value["default_config"], depth+1) if "default_config" in value else {}
    config.update({k: v for k, v in value.items() if k not in ("default_config", "params", "training_params")})
    for name in ("params", "training_params"):
        if name in value:
            config.update(effective(value[name], depth+1))
    return config


def main(template, directory):
    parser = ArgumentParser()
    parser.add_argument("--task_config_path", type=Path, default=directory / "task_config.json")
    parser.add_argument("--model_config_path", type=Path)
    args = parser.parse_args()
    cfg = effective(read(args.task_config_path))
    result = run(template, cfg)
    if "task_id" in result:
        path = Path(cfg.get("output_path", "/output")) / result["task_id"] / "receipt.json"
        result = dict(task_id=result["task_id"], receipt=str(path), sha256=file_sha256(path))
    print(json.dumps(result, ensure_ascii=False))
