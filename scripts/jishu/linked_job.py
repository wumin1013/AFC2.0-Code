"""Assemble one local, SHA-bound V2 input from named task outputs and a prepared sample."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PureWindowsPath
import re
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "src")]
from import_spindle_v2 import INDEX, _hash_stream, _regular, _sha, _source, _unique
from spindle_power.autonomous import decisions, ledger, records, versions


def _json(payload):
    return json.loads(payload.decode("utf-8-sig"), object_pairs_hook=_unique)


def _directory(folder):
    if folder is None:
        return None
    path = Path(folder)
    _regular(path, directory=True)
    # Windows TEMP may use an 8.3 alias. Compare resolved members with that same canonical root.
    return path.resolve(strict=True)


def _member(name):
    info = ZipInfo(name)
    info.compress_type = ZIP_DEFLATED
    return info


class _Packet:
    """Allow only named dependencies. Hash the actual bytes written to the ZIP."""

    def __init__(self, archive):
        self.archive = archive
        self.files = {}

    def add(self, name, payload):
        if name in self.files:
            raise ValueError("Repeated dependency: " + name)
        self.archive.writestr(_member(name), payload)
        self.files[name] = sha256(payload).hexdigest()
        return dict(path=name, sha256=self.files[name])

    def document(self, folder, prefix, name):
        _regular(folder, directory=True)
        payload = _source(folder, name).read_bytes()
        return _json(payload), self.add(prefix + "/" + name, payload)

    def copy(self, folder, prefix, name, expected):
        full = prefix + "/" + name
        if full in self.files:
            raise ValueError("Repeated dependency: " + full)
        path = _source(folder, name)
        info = _member(full)
        info.file_size = path.stat().st_size
        with path.open("rb") as stream, self.archive.open(info, "w") as dest:
            copied = _hash_stream(stream, dest)
        if copied != _sha(expected, full):
            raise ValueError("SHA-256 mismatch: " + full)
        self.files[full] = copied

    def parent(self, folder):
        state, ref = self.document(folder, "previous", "history.json")
        if state["schema"] != "afc.autonomous.1" or state["replay"] is not False:
            raise ValueError("An operational autonomous history is required")
        ref["task_id"] = records.identifier(state["task_id"])
        if (folder / "receipt.json").exists():
            receipt = _json(_source(folder, "receipt.json").read_bytes())
            if (receipt["task_id"] != ref["task_id"] or receipt["history"] != dict(ref, path="history.json")):
                raise ValueError("Task receipt differs from history.json")
        for key in sorted(state["versions"]):
            self.copy(folder, "previous", "models/" + _sha(key, "model") + ".pt", key)
        for condition in state["conditions"].values():
            for item in condition["history"]:
                key = _sha(item["plan_sha256"], "retained plan")
                self.copy(folder, "previous", f"rounds/{key}/plan.npz", item["sha256"])
                self.copy(folder, "previous", f"rounds/{key}/feedback.npz", item["observation"]["sha256"])
        return state, ref

    def sample(self, folder, role):
        name = role + ".json"
        doc, ref = self.document(folder, "sample", name)
        self.copy(folder, "sample", role + ".npz", doc["sha256"])
        return ref

    def receipt(self, folder, name, mode):
        doc, ref = self.document(folder, name, "receipt.json")
        if doc["mode"] != mode or doc["replay"] is not False:
            raise ValueError("Unexpected task receipt for " + name)
        ref["task_id"] = records.identifier(doc["task_id"])
        return doc, ref


def _choice(state, sha):
    _sha(sha, "choice")
    offers = [(k, route) for k, condition in state["conditions"].items()
              for route, offer in condition["offers"].items()
              if offer["status"] == "offer" and offer["sha"] == sha]
    if len(offers) != 1 or sha not in state["versions"]:
        raise ValueError("Expected one applicable offer for the chosen SHA-256")
    key, route = offers[0]
    condition = state["conditions"][key]
    if state["paused"] or state["calibration"] or condition["offers"][route]["parent"] != versions.parents(condition):
        raise ValueError("Offer is stale or the machine is paused")
    return dict(condition=key, route=route, sha256=sha)


def _round(packet, state, request, plan, forecast, validation):
    request["plan"] = packet.sample(plan, "plan")
    entry, arrays = records.plan(plan / "plan.json", request["plan"]["sha256"], verify_source=False)
    event = entry["event"]
    if event["order"] <= state["order"] or event["event_id"] in state["events"]:
        raise ValueError("Duplicate or out-of-order event")
    chosen = decisions.selection(state, entry, arrays)
    active = chosen["active"]
    if forecast is None:
        # Do not enumerate the sample directory or read the feedback-bearing audit.
        if active:
            request["source_artifact"] = dict(sha256=active, task_id=state["versions"][active]["task_id"])
        elif not any(chosen.values()):
            raise ValueError("No selected model or frozen candidate for this sample")
        return

    prediction, request["forecast"] = packet.receipt(forecast, "forecast", "predict")
    binding = dict(history=request["history"]["sha256"], plan=request["plan"]["sha256"],
                   code=state["code"], selection=chosen)
    accepted = [binding]
    if state["code"] == ledger.LEGACY_CODE:
        accepted.append(dict(binding, parameter_coverage=versions.parameter_coverage(state, active, arrays)))
    if prediction["binding"] not in accepted or prediction["curves"].keys() != set(chosen.values()) - {None}:
        raise ValueError("Forecast history, model selection or executed plan differs")
    for key, curve in prediction["curves"].items():
        _sha(key, "forecast model")
        packet.copy(forecast, "forecast", key + ".npz", curve["power"])
        packet.copy(forecast, "forecast", key + ".json", curve["trace"])
    request["feedback"] = packet.sample(plan, "feedback")
    records.observation(plan / "feedback.json", request["feedback"]["sha256"], entry, arrays, verify_source=False)
    if validation is not None:
        scored, request["validation"] = packet.receipt(validation, "validation", "validate")
        if (scored["binding"] not in accepted or scored["forecast"] != request["forecast"]
                or scored["feedback"] != request["feedback"]["sha256"]):
            raise ValueError("Validation does not bind this forecast and feedback")


def assemble(mode, task_id, history, plan=None, forecast=None, validation=None, *, choice=None, synthetic=False):
    """Return ZIP bytes and the SHA-256 of afc_v2.json. No task or network access."""
    if mode not in ("select", "predict", "validate", "update") or type(synthetic) is not bool:
        raise ValueError("Invalid mode or synthetic flag")
    if (not isinstance(task_id, str) or not re.fullmatch("[a-zA-Z0-9_-]{1,128}", task_id)
            or PureWindowsPath(task_id + ".json").is_reserved()):
        raise ValueError("Invalid task ID")
    supplied = (plan is not None, forecast is not None, validation is not None, choice is not None)
    if supplied != (mode != "select", mode in ("validate", "update"), mode == "update", mode == "select"):
        raise ValueError("Missing or unexpected plan, forecast, validation or choice for " + mode)

    output = BytesIO()
    with ZipFile(output, "w") as archive:
        packet = _Packet(archive)
        state, parent = packet.parent(_directory(history))
        request = dict(machine_sn=state["machine_sn"], history=parent)
        if mode == "select":
            request.update(_choice(state, choice))
        else:
            _round(packet, state, request, _directory(plan), _directory(forecast), _directory(validation))
        job = packet.add(f"jobs/{task_id}.json", records.encode(request) + b"\n")
        index = dict(schema="afc.autonomous_input.2", synthetic=synthetic,
                     jobs=[dict(**job, mode=mode, task_id=task_id)], files=packet.files)
        payload = records.encode(index) + b"\n"
        archive.writestr(_member(INDEX), payload)
    return output.getvalue(), sha256(payload).hexdigest()
