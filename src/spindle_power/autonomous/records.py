"""Immutable tensor packets and machine-specific release histories."""
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil

import numpy as np

from ..spindle_runtime.package import file_sha256
from .criteria import QUALITY, check_policy


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def digest(value):
    return sha256(encode(value)).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    with Path(path).open("xb") as stream:
        stream.write(encode(value) + b"\n")
    return file_sha256(path)


def verify(path, expected):
    if not isinstance(expected, str) or file_sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return path


def identifier(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Empty or invalid identifier")
    return value


def plan_packet(folder, event, arrays, metadata):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "plan.npz").open("xb") as f:
        np.savez_compressed(f, **arrays)
    return write(folder / "plan.json", dict(event=event, metadata=metadata,
                                            sha256=file_sha256(folder / "plan.npz")))


def feedback_packet(folder, plan_sha, observed, quality, source_sha):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "feedback.npz").open("xb") as f:
        np.savez_compressed(f, **observed)
    return write(folder / "feedback.json", dict(plan_sha256=plan_sha, quality=quality,
                                                source_sha256=source_sha,
                                                sha256=file_sha256(folder / "feedback.npz")))


def tensors(path, sha):
    with np.load(verify(path, sha), allow_pickle=False) as data:
        if len(data.files) != len(set(data.files)):
            raise ValueError("Duplicate tensor names")
        arrays = {k: data[k] for k in data.files}
    if any(x.dtype.kind not in "biuf" or np.isinf(x).any() for x in arrays.values()):
        raise ValueError("Only finite numeric tensors and explicit missing values are accepted")
    return arrays


def plan(path, sha, *, verify_source=True):
    """Recompute source labels on import. Task callers consume the verified numeric contract."""
    return _plan(read(verify(path, sha)), path.with_suffix(".npz"), sha, verify_source)


def _plan(doc, tensor_path, sha, verify_source):
    from ..spindle_runtime.sequence_request import SEQUENCE_KEYS, validate_sequence_inputs
    from .segmentation import PLAN_KEYS, check_sealed, verify_plan
    event, meta = doc["event"], doc["metadata"]
    for k in ("event_id", "machine_sn", "tool", "material", "program", "parameter_group", "part"):
        identifier(event[k])
    if event.get("tool_session") is not None:
        identifier(event["tool_session"])
    if (type(event["order"]) is not int or event["order"] < 0 or
            event["purpose"] not in ("development", "isolated", "retention")):
        raise ValueError("Invalid actual event order or purpose")
    for key in ("nc_file_sha256", "process_file_sha256", "context_file_sha256"):
        if not re.fullmatch("[0-9a-f]{64}", meta[key]):
            raise ValueError("Unbound business input")
    a = tensors(tensor_path, doc["sha256"])
    n = meta["source_count"]
    keys = {*SEQUENCE_KEYS, *PLAN_KEYS, "route_class", "operation", "record_id", "expected"}
    if (a.keys() != keys or n < 1 or a["features"].shape != (n, 20) or a["ap_ae_mm"].shape != (n, 2)
            or any(a[k].shape != (n,) for k in keys - {"features", "ap_ae_mm"})
            or any(a[k].dtype.kind != "b" for k in ("feature_valid", "expected"))
            or any(a[k].dtype.kind != "i" for k in ("route_class", "operation", "record_id"))):
        raise ValueError("Plan tensor contract differs or supervision present")
    validate_sequence_inputs({k: a[k] for k in SEQUENCE_KEYS}, meta)
    known = a["feature_valid"]
    if (not np.isfinite(a["features"]).all() or not (a["features"][known, :6] > 0).all()
            or not np.array_equal(a["expected"], (a["ap_ae_mm"] > 0).all(axis=1))):
        raise ValueError("Invalid cutting features or evaluation denominator")
    if ((a["record_id"] < 0).any() or (a["operation"] < 0).any()
            or not np.isin(a["route_class"], np.arange(-1, 6)).all()
            or not np.array_equal(a["route_class"] >= 0, known)):
        raise ValueError("Invalid record_id, operation or route_class")
    if verify_source:
        verify_plan(a, meta)
    check_sealed(a, meta)
    condition = digest([event["tool"], event["material"]])
    route = digest([condition, event["program"], meta["nc_file_sha256"], meta["process_file_sha256"],
                    event["parameter_group"], doc["sha256"]])
    return dict(**doc, route=route, condition=condition, plan_sha256=sha), a


def observation(path, sha, entry, arrays=None, *, verify_source=True):
    doc = read(verify(path, sha))
    if arrays is None:
        _, arrays = plan(path.with_name("plan.json"), entry["plan_sha256"], verify_source=verify_source)
    return _observation(doc, path.with_suffix(".npz"), entry, arrays, verify_source)


def _observation(doc, tensor_path, entry, arrays, verify_source):
    if doc["plan_sha256"] != entry["plan_sha256"] or not re.fullmatch("[0-9a-f]{64}", doc["source_sha256"]):
        raise ValueError("Observation is not bound to the executed plan")
    if any(type(doc["quality"][k]) is not bool for k in QUALITY):
        raise ValueError("Missing or invalid whole-round quality evidence")
    a = tensors(tensor_path, doc["sha256"])
    flags = {"score", "residual", "steady", "spindle_stable"}
    required = {"measured_w", "feed_measured", "rpm_measured", "reference_w", *flags}
    if (a.keys() - {"idle_state"} != required or
            any(x.shape != (entry["metadata"]["source_count"],) for x in a.values()) or
            any(a[k].dtype.kind != "b" for k in flags) or
            any(a[k].dtype.kind != "f" for k in ("measured_w", "feed_measured", "rpm_measured", "reference_w"))
            or ("idle_state" in a and (a["idle_state"].dtype.kind != "i"
                                       or not np.isin(a["idle_state"], [-1, 0, 1, 2]).all()))):
        raise ValueError("Supervision tensor contract differs")
    check_masks(arrays, a)
    if verify_source:
        from .business import measured_steady
        if not np.array_equal(a["steady"], measured_steady(arrays, a)):
            raise ValueError("Feedback steady mask differs from process intervals and measured MRR")
    return doc, a


def check_masks(arrays, a):
    """Only check implications of the sealed masks. Never infer new eligibility here."""
    feed, rpm = a["feed_measured"], a["rpm_measured"]
    if np.any(a["score"] & ~np.isfinite(a["measured_w"])):
        raise ValueError("Feedback score requires a finite power measurement")
    valid = a["score"] & arrays["feature_valid"] & arrays["expected"] & np.isfinite(feed) & (feed >= 0)
    if np.any(a["residual"] & ~valid):
        raise ValueError("Feedback residual mask outside aligned cutting points")
    possible = (arrays["steady_candidate"] & a["residual"] & a["spindle_stable"]
                & (feed > 0) & np.isfinite(rpm) & (rpm > 0))
    if np.any(a["steady"] & ~possible):
        raise ValueError("Feedback steady mask outside eligible points")
    if "idle_state" in a and np.any((a["idle_state"] >= 0) & (arrays["expected"] | ~a["score"])):
        raise ValueError("Feedback idle_state outside aligned noncontact points")


def verify_retained(folder, item):
    """Check legacy evidence using the embedded documents and their original NPZ hashes."""
    key = item["plan_sha256"]
    if not re.fullmatch("[0-9a-f]{64}", key):
        raise ValueError("Invalid retained plan identifier")
    source = folder / "rounds" / key
    plan_doc = {k: item[k] for k in ("event", "metadata", "sha256")}
    if sha256(encode(plan_doc) + b"\n").hexdigest() != key:
        raise ValueError("Retained plan metadata or tensor binding differs")
    entry, a = _plan(plan_doc, source / "plan.npz", key, False)
    if entry["condition"] != item["condition"] or entry["route"] != item["route"]:
        raise ValueError("Retained plan condition or route differs")
    _observation(item["observation"], source / "feedback.npz", entry, a, False)


def empty_machine(sn, policy):
    check_policy(policy)
    return dict(schema="afc.autonomous.1", machine_sn=identifier(sn), policy=policy, order=-1,
                conditions={}, events={}, samples={}, versions={}, snapshots={}, base=None, idle_bias={},
                paused=[], calibration=None, log=[], replay=False)


def condition_for(machine, entry):
    event, meta = entry["event"], entry["metadata"]
    if event["machine_sn"] != machine["machine_sn"]:
        raise ValueError("Wrong machine")
    policy = machine["policy"]
    held_program = (event["program"] in policy["isolated_programs"] or
                    meta["nc_file_sha256"] in policy["isolated_programs"])
    held_part = event["part"] in policy["isolated_parts"]
    if (held_program or held_part) and event["purpose"] == "development":
        raise ValueError("Isolated program or workpiece cannot be released")
    if event["purpose"] == "isolated" and not (held_program and held_part):
        raise ValueError("Reserve the isolated program and associated part before fitting")
    if event["purpose"] == "retention" and not held_part:
        raise ValueError("Retention requires an independently reserved part")
    if event["order"] < machine.get("available_from", 0):
        raise ValueError("Imported source was not yet available")
    geometry = [meta["diameter_mm"], meta["teeth"]]
    c = machine["conditions"].get(entry["condition"], dict(
        tool=event["tool"], material=event["material"], geometry=geometry, routes={}, active={},
        initial=None, shared=None, history=[], pending={}, offers={}, source=None))
    if c["geometry"] != geometry:
        raise ValueError("Tool geometry changed within condition")
    return c


def retain(folder, entry, doc, plan_path, obs_path):
    dest = folder / "rounds" / entry["plan_sha256"]
    dest.mkdir(parents=True)
    for src, name, sha in ((plan_path, "plan", entry["sha256"]), (obs_path, "feedback", doc["sha256"])):
        target = dest / (name + ".npz")
        shutil.copyfile(src.with_suffix(".npz"), target)
        verify(target, sha)
    return dict(**entry, observation=doc)


def history(folder, c, base, program=None):
    from .criteria import feedback
    records = []
    for item in c["history"]:
        e = item["event"]
        if program is not None and e["program"] != program:
            continue
        d = folder / "rounds" / item["plan_sha256"]
        a = tensors(d / "plan.npz", item["sha256"])
        obs = tensors(d / "feedback.npz", item["observation"]["sha256"])
        record = feedback(a, obs, base)
        records.append(dict(**record, **{k: e[k] for k in ("event_id", "program", "parameter_group")},
                            entry=item, arrays=a))
    return records
