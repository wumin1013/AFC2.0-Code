"""Independent no-load calibration and whole-machine base replacement."""
from pathlib import Path

from ..spindle_runtime.package import load_package
from . import decisions, fitting, versions
from .criteria import STATES
from .records import digest, history, tensors


def _files(machine, files):
    train, validation, manifest = [], [], []
    seen = set(machine["samples"])
    last = machine["order"]
    for item in files:
        if item["machine_sn"] != machine["machine_sn"] or item["independent"] is not True:
            raise ValueError("No-load files must be independent and from this machine")
        if type(item["order"]) is not int or item["order"] <= last or item["order"] < 0:
            raise ValueError("No-load files must follow chronological event order")
        if item["role"] not in ("train", "validation") or (validation and item["role"] == "train"):
            raise ValueError("All calibration files must precede validation files")
        if item["sha256"] in seen:
            raise ValueError("Duplicate no-load file")
        data = tensors(Path(item["path"]), item["sha256"])
        if set(data) != {"time_s", "rpm_measured", "measured_w"}:
            raise ValueError("No-load NPZ requires exactly time_s, rpm_measured and measured_w")
        seen.add(item["sha256"])
        last = item["order"]
        (train if item["role"] == "train" else validation).append(data)
        manifest.append({k: item[k] for k in ("machine_sn", "order", "role", "sha256", "independent")})
    return train, validation, manifest


def _passes(machine, report):
    p = machine["policy"]
    scores = report["mae_w"]
    if machine["base"] is None:
        return {state: "T0" in p and scores[state] <= p["T0"] for state in STATES}
    gains = {state: report["previous_mae_w"][state] - scores[state] for state in STATES}
    report["gain_w"] = gains
    return {state: (("delta0" in p and gain > p["delta0"]) if state in machine["paused"] else
                    ("epsilon0" in p and gain >= -p["epsilon0"])) for state, gain in gains.items()}


def _parent(machine):
    return digest(dict(base=machine["base"], paused=machine["paused"], policy=machine["policy"],
                       conditions={k: [versions.parents(c), c["routes"]]
                                   for k, c in machine["conditions"].items()}))


def _prepare_versions(folder, staged, base):
    """Rebuild compatible position snapshots with the candidate base, without refitting cutting."""
    required, replacements = {}, {}
    for condition, c in staged["conditions"].items():
        routes = {}
        for route, info in c["routes"].items():
            key = versions.current(staged, c, route, info["cells"])
            if key:
                routes[route] = key
                required[route] = info["program"]
        if not c["active"].keys() <= routes.keys():
            raise ValueError("Missing original program scope for base protection")
        direct = c["source"]["direct"] if c["source"] else None
        keys = {c["shared"], direct, *c["active"].values()} - {None}
        if not keys:
            continue
        # Only originally released records are eligible. Missing same-record
        # idle references will now be reconstructed from the new calibration.
        records = history(folder, c, base)
        for old in sorted(keys):
            parent = load_package(versions.artifact(folder, old))
            model = fitting.replace_base(parent, base)
            selected = [r for r in records if routes.get(r["entry"]["route"]) == old]
            # Source-only transfer remains a zero-target-feedback comparator.
            if old == direct:
                selected = []
            replacements[old] = versions.freeze(
                folder, staged, dict(condition=condition), "base", old, model, selected,
                staged["versions"][old]["scopes"], remember=bool(selected))
    return required, replacements


def begin(folder: Path, machine, files):
    """Freeze a base candidate after scoring later files. Never switch the active version here."""
    if machine["base"] is not None and not machine["paused"]:
        raise ValueError("Recalibration requires a confirmed no-load anomaly")
    if not set(machine["paused"]) <= set(STATES):
        raise ValueError("Unrecognized no-load anomaly")
    pending = machine["calibration"]
    if pending and pending["parent"] == _parent(machine) and not any(
            not x["passed"] for x in pending["protection"].values()):
        raise ValueError("A base candidate is already pending")
    train, validation, manifest = _files(machine, files)
    result = fitting.calibrate_base(train, validation, previous=machine["base"])
    base, report = result["base_component"], result["report"]
    fingerprints = report["train_sha256"] + [file["sha256"] for file in report["validation"]]
    if any(sha in machine["samples"] for sha in fingerprints):
        raise ValueError("Reused no-load observations")
    checks = _passes(machine, report)
    parent = _parent(machine)
    key = digest(dict(machine=machine["machine_sn"], parent=parent, files=manifest, base=base))
    receipt = dict(id=key, files=manifest, report=report, checks=checks, status="rejected")
    staged = dict(machine, versions=machine["versions"].copy(), order=manifest[-1]["order"])
    if all(checks.values()):
        required, replacements = _prepare_versions(folder, staged, base)
        staged["calibration"] = dict(id=key, parent=parent, base=base, required=required,
                                     replacements=replacements, protection={}, ready=not required)
        receipt.update(status="waiting_protection" if required else "ready",
                       required=required, replacements=replacements)
    # A completed holdout evaluation consumes the files even when the candidate
    # fails. An exception before this point leaves the database untouched.
    machine.update(staged)
    for sha in fingerprints + [item["sha256"] for item in manifest]:
        machine["samples"][sha] = key
    return receipt


def select_base(folder: Path, machine, id):
    """Explicitly select the very component and packages scored on the holdouts."""
    cal = machine["calibration"]
    if not cal or cal["id"] != id or cal["parent"] != _parent(machine):
        raise ValueError("Unknown or stale base candidate")
    if not cal["ready"] or not all(cal["protection"].get(k, {}).get("passed") is True
                                  for k in cal["required"]):
        raise ValueError("Original-program base protection is missing or failed")
    replacements = cal["replacements"]
    for old, new in replacements.items():
        model = load_package(versions.artifact(folder, new))
        if model["base_component"] != cal["base"] or model["profile"]["autonomous"]["parent"] != old:
            raise ValueError("Base candidate and replacement artifact differ")
    for c in machine["conditions"].values():
        if c["shared"]:
            c["shared"] = replacements[c["shared"]]
        c["active"] = {k: replacements[v] for k, v in c["active"].items()}
        if c["source"]:
            c["source"]["direct"] = replacements[c["source"]["direct"]]
        # c.initial remains frozen for cumulative evaluation.
        decisions.invalidate(c)
    machine.update(base=cal["base"], paused=[], calibration=None, idle_bias={})
    return dict(status="selected", id=id, replacements=replacements,
                protection=cal["protection"], snapshot=decisions.snapshot(machine))
