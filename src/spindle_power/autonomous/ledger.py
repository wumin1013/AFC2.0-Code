"""Portable, immutable snapshots. A task reads one explicit parent, never 'latest'."""
from hashlib import sha256
from inspect import getsource
from pathlib import Path
import re
import shutil

from ..spindle_runtime.package import file_sha256, load_package
from ..spindle_runtime.full_position import uses_command_domain
from .records import condition_for, digest, empty_machine, identifier, read, verify
from .versions import artifact, freeze
from .decisions import snapshot
from . import fitting, records


# Digests from the accepted 2026-12-15 V2 template, independent of the host path.
LEGACY_CODE = "6ced010a499991b7b5cfe232ab3c3bbb3de9d765612da80b1f85cadbc10f0adf"
LEGACY_ALGORITHMS = "f41430560a013dbba249b0402fc4b9b890126f41b906832e0892e38cf1c8f4b7"
_ADAPTERS = {"tasks", "records", "ledger", "diagnostics", "segmentation", "batch"}
_NUMERIC = """
    __init__ common base_power base_timeline feed sample_rules experiment_protocol samples feed_samples
    feed_model feed_training models memory base_reference base_events base_greybox greybox_validation
    base_recovery recovery_validation condition metrics neural process_coordinates load_device
    main_stability measurement
""".split()


def _source_hashes(root):
    # Business file parsing and six-state inference belong to sample preparation.
    # Keep the prediction function itself and every model/decision dependency frozen.
    files = [p for name in ("autonomous", "spindle_runtime") for p in (root / name).glob("*.py")
             if p.stem not in {"raw_inputs", "digital", "raw_alignment", "business"}]
    files.extend(root / "load_prediction" / (name + ".py") for name in _NUMERIC)
    return {p.relative_to(root.parent).as_posix(): file_sha256(p) for p in files}


def _function_hash(fn):
    return sha256(getsource(fn).rstrip("\n").encode("utf-8")).hexdigest()


def code_id():
    from .business import infer
    hashes = _source_hashes(Path(__file__).resolve().parents[1])
    hashes["spindle_power/autonomous/business.py#infer"] = _function_hash(infer)
    return digest(hashes)


def algorithm_id():
    """Compare only protected code with the archived implementation, including shared adapters."""
    from . import business, tasks
    files = _source_hashes(Path(__file__).resolve().parents[1])
    protected = {k: v for k, v in files.items() if Path(k).stem not in _ADAPTERS}
    for fn in (business.infer, condition_for, empty_machine, records.retain, records.history,
               tasks._forecast, tasks._load_forecast, bind):
        module = fn.__module__.replace(".", "/")
        protected[f"{module}.py#{fn.__name__}"] = _function_hash(fn)
    return digest(protected)


def _verify_legacy(state, source):
    if state["code"] != LEGACY_CODE or algorithm_id() != LEGACY_ALGORITHMS:
        raise ValueError("History requires its frozen implementation. Use the original template or "
                         "reimport verified source packets into a new history")
    records.check_policy(state["policy"])
    if (snapshot(dict(state, snapshots={})) != state["snapshot"]
            or digest(state["snapshots"][state["snapshot"]]) != state["snapshot"]
            or state["log"][-1]["task_id"] != state["task_id"]):
        raise ValueError("Legacy snapshot or task binding differs")
    released = {k for k, event in state["events"].items() if event["released"]}
    needed = set()
    for condition, c in state["conditions"].items():
        needed.update([c["initial"], c["shared"], *c["active"].values()])
        for pending in c["pending"].values():
            needed.update(pending["candidates"].values())
        if c["source"]:
            needed.update(c["source"].values())
        for item in c["history"]:
            event, obs = item["event"], item["observation"]
            key = event["event_id"]
            row = state["events"][key]
            if (key not in released or event["machine_sn"] != state["machine_sn"]
                    or item["condition"] != condition or event["purpose"] != "development"
                    or any(row[k] != item[k] for k in ("event", "condition", "route", "plan_sha256"))
                    or row["feedback_sha256"] != obs["sha256"] or row["quality"] != obs["quality"]
                    or state["samples"][obs["source_sha256"]] != key):
                raise ValueError("Legacy history has inconsistent event bindings")
            records.verify_retained(source, item)
            released.remove(key)
    if released or not (needed - {None}) <= state["versions"].keys():
        raise ValueError("Legacy history lacks a released round or referenced version")
    for key, version in state["versions"].items():
        if not re.fullmatch("[0-9a-f]{64}", key):
            raise ValueError("Invalid legacy model key")
        model = load_package(artifact(source, key), expected_sha256=key)
        if version["action"] == "external":
            evidence = version["evidence"]
            if evidence["model_sha256"] != key or evidence["accepted"] is not True:
                raise ValueError("Legacy external model has no accepted source")
        else:
            binding = model["profile"]["autonomous"]
            if (binding["code"] != LEGACY_CODE or binding["policy"] != digest(state["policy"])
                    or binding["machine_sn"] != state["machine_sn"]
                    or any(version[k] != v for k, v in binding.items() if k != "memory")):
                raise ValueError("Legacy model and training history differ")


def ref_path(root, ref):
    path = (root / ref["path"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Task input must be mounted under data_path")
    return verify(path, ref["sha256"])


def receipt(root, ref):
    path = ref_path(root, ref)
    doc = read(path)
    if doc["task_id"] != identifier(ref["task_id"]):
        raise ValueError("Source task differs")
    return doc, path.parent


def fork(root, request, dest=None):
    ref = request.get("history")
    if not ref:
        if dest is None:
            raise ValueError("Prediction requires a frozen history")
        state = empty_machine(request["machine_sn"], request["policy"])
        state["code"] = code_id()
        state["snapshot"] = snapshot(state)
        return state, dest
    state, source = receipt(root, ref)
    if (state["machine_sn"] != request["machine_sn"] or state["schema"] != "afc.autonomous.1"
            or request.get("policy", state["policy"]) != state["policy"]):
        raise ValueError("Machine or frozen policy changed")
    if state["code"] != code_id():
        try:
            _verify_legacy(state, source)
        except (KeyError, IndexError, TypeError, OSError, ValueError) as exc:
            raise ValueError(f"Legacy history verification failed: {exc}. Restore the complete original "
                             "history, models and rounds, or reimport the verified source packets") from exc
    if dest is None:
        return state, source
    # Copy only named, checked objects. No task may write into a predecessor.
    for key in state["versions"]:
        if not re.fullmatch("[0-9a-f]{64}", key):
            raise ValueError("Invalid model key")
        (dest / "models").mkdir(exist_ok=True)
        shutil.copyfile(artifact(source, key), dest / "models" / (key + ".pt"))
        artifact(dest, key)
    for c in state["conditions"].values():
        for item in c["history"]:
            component = item["plan_sha256"]
            if not re.fullmatch("[0-9a-f]{64}", component):
                raise ValueError("Invalid history identifier")
            path = Path("rounds") / component
            (dest / path).mkdir(parents=True)
            for name, key in (("plan", item["sha256"]), ("feedback", item["observation"]["sha256"])):
                part = path / (name + ".npz")
                shutil.copyfile(source / part, dest / part)
                verify(dest / part, key)
    return state, dest


def bind(folder, state, entry, root, external, transfer):
    """Import a previously accepted version or preselect a transfer source before trial 1."""
    c = condition_for(state, entry)
    if entry["event"]["purpose"] != "development" or entry["event"]["order"] <= state["order"]:
        raise ValueError("Binding requires a prospective development plan")
    if c["history"] or c["shared"] or c["source"] or state["paused"] or state["calibration"]:
        raise ValueError("Bind a source before any target feedback")
    key = external["sha256"]
    evidence, _ = receipt(root, external["evidence"])
    if (evidence["model_sha256"] != key or evidence["task_id"] != external["task_id"]
            or type(evidence["available_before_order"]) is not int
            or evidence["accepted"] is not True or evidence["available_before_order"] > entry["event"]["order"]
            or evidence["isolated_excluded"] is not True or not evidence["training_events"]
            or not evidence["normalization_events"] or evidence.get("replay", False)):
        raise ValueError("Insufficient prior acceptance or training provenance")
    if not transfer and (evidence["machine_sn"] != state["machine_sn"] or
                         evidence["condition"] != entry["condition"] or not evidence["cells"]):
        raise ValueError("Only an accepted matching artifact may become active")
    path = ref_path(root, external)
    model = load_package(path, expected_sha256=key)
    if not uses_command_domain(model["profile"]) or not model["base_component"]:
        raise ValueError("Only complete command-domain packages can be imported")
    origin = model["profile"].get("autonomous", {})
    if origin.get("replay") or (not transfer and origin.get("memory")):
        raise ValueError("Import an uncorrected command-domain package, or use the complete history")
    if not transfer:
        if state["base"] is not None and digest(state["base"]) != digest(model["base_component"]):
            raise ValueError("Independent base differs across this machine")
        state["base"] = model["base_component"]
    if state["base"] is None:
        raise ValueError("Transfer requires the target's independent no-load calibration")
    target = folder / "models" / (key + ".pt")
    target.parent.mkdir(exist_ok=True)
    if not target.exists():
        shutil.copyfile(path, target)
    verify(target, key)
    state["versions"].setdefault(key, dict(scopes=evidence["cells"], task_id=external["task_id"],
                                            action="external", evidence=evidence))
    if transfer:
        direct = freeze(folder, state, entry, "direct", key, fitting.replace_base(model, state["base"]),
                        [], evidence["cells"], remember=False)
        c["source"] = dict(sha=key, direct=direct)
    else:
        c["shared"] = c["initial"] = key
    state["conditions"][entry["condition"]] = c
    state["available_from"] = max(state.get("available_from", 0), evidence["available_before_order"])
    return dict(snapshot=snapshot(state), source=key, transfer=transfer)
