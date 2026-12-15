"""Train and freeze immutable candidates. The active routing table is separate."""
from dataclasses import asdict
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd

from ..load_prediction.memory import PositionMemory
from ..spindle_runtime.package import load_package, save_package, state_sha256
from . import criteria, fitting
from .records import history, digest, verify


def artifact(folder, key):
    return verify(folder / "models" / (key + ".pt"), key)


def context(entry, weights):
    e, meta = entry["event"], entry["metadata"]
    return dict(program_version=meta["nc_file_sha256"], process_version=meta["process_file_sha256"],
                parameter_group=entry["route"], tool_session=e.get("tool_session"),
                condition_id=entry["condition"], main_version=weights, residual_version=weights,
                protocol_version="autonomous.1")


def offsets(package, entry, a):
    offset = np.zeros(len(a["line"]))
    data = package["profile"].get("autonomous", {})
    if data.get("memory") and entry["event"].get("tool_session"):
        memory = PositionMemory(**data["memory"])
        identity = context(entry, data["weights"])
        for i in np.flatnonzero(a["feature_valid"]):
            offset[i] = memory.predict(identity, a["line"][i], a["segment_mm"][i],
                                       instance=a["execution_instance"][i], event_order=entry["event"]["order"])
    return offset


def predict(path, entry, a, *, corrected=True):
    from .business import infer
    offset = (offsets(load_package(path), entry, a) if corrected else np.zeros(len(a["line"])))
    return infer(a, entry["metadata"], path, offset)


def deviations(records, package, path, *, physical=False):
    for r in records:
        power, _ = predict(path, r["entry"], r["arrays"], corrected=False)
        r["e"] = r["y"] - power[:, 4]
        if not np.isfinite(r["e"][r["residual"]]).all():
            raise ValueError("No residual prediction at an eligible feedback point")
        if physical:
            mask = r["steady"]
            x = r["features"][mask].copy()
            x[:, 2], x[:, 3] = r["feed_measured"][mask], r["rpm_measured"][mask]
            r["d"] = np.full(len(power), np.nan)
            if len(x):
                r["d"][mask] = r["y"][mask] - fitting.predict_main(package, x)


def replay_memory(records, weights):
    memory = PositionMemory()
    for r in records:
        entry = r["entry"]
        mask = r["residual"]
        if not mask.any() or not entry["event"].get("tool_session"):
            continue
        frame = pd.DataFrame({k: r[k][mask] for k in ("line", "segment_mm", "execution_instance")})
        memory.update_round(context(entry, weights), frame, r["e"][mask], event_order=entry["event"]["order"],
                            healthy=True, no_alarm=True, complete=True, aligned=True)
    return asdict(memory) if memory.entries else None


def freeze(folder, state, entry, action, parent, model, records, scopes, *, remember=True):
    root = folder / "models"
    root.mkdir(exist_ok=True)
    args = (model["state"], model["profile"], model["base_component"])
    weights = state_sha256(args[0])
    training = [r["event_id"] for r in records]
    binding = dict(machine_sn=state["machine_sn"], condition=entry["condition"], action=action,
                   parent=parent, weights=weights, order=state["order"], policy=digest(state["policy"]),
                   scopes=scopes, history=training, code=state["code"], replay=state.get("replay", False))
    with TemporaryDirectory(dir=root) as tmp:
        # Recompute from raw history, always before applying the position correction.
        if remember:
            if action != "Am":
                raw = Path(tmp) / "uncorrected.pt"
                save_package(raw, *args)
                deviations(records, model, raw)
            memory = replay_memory(records, weights)
            if action == "Am":
                if not memory:
                    return None
                test = dict(entry, event={**entry["event"], "order": state["order"] + 1})
                old = offsets(model, test, records[-1]["arrays"])
                new = offsets(dict(profile=dict(autonomous=dict(memory=memory, weights=weights))),
                              test, records[-1]["arrays"])
                if np.array_equal(old, new):
                    return None
        else:
            memory = None
        profile = dict(args[1], autonomous=dict(**binding, memory=memory))
        path = Path(tmp) / "candidate.pt"
        key = save_package(path, args[0], profile, args[2])["sha256"]
        destination = root / (key + ".pt")
        if not destination.exists():
            path.rename(destination)
        verify(destination, key)
    state["versions"][key] = dict(**binding, task_id=state["task_id"], fit=model.get("report", {}))
    return key


def current(state, c, route, cells):
    """Prefer the exact route, then the same condition's selected shared model.

    Cells describe previous coverage, not eligibility for prediction. A new
    parameter group still needs a valid plan and never inherits a private route.
    """
    if route in c["active"]:
        return c["active"][route]
    return c["shared"] if cells else None


def parameter_coverage(state, active, arrays):
    """Compare planned cutting cells to the pre-event version without expanding its scope."""
    policy = state["policy"]
    cells = criteria.cells_of(arrays, policy)
    outside = []
    if not cells:
        status = "no_valid_cutting_cells"
    elif active is None:
        status = "no_active_model"
    else:
        scopes = state["versions"][active]["scopes"]
        outside = [cell for cell in cells if cell not in scopes]
        status = "out_of_scope" if outside else "in_scope"
    return dict(status=status, planned_cells=cells, outside_cells=outside,
                vc_bin=policy["vc_bin"], fz_bin=policy["fz_bin"])


def parents(c):
    return digest([c["shared"], c["active"], c["source"]])


def propose(folder, state, c, entry, active):
    p, route, event = state["policy"], entry["route"], entry["event"]
    if route in c["pending"] or route in c["offers"]:
        return dict(status="already_frozen")
    if state["base"] is None:
        return dict(status="independent_no_load_required")
    records = history(folder, c, state["base"])
    if sum(bool(r["residual"].any()) for r in records) < 2:
        return dict(status="need_two_labelled_rounds")
    if not records[-1]["residual"].any():
        return dict(status="no_eligible_feedback")
    target = event["program"]
    candidates, issues, diagnostics = {}, {}, {}
    initial = active is None
    local = [r for r in records if r["program"] == target]
    cells = c["routes"][route]["cells"]
    required = {k: v["program"] for k, v in c["routes"].items() if k != route and
                current(state, c, k, v["cells"])}
    shared = c["shared"]
    local_parent = None if initial else load_package(artifact(folder, active))
    shared_parent = None if not shared else load_package(artifact(folder, shared))
    if not initial:
        deviations(records, shared_parent, artifact(folder, shared), physical=True)
    passed, diagnostics["physical"] = criteria.physical_evidence(records, p, target, initial)
    joint_hits = [] if initial else criteria.residual_evidence(records, p.get("br"))
    diagnostics["joint"] = joint_hits

    def build(action, key, subset, *, joint=False, position=False):
        source = load_package(artifact(folder, key)) if key else None
        try:
            model = source if position else fitting.fit_model(
                subset, action=action, parent=source, base=state["base"], policy=p,
                cells=passed if action in ("init", "Ap", "transfer") else set(), profile=None)
            scope = cells
            if joint:
                scope = sorted({tuple(cell) for k in (route, *required) for cell in c["routes"][k]["cells"]})
                scope = [list(cell) for cell in scope]
            result = freeze(folder, state, entry, action, key, model, subset, scope, remember=not initial)
            if result:
                candidates[action] = result
        except (ValueError, RuntimeError, FloatingPointError) as exc:
            issues[action] = str(exc)

    if initial:
        ready = bool(cells) and all(tuple(cell) in passed for cell in cells)
        if ready:
            build("init", None, records)
        else:
            issues["init"] = "missing_steady_geometry_or_rank"
        if c["source"]:
            build("transfer" if ready else "transfer_residual", c["source"]["sha"], records)
    else:
        if active != shared:
            # The private diagnostic must not overwrite the common parent's evidence.
            local = [dict(r) for r in local]
            deviations(local, local_parent, artifact(folder, active))
        hits = criteria.residual_evidence(local, p.get("br"))
        diagnostics["private"] = hits
        if event.get("tool_session"):
            build("Am", active, [r for r in local if r["entry"]["route"] == route], position=True)
        if criteria.qualifies(hits, route, False):
            build("Ar", active, local)
        if criteria.qualifies(joint_hits, route, True):
            build("Arc", shared, records, joint=True)
        if passed and any(list(cell) in cells for cell in passed):
            build("Ap", shared, records, joint=True)
    if candidates:
        c["pending"][route] = dict(parent=parents(c), owner=event["event_id"], target=target,
                                   candidates=candidates, initial=initial, required=required, protection={},
                                   session=event.get("tool_session"), order=event["order"])
    return dict(status="pending" if candidates else "hold" if active else "unbuilt",
                candidates=candidates, issues=issues, diagnostics=diagnostics, required=required)
