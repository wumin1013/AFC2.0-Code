"""Causal event processing. A release cannot participate in its own verdict."""
from copy import deepcopy

from . import criteria
from .records import condition_for, digest
from .versions import current, parents, propose


def selection(machine, entry, a):
    c = condition_for(machine, entry)
    route = entry["route"]
    active = current(machine, c, route, criteria.cells_of(a, machine["policy"]))
    chosen = dict(active=active, initial=c["initial"])
    if c["source"]:
        chosen["direct"] = c["source"]["direct"]
    if entry["event"]["purpose"] == "development":
        for target, b in c["pending"].items():
            if b["parent"] != parents(c):
                raise ValueError("Stale candidate parent")
            if target == route or route in b["required"]:
                for action, sha in b["candidates"].items():
                    if target == route or action in ("Arc", "Ap"):
                        chosen[target + "/" + action] = sha
        cal = machine["calibration"]
        if cal and active in cal["replacements"]:
            chosen["base"] = cal["replacements"][active]
    return chosen


def snapshot(machine):
    view = dict(base=machine["base"], conditions={
        key: {k: c[k] for k in ("shared", "active", "initial", "source")}
        for key, c in machine["conditions"].items()})
    sha = digest(view)
    machine["snapshots"][sha] = deepcopy(view)
    return sha


def invalidate(c):
    c["pending"].clear()
    c["offers"].clear()


def rollback(machine, sha):
    view = machine["snapshots"][sha]
    if machine["calibration"] or machine["paused"]:
        raise ValueError("Resolve base anomaly before rollback")
    machine["base"] = view["base"]
    for key, c in machine["conditions"].items():
        c.update(deepcopy(view["conditions"].get(key, dict(shared=None, initial=None, active={}, source=None))))
        invalidate(c)
    machine["idle_bias"] = {}
    return dict(restored=sha)


def apply_offer(machine, condition, route, sha):
    c = machine["conditions"][condition]
    b = c["offers"][route]
    if b["sha"] != sha or b["parent"] != parents(c) or machine["paused"] or machine["calibration"]:
        raise ValueError("Offer is stale or belongs to another version")
    if b["action"] in ("Arc", "Ap"):
        for key in b["required"]:
            c["active"][key] = sha
        c["shared"] = sha
    elif b["initial"]:
        if not c["initial"]:
            c["initial"] = sha
        # An additional unserved range may not displace the existing shared model.
        if not c["shared"]:
            c["shared"] = sha
    c["active"][route] = sha
    invalidate(c)
    return dict(selected=sha, action=b["action"], snapshot=snapshot(machine))


def gain(scores, before, after):
    old = scores.get(before, {}).get("mae")
    new = scores.get(after, {}).get("mae")
    return None if old is None or new is None else old - new


def _judge(c, entry, chosen, scores, policy, *, qualified=True):
    log, route, event = [], entry["route"], entry["event"]
    for target, b in list(c["pending"].items()):
        if b["parent"] != parents(c):
            del c["pending"][target]
            log.append(dict(status="invalid_parent", owner=b["owner"]))
            continue
        if route != target and route not in b["required"]:
            continue
        values = {k: gain(scores, chosen["active"], sha) for k, sha in b["candidates"].items()}
        if route != target:
            if not any(k in values for k in ("Ap", "Arc")):
                continue
            # Keep the first quality-approved return even if its coverage is insufficient.
            pair = b["protection"].setdefault(route, dict(event_id=event["event_id"],
                                                          qualified=qualified, gains=values))
            log.append(dict(status="protection", owner=b["owner"], evidence=pair))
            continue
        del c["pending"][target]
        reasons = {}
        if b["initial"]:
            values = {k: scores.get(sha, {}).get("mae") for k, sha in b["candidates"].items()}
        if not qualified:
            action = "A0"
            reasons = {k: "insufficient_coverage" for k in values}
        elif b["initial"]:
            passed = {k: v for k, v in values.items()
                      if v is not None and "T_init" in policy and v <= policy["T_init"]}
            action = min(passed, key=passed.get) if passed else "A0"
            if not passed:
                reasons["initial"] = "unverified_or_over_limit"
        else:
            if "Am" in values and event.get("tool_session") != b["session"]:
                values["Am"] = None
            action, reasons = criteria.choose(values, b["protection"], b["required"], policy)
        row = dict(owner=b["owner"], status="offer" if action != "A0" else "hold", action=action,
                   initial=b["initial"], protection=b["protection"], reasons=reasons)
        row["mae" if b["initial"] else "gains"] = values
        if action != "A0":
            row["sha"] = b["candidates"][action]
            c["offers"][target] = dict(**row, parent=b["parent"], required=b["required"])
        log.append(row)
    return log


def _base_check(machine, route, chosen, scores, *, qualified=True):
    actual = scores.get(chosen["active"], {}).get("idle_bias", {})
    limit = machine["policy"].get("b0")
    prior = machine["idle_bias"]
    machine["idle_bias"] = actual
    alarm = {k.split("/")[0] for k in actual.keys() & prior.keys()
             if criteria.direction([actual[k], prior[k]], limit)}
    if alarm:
        machine["paused"] = sorted(set(machine["paused"]) | alarm)
        for other in machine["conditions"].values():
            invalidate(other)
    cal = machine["calibration"]
    if cal and route in cal["required"]:
        g = gain(scores, chosen["active"], chosen.get("base"))
        program = cal["required"][route]
        limits = machine["policy"].get("epsilon", {})
        max_loss = limits.get(program, limits.get("*"))
        passed = qualified and g is not None and max_loss is not None and g >= -max_loss
        cal["protection"].setdefault(route, dict(gain=g, qualified=qualified, passed=passed))
        cal["ready"] = (cal["required"].keys() <= cal["protection"].keys()
                        and all(item["passed"] for item in cal["protection"].values()))
    return bool(machine["paused"] or cal)


def advance(folder, machine, entry, a, doc, result, chosen, retain_round, *, simulate=False):
    """Consume a *sealed* assessment and release the packet only after judging all parents."""
    c = condition_for(machine, entry)
    e, route = entry["event"], entry["route"]
    if e["event_id"] in machine["events"] or e["order"] <= machine["order"]:
        raise ValueError("Duplicate or out-of-order event")
    if doc["source_sha256"] in machine["samples"]:
        raise ValueError("Duplicate source observation")
    item = dict(event=e, route=route, condition=entry["condition"], plan_sha256=entry["plan_sha256"],
                source_sha256=doc["source_sha256"], feedback_sha256=doc["sha256"], selection=chosen,
                quality=doc["quality"], evaluation=result, released=False)
    machine["events"][e["event_id"]] = item
    machine["samples"][doc["source_sha256"]] = e["event_id"]
    machine["order"] = e["order"]
    if e["purpose"] != "development" or not result["quality_ok"]:
        item["status"] = "isolated" if e["purpose"] != "development" else "unqualified"
        if e["purpose"] == "development":
            machine["idle_bias"] = {}
        return item
    machine["conditions"][entry["condition"]] = c
    if route not in c["routes"]:
        nc = entry["metadata"]["nc_file_sha256"]
        if any(v["nc"] == nc and v["program"] != e["program"] for v in c["routes"].values()):
            raise ValueError("One NC cannot count as two independent programs")
        c["routes"][route] = dict(program=e["program"], group=e["parameter_group"], nc=nc,
                                  cells=criteria.cells_of(a, machine["policy"]))
        # A newly encountered route cannot be silently changed by an older joint proposal.
        if chosen["active"]:
            for b in c["pending"].values():
                for action in ("Arc", "Ap"):
                    b["candidates"].pop(action, None)
            for k, offer in list(c["offers"].items()):
                if offer["action"] in ("Arc", "Ap"):
                    del c["offers"][k]
    if _base_check(machine, route, chosen, result["scores"], qualified=result["qualified"]):
        item["status"] = "paused_for_independent_calibration"
        return item
    item["decisions"] = _judge(c, entry, chosen, result["scores"], machine["policy"],
                               qualified=result["qualified"])
    if simulate and route in c["offers"]:
        item["simulated"] = apply_offer(machine, entry["condition"], route, c["offers"][route]["sha"])
    if not result["feedback_eligible"]:
        item["status"] = "no_training_labels"
        return item
    c["history"].append(retain_round())
    item.update(status="released", released=True)
    active = current(machine, c, route, c["routes"][route]["cells"])
    try:
        item["proposal"] = propose(folder, machine, c, entry, active)
    except (ValueError, RuntimeError, FloatingPointError) as exc:
        item["proposal"] = dict(status="fit_failed", reason=str(exc))
    return item
