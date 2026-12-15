"""Numerical decisions on complete rounds. All powers and limits are in W."""
from collections import defaultdict
import math

import numpy as np


ACTIONS = ("Am", "Ar", "Arc", "Ap")
STATES = ("steady", "startup", "braking")
QUALITY = ("complete", "healthy", "no_alarm", "aligned")


def check_policy(p):
    for name in ("version", "seed", "vc_bin", "fz_bin", "eta", "coverage",
                 "main_epochs", "residual_epochs", "lr", "isolated_programs", "isolated_parts"):
        if name not in p:
            raise ValueError("Missing frozen policy: " + name)
    if not isinstance(p["version"], str) or not p["version"].strip():
        raise ValueError("Missing policy version")
    for name in ("isolated_programs", "isolated_parts"):
        if not isinstance(p[name], list) or not all(type(x) is str and x for x in p[name]):
            raise ValueError("Invalid exclusion list")
    for name in ("vc_bin", "fz_bin", "eta", "coverage", "lr", "b0", "bp", "br",
                 "delta", "delta0", "epsilon0", "lambda", "T_init", "T0"):
        if name in p:
            x = p[name]
            if type(x) not in (float, int) or not math.isfinite(x) or x < 0:
                raise ValueError("Invalid threshold: " + name)
    for name in ("main_epochs", "residual_epochs", "seed"):
        if type(p[name]) is not int or p[name] < int(name != "seed"):
            raise ValueError("Invalid training budget")
    if (min(p[k] for k in ("vc_bin", "fz_bin", "eta", "coverage", "lr")) <= 0
            or max(p["eta"], p["coverage"]) > 1):
        raise ValueError("Invalid bin, optimiser, coverage or identifiability limit")
    for v in p.get("epsilon", {}).values():
        if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
            raise ValueError("Invalid program degradation limit")


def direction(values, b):
    if b is None or not len(values) or not np.isfinite(values).all():
        return 0
    return int(min(values) > b) - int(max(values) < -b)


def coordinates(x, p):
    from ..load_prediction.samples import physical_quantities
    q = physical_quantities(x[:, :6])
    vc, fz = q["vc_m_s"], q["fz_mm"]
    bins = np.floor(np.c_[vc / p["vc_bin"], fz / p["fz_bin"]]).astype(int)
    return bins, np.c_[q["mrr_mm3_s"] / 1000, vc * q["equivalent_edge_mm"]]


def cells_of(a, policy):
    bins, _ = coordinates(a["features"][a["feature_valid"] & a["expected"]], policy)
    return sorted(np.unique(bins, axis=0).tolist())


def identifiable(matrix, nominal, eta):
    """A change of feed on a single nominal geometry cannot establish rank."""
    norms = np.linalg.norm(matrix, axis=0)
    ratio, rank = 0., 0
    if min(norms) > 0:
        scaled = matrix / norms
        rank = int(np.linalg.matrix_rank(scaled))
        s = np.linalg.svd(scaled, compute_uv=False)
        if len(s) > 1:
            ratio = float(s[-1] / s[0])
    # Remove commanded feed/speed. Compare just the shear/edge geometry factors.
    ap, ae, diameter, z = nominal[:, [0, 1, 4, 5]].T
    shape = ae / (diameter * z * np.arccos(np.clip(1 - 2 * ae / diameter, -1, 1)))
    varied = not np.allclose(shape, shape[0], rtol=1e-7, atol=1e-12)
    return dict(rank=rank, ratio=ratio, varied=varied, n=len(matrix),
                ok=bool(rank == 2 and varied and ratio >= eta))


def physical_evidence(records, policy, target, initial):
    groups = defaultdict(list)
    for a in records:
        use = np.flatnonzero(a["steady"])
        x = a["features"][use].astype(float)
        x[:, 2], x[:, 3] = a["feed_measured"][use], a["rpm_measured"][use]
        bins, matrix = coordinates(x, policy)
        for cell in np.unique(bins, axis=0):
            mask = (bins == cell).all(axis=1)
            ids = use[mask]
            d = None if initial else float(np.median(a["d"][ids]))
            groups[tuple(cell.tolist())].append((a["program"], d, matrix[mask], a["features"][ids]))
    passed, report = set(), []
    for cell, rows in groups.items():
        check = identifiable(np.vstack([v[2] for v in rows]), np.vstack([v[3] for v in rows]), policy["eta"])
        latest = defaultdict(list)
        for program, d, *_ in rows:
            if d is not None:
                latest[program].append(d)
        pairs = {key: v[-2:] for key, v in latest.items() if len(v) >= 2}
        consistent = (target in pairs and len(pairs) >= 2
                      and direction(sum(pairs.values(), []), policy.get("bp")) != 0)
        report.append(dict(cell=list(cell), latest=pairs, consistent=consistent, **check))
        if check["ok"] and (initial or consistent):
            passed.add(cell)
    return passed, report


def residual_evidence(records, limit):
    history = defaultdict(list)
    for a in records:
        groups = defaultdict(list)
        for i in np.flatnonzero(a["residual"]):
            key = (a["program"], a["entry"]["route"], int(a["route_class"][i]), int(a["line"][i]))
            groups[key].append(a["e"][i])
        for key, values in groups.items():
            history[key].append(float(np.median(values)))
    hits = defaultdict(list)
    for (program, group, route, line), values in history.items():
        sign = direction(values[-2:], limit) if len(values) >= 2 else 0
        if sign:
            hits[program, group, route, sign].append(dict(line=line, e=values[-2:]))
    return [dict(program=k[0], group=k[1], route=k[2], sign=k[3], segments=v)
            for k, v in hits.items() if len(v) >= 2]


def qualifies(hits, target, joint):
    for item in hits:
        if item["group"] != target:
            continue
        if not joint or any(other["program"] != item["program"] and
                            (other["route"], other["sign"]) == (item["route"], item["sign"])
                            for other in hits):
            return True
    return False


def feedback(a, observed, base):
    """Record idle wins. No extrapolation outside independent steady calibration."""
    r = observed.copy()
    reference = r["reference_w"].copy()
    missing = ~np.isfinite(reference)
    if base is not None:
        reference[missing] = np.interp(a["command_rpm"][missing], base["speeds_rpm"],
                                       base["powers_w"], left=np.nan, right=np.nan)
    valid = (a["expected"] & a["feature_valid"] & r["score"] & np.isfinite(r["measured_w"]))
    label = valid & np.isfinite(reference)
    stable = label & r["steady"] & (r["feed_measured"] > 0) & (r["rpm_measured"] > 0)
    return dict(**{**a, **r, "steady": stable, "residual": label & r["residual"],
                   "reference_w": reference}, valid=valid,
                y=r["measured_w"] - reference, from_idle=int((~missing & label).sum()),
                from_calibration=int((missing & label).sum()))


def _common_positions(domain, observed, predictions):
    """Exclude models without predictions on this domain before intersecting observations."""
    mask = domain & observed
    participants = set()
    for key, finite in predictions.items():
        if (domain & finite).any():
            participants.add(key)
            mask &= finite
    if not participants:
        mask[:] = False
    return mask, participants


def scores(record, outputs, quality, policy):
    """Pair each metric on its own support. Only total power on planned cuts gates adoption."""
    measured, planned = record["measured_w"], record["expected"]
    aligned = record["score"] & np.isfinite(measured)
    valid = record["valid"] & aligned
    for sha, power in outputs.items():
        if power.shape != (len(measured), 5):
            raise ValueError(f"Model {sha}: expected {len(measured)} rows of five power outputs")

    total = {k: np.isfinite(p[:, 0]) for k, p in outputs.items()}
    common, models = _common_positions(planned, valid, total)
    cut, cut_models = _common_positions(planned, valid & np.isfinite(record["y"]),
                                        {k: np.isfinite(p[:, 4]) for k, p in outputs.items()})
    interval, interval_models = _common_positions(
        planned, valid, {k: np.isfinite(p[:, 1:3]).all(axis=1) & (p[:, 1] <= p[:, 2])
                         for k, p in outputs.items()})
    full, full_models = _common_positions(np.ones_like(planned), aligned, total)
    stages = []
    if "idle_state" in record:
        for i, name in enumerate(STATES):
            domain = ~planned & (record["idle_state"] == i)
            mask, participants = _common_positions(domain, aligned, total)
            monitor = domain & aligned & np.isfinite(record["command_rpm"])
            stages.append((name, mask, participants, monitor))

    n, expected = int(common.sum()), int(planned.sum())
    coverage = n / expected if expected else None
    quality_ok = all(quality[k] is True for k in QUALITY)
    labels = valid & np.isfinite(record["y"]) & (record["steady"] | record["residual"])
    scored_cells = cells_of(dict(record, feature_valid=common), policy)
    result = dict(quality_ok=quality_ok, feedback_eligible=quality_ok and bool(labels.any()),
                  qualified=bool(quality_ok and n and coverage >= policy["coverage"]),
                  points=n, expected=expected, coverage=coverage,
                  from_idle=record["from_idle"], from_calibration=record["from_calibration"],
                  missing_cells=[cell for cell in cells_of(record, policy) if cell not in scored_cells],
                  no_output_models=sorted(outputs.keys() - models) if expected else [], scores={})

    def mae(truth, prediction, mask):
        return float(np.abs(truth[mask] - prediction[mask]).mean()) if mask.any() else None

    for sha, power in outputs.items():
        idle, idle_points, deviations = {}, {}, {}
        for name, mask, participants, observed in stages:
            idle[name] = mae(measured, power[:, 0], mask) if sha in participants else None
            idle_points[name] = int(mask.sum()) if sha in participants else 0
            # A candidate's missing idle points cannot suppress a machine alarm.
            monitor = observed & total[sha]
            for speed in np.unique(record["command_rpm"][monitor]):
                loc = monitor & (record["command_rpm"] == speed)
                deviations[f"{name}/{speed}"] = float(np.median(measured[loc] - power[loc, 0]))
        bounds = int(interval.sum()) if sha in interval_models else 0
        result["scores"][sha] = dict(
            mae=mae(measured, power[:, 0], common) if sha in models else None,
            points=n if sha in models else 0,
            full_mae=mae(measured, power[:, 0], full) if sha in full_models else None,
            full_points=int(full.sum()) if sha in full_models else 0,
            cutting_mae=mae(record["y"], power[:, 4], cut) if sha in cut_models else None,
            cutting_points=int(cut.sum()) if sha in cut_models else 0,
            idle_mae=idle, idle_points=idle_points, idle_bias=deviations, interval_points=bounds,
            coverage90=float(((measured[interval] >= power[interval, 1]) &
                              (measured[interval] <= power[interval, 2])).mean()) if bounds else None)
    return result


def choose(gains, protection, required, policy):
    """Missing thresholds and missing paired scores never pass the test."""
    accepted, reasons = {}, {}
    for action, gain in gains.items():
        if gain is None or "delta" not in policy or "lambda" not in policy or gain <= policy["delta"]:
            reasons[action] = "missing_pair_or_insufficient_gain"
            continue
        if action in ("Arc", "Ap"):
            if not required.keys() <= protection.keys():
                reasons[action] = "missing_protection"
                continue
            allowed = policy.get("epsilon", {})
            for scope, name in required.items():
                value = protection[scope]["gains"].get(action)
                lim = allowed.get(name, allowed.get("*"))
                if not protection[scope].get("qualified", True) or value is None or lim is None or value < -lim:
                    reasons[action] = "protection_failed:" + name
                    break
        if action not in reasons:
            accepted[action] = gain
    if not accepted:
        return "A0", reasons
    best = max(accepted.values())
    return next(a for a in ACTIONS if a in accepted and best - accepted[a] <= policy["lambda"]), reasons
