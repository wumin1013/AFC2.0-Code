"""First build on a declared fitting prefix, followed by one permanently held-out round."""
import shutil

import numpy as np

from . import calibration, criteria, decisions, ledger, records, versions
from .tasks import _read_feedback, _read_plan


def _check_target(state, entry, condition, *, holdout_route=None):
    event = entry["event"]
    if (event["purpose"] != "development" or event["order"] <= state["order"]
            or event["event_id"] in state["events"]):
        raise ValueError("build requires unique development events in strictly increasing order")
    if condition is not None and entry["condition"] != condition:
        raise ValueError("build requires the same tool and material condition")
    if holdout_route is not None and entry["route"] != holdout_route:
        raise ValueError("The holdout requires the same program and route as the final fitting round")
    return records.condition_for(state, entry)


def _record(state, entry, row, doc, assessment, chosen, training):
    event, source = entry["event"], doc["source_sha256"]
    if source in state["samples"]:
        raise ValueError("Duplicate observation in build fitting or holdout rounds")
    if training and not assessment["feedback_eligible"]:
        raise ValueError("Ineligible build fitting round: " + event["event_id"])
    item = dict(event=event, route=entry["route"], condition=entry["condition"],
                plan_sha256=entry["plan_sha256"], source_sha256=source, feedback_sha256=doc["sha256"],
                selection=chosen, quality=doc["quality"], evaluation=assessment, evidence=row,
                released=training, status="released" if training else "build_holdout")
    state["events"][event["event_id"]] = item
    state["samples"][source] = event["event_id"]
    state["order"] = event["order"]
    return item


def build(folder, root, req, state):
    """The terminal feedback is not opened until the candidate and its forecast are frozen."""
    rounds = req["rounds"]
    if (not isinstance(rounds, list) or len(rounds) < 3
            or any(not isinstance(row, dict) or row.keys() != {"plan", "feedback"} for row in rounds)):
        raise ValueError("build needs at least two fitting rounds and a final holdout, each with plan and feedback")
    files = [dict(f, path=ledger.ref_path(root, f)) for f in req["files"]]
    base = calibration.begin(folder, state, files)
    if base["status"] != "ready":
        raise ValueError(f"Independent base calibration failed: {base['checks']}")
    calibration.select_base(folder, state, base["id"])

    # A declared fitting prefix has one proposal boundary, even if an earlier
    # prefix would already qualify. No candidate exists during accumulation.
    key = None
    for row in rounds[:-1]:
        path, entry, arrays = _read_plan(root, row)
        condition = _check_target(state, entry, key)
        route, key = entry["route"], entry["condition"]
        if route not in condition["routes"]:
            e = entry["event"]
            nc = entry["metadata"]["nc_file_sha256"]
            if any(v["nc"] == nc and v["program"] != e["program"] for v in condition["routes"].values()):
                raise ValueError("One NC cannot count as two independent programs")
            condition["routes"][route] = dict(program=e["program"], group=e["parameter_group"],
                                              nc=nc, cells=criteria.cells_of(arrays, state["policy"]))
            state["conditions"][key] = condition
        feedback, doc, obs = _read_feedback(root, row, entry, arrays)
        score = criteria.scores(criteria.feedback(arrays, obs, state["base"]), {}, doc["quality"], state["policy"])
        item = _record(state, entry, row, doc, score, decisions.selection(state, entry, arrays), True)
        condition["history"].append(records.retain(folder, entry, doc, path, feedback))

    holdout = rounds[-1]
    _, test, arrays = _read_plan(root, holdout)
    _check_target(state, test, key, holdout_route=route)
    proposal = versions.propose(folder, state, condition, entry, None)
    item["proposal"] = proposal
    sha = proposal.get("candidates", {}).get("init")
    if not sha:
        raise ValueError(f"No initial candidate: {proposal['status']}, {proposal.get('issues', {})}")
    package = folder / "candidate.pt"
    shutil.copyfile(versions.artifact(folder, sha), package)
    records.verify(package, sha)
    chosen = decisions.selection(state, test, arrays)
    if set(chosen.values()) - {None} != {sha} or chosen["active"] is not None:
        raise ValueError("Unexpected build candidate selection")
    power, trace = versions.predict(package, test, arrays)
    if trace["model_sha256"] != sha or power.shape != (test["metadata"]["source_count"], 5):
        raise ValueError("Initial candidate or forecast shape differs")
    forecast = folder / "forecast.npz"
    with forecast.open("xb") as stream:
        np.savez_compressed(stream, power=power)
    frozen = dict(path=forecast.name, sha256=records.file_sha256(forecast))

    _, doc, obs = _read_feedback(root, holdout, test, arrays)
    predicted = records.tensors(forecast, frozen["sha256"])["power"]
    score = criteria.scores(criteria.feedback(arrays, obs, state["base"]), {sha: predicted},
                            doc["quality"], state["policy"])
    item = _record(state, test, holdout, doc, score, chosen, False)
    verdict = decisions._judge(condition, test, chosen, score["scores"], state["policy"],
                               qualified=score["qualified"])
    item["decisions"] = verdict
    candidate = dict(path=package.name, sha256=sha)
    validation = dict(mode="build", task_id=state["task_id"], candidate=candidate, forecast=frozen,
                      plan=holdout["plan"], feedback=holdout["feedback"], assessment=score, decisions=verdict)
    check = records.write(folder / "validation.json", validation)
    return dict(status=verdict[0]["status"], condition=key, route=route, decisions=verdict,
                training_events=state["versions"][sha]["history"], holdout_event=test["event"]["event_id"],
                candidate=candidate, forecast=frozen, validation=dict(path="validation.json", sha256=check),
                calibration=base)
