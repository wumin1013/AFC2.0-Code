"""Check two independently executed synthetic V2 chains, including exact predecessor references."""
from argparse import ArgumentParser
from pathlib import Path
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from spindle_power.spindle_runtime.package import file_sha256, load_package


def read(path):
    return json.loads(path.read_bytes())


def chain(folder, remote):
    path = {mode: folder / (("out-" + mode) if remote else
                            "raw-build" if mode == "build" else "final-" + mode)
            for mode in ("build", "select", "predict", "validate", "update")}
    receipts = {k: read(p / "receipt.json") for k, p in path.items()}
    for k, doc in receipts.items():
        if doc["mode"] != k or doc["task_id"] != ("raw-build" if k == "build" else "final-" + k):
            raise ValueError("Mismatched task ID or mode for " + k)
        if "parameter_coverage" in str(doc):
            raise ValueError("Unexpected F/S flag")
        if "history" in doc and file_sha256(path[k] / "history.json") != doc["history"]["sha256"]:
            raise ValueError("History mismatch")
    first, selected, forecast, valid, update = receipts.values()
    key = first["result"]["candidate"]["sha256"]
    summary = update["result"]
    binding = forecast["binding"]
    for step in ("select", "predict", "validate", "update"):
        if remote:
            link = read(folder / ("linked-" + step + ".json"))
            if link["synthetic"] is not True or link["training_params"]["task_id"] != "final-" + step:
                raise ValueError("A synthetic chain is required")
    if (first["result"]["status"] != "offer" or first["result"]["training_events"] != ["event-3", "event-4"]
            or first["result"]["holdout_event"] != "event-5" or first["selected"] is not None
            or selected["selected"] != key or update["selected"] != key
            or binding["selection"]["active"] != key or binding["history"] != selected["history"]["sha256"]
            or valid["binding"] != binding or valid["assessment"] != summary["evaluation"]
            or valid["forecast"]["sha256"] != file_sha256(path["predict"] / "receipt.json")
            or summary["evidence"]["forecast"] != valid["forecast"]
            or summary["evidence"]["feedback"]["sha256"] != valid["feedback"]
            or summary["evidence"]["plan"]["sha256"] != binding["plan"]
            or summary["evidence"]["validation"]["sha256"] != file_sha256(path["validate"] / "receipt.json")
            or valid["assessment"]["points"] != 80 or not valid["assessment"]["qualified"]
            or not summary["released"] or summary["proposal"]["status"] != "pending"
            or set(summary["proposal"]["candidates"]) != {"Am", "Ar"}):
        raise ValueError("Broken predecessor binding, unexpected decision or holdout")
    for k in ("select", "update"):
        if file_sha256(path[k] / "selected.pt") != key:
            raise ValueError("Selected model has changed")
    for ext, kind in ((".npz", "power"), (".json", "trace")):
        if file_sha256(path["predict"] / (key + ext)) != forecast["curves"][key][kind]:
            raise ValueError("Prediction or trace mismatch")
    state = read(path["update"] / "history.json")
    if state["events"]["event-5"]["released"] or not state["events"]["spl-6"]["released"]:
        raise ValueError("Holdout was released or the new round was skipped")
    packages = {"init": load_package(path["build"] / "candidate.pt", expected_sha256=key)}
    for action, digest in summary["proposal"]["candidates"].items():
        packages[action] = load_package(path["update"] / "models" / (digest + ".pt"), expected_sha256=digest)
    with np.load(path["predict"] / (key + ".npz"), allow_pickle=False) as f:
        power = f["power"]
        if power.shape != (320, 5) or not np.isfinite(power).all():
            raise ValueError("Unexpected power output")
    info = dict(active=key, proposals=summary["proposal"]["candidates"], status=summary["proposal"]["status"],
                points=valid["assessment"]["points"], mae_w=valid["assessment"]["scores"][key]["mae"],
                receipts={k: file_sha256(p / "receipt.json") for k, p in path.items()})
    return info, power, packages


def compare(root):
    a, x, one = chain(root / "final-local", False)
    b, y, two = chain(root / "final", True)
    report = dict(local=a, cloud=b, max_abs_power_w=np.max(np.abs(x - y), axis=0).tolist(),
                  abs_mae_diff_w=abs(a["mae_w"] - b["mae_w"]), models={})
    for action in one:
        lhs, rhs = one[action], two[action]
        if lhs["state"].keys() != rhs["state"].keys() or lhs["base_component"] != rhs["base_component"]:
            raise ValueError("Inconsistent parameters or base model")
        delta = {}
        for k, u in lhs["state"].items():
            v = rhs["state"][k]
            if v.shape != u.shape or v.dtype != u.dtype:
                raise ValueError(k)
            delta[k] = float((u.double() - v.double()).abs().max()) if u.numel() else 0.
        report["models"][action] = dict(tensors=len(delta), max_abs=max(delta.values()), same_base=True)
    return report


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    root = cli.parse_args().root
    result = compare(root)
    path = root / "final-chain.json"
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2).encode()
    if not path.exists():
        with path.open("xb") as out:
            out.write(payload)
    if path.read_bytes() != payload:
        raise ValueError("The comparison differs from the archived report")
    print(result["max_abs_power_w"], result["abs_mae_diff_w"], result["models"])
