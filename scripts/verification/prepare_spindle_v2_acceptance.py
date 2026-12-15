"""Prepare portable, synthetic-only prediction, validation and update requests."""
from argparse import ArgumentParser
import json
from pathlib import Path, PureWindowsPath
import shutil
from tempfile import TemporaryDirectory

from autonomous_fixture import scope_files
from verify_autonomous_spindle import (MACHINE, POLICY, QUALITY, business, file_sha256,
                                      idle_files, prepare_job, records, tasks)
from spindle_power.autonomous import decisions, ledger
from spindle_power.spindle_runtime.package import load_package


def reference(root, path, task_id=None):
    ref = dict(path=path.relative_to(root).as_posix(), sha256=file_sha256(path))
    if task_id:
        ref["task_id"] = task_id
    return ref


def portable(value, source=None):
    """Only old audit references may be rebased. Never change a model or tensor."""
    if isinstance(value, list):
        return [portable(v, source) for v in value]
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if source is not None and key == "path" and isinstance(item, str) and Path(item).is_absolute():
                item = Path(item).resolve().relative_to(source).as_posix()
            result[key] = portable(item, source)
        return result
    if isinstance(value, str) and PureWindowsPath(value).anchor:
        raise ValueError("Absolute path in acceptance metadata")
    return value


def history(demo, root, scratch):
    summary = records.read(demo / "verification.json")
    if summary.get("synthetic") is not True:
        raise ValueError("Expected the synthetic verification demo")
    source = demo / "out/select-6"
    receipt = records.read(source / "receipt.json")
    ref = reference(demo, source / "history.json", "select-6")
    state, _ = ledger.receipt(demo, ref)
    if (state["machine_sn"] != MACHINE or state["policy"] != POLICY or state["order"] != 6
            or state["replay"] or state["code"] != ledger.code_id()
            or receipt["history"]["sha256"] != ref["sha256"]
            or receipt["snapshot"] != state["snapshot"] or receipt["result"]["action"] != "Am"
            or len(state["conditions"]) != 1):
        raise ValueError("Expected select-6 from the matching synthetic implementation")
    condition, = state["conditions"].values()
    if (condition["source"] or list(condition["active"].values()) != [receipt["selected"]]
            or condition["shared"] != summary["restored"] or len(condition["history"]) != 5):
        raise ValueError("Unexpected model selection or synthetic history")

    # Regenerate numeric evidence only, never refit the demo. Reject other data
    # even if it is placed in a directory with the same name.
    if [x["sha256"] for x in idle_files(scratch)] != [
            x["sha256"] for x in state["log"][0]["result"]["files"]]:
        raise ValueError("Calibration data differ from the synthetic fixture")
    for n, item in enumerate(condition["history"], 2):
        fixture = prepare_job(scratch, n)
        if (fixture["plan"]["sha256"] != item["plan_sha256"]
                or records.read(fixture["feedback"]["path"]) != item["observation"]
                or records.read(fixture["plan"]["path"]) != {
                    k: item[k] for k in ("event", "metadata", "sha256")}):
            raise ValueError(f"Round {n} differs from the synthetic fixture")
    if sorted(v["action"] for v in state["versions"].values()) != ["Am", "Ar", "init"]:
        raise ValueError("Unexpected synthetic candidate set")
    for key, version in state["versions"].items():
        model = load_package(source / "models" / (key + ".pt"), expected_sha256=key)
        binding = portable(model["profile"])["autonomous"]
        if (binding["machine_sn"] != MACHINE or binding["code"] != state["code"]
                or binding["policy"] != records.digest(POLICY) or binding["replay"]
                or any(version[k] != v for k, v in binding.items() if k != "memory")
                or model["base_component"] != state["base"]):
            raise ValueError("The package does not match this synthetic history")

    # The real fork copies only the models and paired NPZ required by update.
    dest = root / "select-6"
    dest.mkdir()
    state, _ = ledger.fork(demo, dict(machine_sn=MACHINE, history=ref), dest)
    records.write(dest / "history.json", portable(state, demo))
    return reference(root, dest / "history.json", "select-6"), state


def build(demo, directory):
    root, output = directory / "input", directory / "output"
    (root / "jobs").mkdir(parents=True)
    jobs = []

    def run(mode, request):
        task_id = "v2-" + mode
        path = root / "jobs" / (mode + ".json")
        records.write(path, request)
        job = dict(mode=mode, **reference(root, path))
        jobs.append(job)
        config = dict(mode=mode, task_id=task_id, execute=mode == "update",
                      data_path=str(root), output_path=str(output),
                      request_path=job["path"], request_sha256=job["sha256"])
        result = tasks.run("update" if mode == "update" else "prediction", config)
        if mode == "update":
            return result["result"]
        target = root / "receipts" / task_id
        target.mkdir(parents=True)
        names = ["receipt.json"]
        for key in result.get("curves", {}):
            names.extend((key + ".npz", key + ".json"))
        for name in names:
            shutil.copyfile(output / task_id / name, target / name)
        return reference(root, target / "receipt.json", task_id)

    with TemporaryDirectory(dir=directory) as tmp:
        scratch = Path(tmp)
        parent, state = history(demo, root, scratch)
        context, nc, process, csv = scope_files(scratch / "new", rpm=5000.)
        arrays, meta = business.prepare(context, nc, process)
        event = dict(event_id="event-7", machine_sn=MACHINE, order=7, tool="D10Z3",
                     material="synthetic", part="P7", program="O123", purpose="development",
                     parameter_group="F600S5000", tool_session="T1")
        packet = root / "round-7"
        sha = records.plan_packet(packet, event, arrays, meta)
        entry, a = records.plan(packet / "plan.json", sha)
        active = decisions.selection(state, entry, a)["active"]
        if active != state["conditions"][entry["condition"]]["shared"]:
            raise ValueError("Expected the shared model for a new speed")
        common = dict(machine_sn=MACHINE, history=parent, plan=reference(root, packet / "plan.json"))
        source = dict(sha256=active, task_id=state["versions"][active]["task_id"])
        forecast = run("predict", dict(**common, source_artifact=source))
        obs = business.observe(arrays, meta, csv)
        records.feedback_packet(packet, sha, obs, QUALITY, file_sha256(csv))

    measured = dict(**common, forecast=forecast, feedback=reference(root, packet / "feedback.json"))
    validation = run("validate", measured)
    result = run("update", dict(**measured, validation=validation))
    if (result["selection"]["active"] != active or not result["evaluation"]["qualified"]
            or "parameter_coverage" in result
            or not result["released"] or result["proposal"]["status"] != "hold"
            or result["proposal"]["issues"] or result["proposal"]["candidates"]):
        raise ValueError("Unexpected prediction, score or candidate for a single new-speed round")

    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            if path.suffix == ".json":
                portable(records.read(path))
            files[path.relative_to(root).as_posix()] = file_sha256(path)
    manifest = dict(schema="afc.autonomous_input.2", synthetic=True, jobs=jobs, files=files)
    sha = records.write(root / "afc_v2.json", manifest)
    return dict(synthetic=True, files=len(files), manifest_sha256=sha, jobs=jobs,
                proposal=result["proposal"]["status"],
                score=result["evaluation"]["scores"][active])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("demo", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        parser.error("Supply a new or empty output directory")
    with TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp)
        summary = build(args.demo.resolve(), stage)
        for name in ("output", "input"):
            (stage / name).rename(dest / name)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
