"""Reproducible integration exercise on generated Scope records only."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from autonomous_fixture import scope_files
import numpy as np
from spindle_power.autonomous import business, records, tasks
from spindle_power.spindle_runtime.package import file_sha256

POLICY = dict(version="synthetic-1", seed=42, lr=.001, main_epochs=1, residual_epochs=1,
              vc_bin=1., fz_bin=.1, eta=.01, coverage=.9, bp=1., br=1., b0=50.,
              delta=1., delta0=1., epsilon={"*": 10.}, epsilon0=5., T_init=1000., T0=100.,
              isolated_programs=["blind"], isolated_parts=["reserved"], **{"lambda": 1.})
MACHINE = "SYNTHETIC"
QUALITY = dict.fromkeys(("complete", "no_alarm", "aligned", "healthy"), True)


def reference(path, task=None):
    return dict(path=str(path.resolve()), sha256=file_sha256(path), **(dict(task_id=task) if task else {}))


def prepare_job(root, order, program="O123", *, power=None, session="T1", purpose="development",
                idle=200., quality=None):
    source = root / f"round-{order}"
    context, nc, process, csv = scope_files(source, power=power or 500. + order, idle=idle)
    if program != "O123":
        nc.write_text(nc.read_text(encoding="utf-8").replace("O123", program), encoding="utf-8")
        context.write_text(json.dumps(dict(records.read(context), program_name=program)), encoding="utf-8")
    event = dict(event_id=f"event-{order}", machine_sn=MACHINE, order=order, tool="D10Z3",
                 material="synthetic", part=f"P{order}", program=program, purpose=purpose,
                 parameter_group="F600", tool_session=session)
    arrays, meta = business.prepare(context, nc, process)
    sha = records.plan_packet(source, event, arrays, meta)
    obs = business.observe(arrays, meta, csv)
    records.feedback_packet(source, sha, obs, quality or QUALITY, file_sha256(csv))
    return dict(plan=reference(source / "plan.json"), feedback=reference(source / "feedback.json"))


def idle_files(root, first=0, shift=0.):
    files = []
    for i, role in enumerate(["train", "validation"]):
        t = np.arange(0., 9., .01)
        rpm = np.interp(t, [0., 2., 2.5, 5., 5.5, 9.], [0., 0., 6000., 6000., 0., 0.])
        power = np.interp(t, [0., 2., 2.2, 2.6, 3., 5., 5.2, 5.6, 6., 9.],
                          [0., 0., 800., 225., 200., 200., -500., -60., 0., 0.])
        path = root / f"idle-{first+i}.npz"
        np.savez(path, time_s=t, rpm_measured=rpm, measured_w=power + shift + i)
        files.append(dict(**reference(path), order=first+i, machine_sn=MACHINE, independent=True, role=role))
    return files


class Demo:
    def __init__(self, root):
        self.root = root.resolve()
        self.history = None
        self.active = None
        self.state = None

    def invoke(self, mode, name, **row):
        req = dict(machine_sn=MACHINE, **row)
        if self.history:
            req["history"] = self.history
        else:
            req["policy"] = POLICY
        path = self.root / (name + "-request.json")
        sha = records.write(path, req)
        template = "prediction" if mode in ("predict", "validate") else "update"
        cfg = dict(task_id=name, mode=mode, data_path=str(self.root), output_path=str(self.root / "out"),
                   execute=template == "update", request_path=path.name, request_sha256=sha)
        records.write(self.root / (name + "-config.json"), cfg)
        result = tasks.run(template, cfg)
        assert result == tasks.run(template, cfg)
        dest = self.root / "out" / name
        if template == "prediction":
            return reference(dest / "receipt.json", name)
        self.history = reference(dest / "history.json", name)
        self.state = records.read(self.history["path"])
        return result["result"]

    def calibrate(self):
        base = self.invoke("calibrate", "calibration", files=idle_files(self.root))
        assert base["status"] == "ready", base
        self.invoke("select_base", "base", id=base["id"])

    def score(self, row, name, active):
        source = {}
        if active:
            source["source_artifact"] = dict(sha256=active, task_id=self.state["versions"][active]["task_id"])
        prediction = self.invoke("predict", name+"-pre", plan=row["plan"], **source)
        validation = self.invoke("validate", name+"-score", **row, forecast=prediction)
        return dict(**row, forecast=prediction, validation=validation)

    def accept(self, item, name):
        choice = next(row for row in item["decisions"] if row["status"] == "offer")
        selected = self.invoke("select", name, condition=item["condition"], route=item["route"], sha256=choice["sha"])
        self.active = selected["selected"]
        return selected


def exercise(root):
    demo = Demo(root)
    demo.calibrate()
    log = []
    for n in range(2, 8):
        job = prepare_job(root, n)
        sealed = demo.score(job, str(n), demo.active)
        item = demo.invoke("update", str(n), **sealed)
        row = dict(order=n, status=item["status"], proposal=item["proposal"]["status"],
                   actions=list(item["proposal"].get("candidates", {})),
                   verdicts=[v.get("action") for v in item["decisions"]])
        if n == 3:
            assert "init" in row["actions"], item["proposal"]
        if n in (4, 6):
            s = demo.accept(item, f"select-{n}")
            row.update(selected=s["action"], snapshot=s["snapshot"])
        log.append(row)
    assert log[2]["selected"] == "init" and log[4]["selected"] == "Am", log
    assert item["selection"]["active"] == demo.active
    assert item["evaluation"]["gain_vs_initial"] is not None
    first = demo.state["conditions"][item["condition"]]["initial"]
    demo.invoke("rollback", "restore", snapshot=log[2]["snapshot"])
    assert demo.state["conditions"][item["condition"]]["active"][item["route"]] == first
    return dict(synthetic=True, log=log, restored=first)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("output", type=Path, help="New, empty directory for the synthetic task history")
    root = parser.parse_args().output.resolve()
    root.mkdir(parents=True)
    summary = exercise(root)
    records.write(root / "verification.json", summary)
    print(json.dumps(summary, indent=2))
