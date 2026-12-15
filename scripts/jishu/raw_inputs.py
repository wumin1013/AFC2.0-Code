"""Create sealed tensors from mounted digital-thread or local three-file samples."""
from datetime import datetime
import json
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np

from raw_sources import discover, raw_root
from spindle_power.autonomous import business, criteria, records
from spindle_power.autonomous.digital import read_digital
from spindle_power.load_prediction.measurement import Measurement, read_measurement

MODES = {"prepare", "predict", "validate", "update", "replay", "build", "calibrate"}


def _unique(pairs):
    data = {}
    for name, value in pairs:
        if name in data:
            raise ValueError("Duplicate JSON field: " + name)
        data[name] = value
    return data


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)


def _one(paths, label, optional=False):
    paths = list(paths)
    if not paths and optional:
        return None
    if len(paths) != 1:
        raise ValueError(f"Expected one {label}, found {len(paths)}")
    return paths[0]


def _options(root, params):
    if any(root.rglob("afc_v2.json")):
        raise ValueError("Sealed afc_v2.json requires index_sha256")
    path = _one(root.rglob("afc_raw.json"), "afc_raw.json", True)
    cfg = _read(path) if path else {}
    # UI versions with a single text parameter may pass a JSON object as a string.
    params = dict(params)
    extra = params.pop("raw_json", None)
    if extra:
        params.update(json.loads(extra, object_pairs_hook=_unique) if isinstance(extra, str) else extra)
    for k, v in params.items():
        if k in cfg and cfg[k] != v:
            raise ValueError("Parameter differs from afc_raw.json: " + k)
        cfg[k] = v
    if type(cfg.get("synthetic", False)) is not bool or cfg.get("mode", "prepare") not in MODES:
        raise ValueError("Expected a Boolean synthetic flag and a supported raw mode")
    return cfg, path.parent if path else root


def _local(folder, opts, need_signal):
    idle = "idle_role" in opts
    row = dict(sample_id=opts.get("sample_id", folder.name), acquired_at=opts.get("acquired_at"),
               machine_sn=opts.get("machine_sn"), measurement=None, source_sha256=None)
    files = [f for f in folder.iterdir() if f.is_file()]
    if not idle:
        nc = _one((p for p in files if p.suffix.lower() == ".nc"), "NC program")
        txt = [p for p in files if p.suffix.lower() == ".txt"]
        process = _one([p for p in txt if p.stem.casefold() == nc.stem.casefold()] or txt, "process TXT")
        meta = [p for p in files if p.suffix.lower() == ".json" and
                p.name.lower() not in ("afc_raw.json", "event.json", "quality.json", "manifest.json")]
        context = _one([p for p in meta if p.stem in ("context", "工况信息")] or meta, "context JSON")
        info = _read(context)
        sn = info.get("machine", {}).get("sn", info.get("machine_sn"))
        if sn and row["machine_sn"] and sn != row["machine_sn"]:
            raise ValueError("Machine SN differs from context")
        row.update(context=info, context_path=context, nc=nc, process=process,
                   machine_sn=sn or row["machine_sn"])
    if need_signal:
        paths = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() == ".csv"
                 and p.name.lower() != "processinfo.csv"]
        csv = _one(paths, "Scope CSV per sample (split independent acquisitions)", True)
        if csv:
            row.update(measurement=csv, source_sha256=records.file_sha256(csv))
    return row


def _event(row, opts, strict):
    info = row["context"]
    event = dict(opts.get("event", {}))
    src = row.get("machine_sn")
    material = info.get("workpiece", {}).get("material") or info.get("material")
    for key, value in (("machine_sn", src), ("material", material)):
        if value and event.get(key, value) != value:
            raise ValueError("Event differs from sample: " + key)
        if value:
            event[key] = value
    if info["tool"].get("name"):
        event.setdefault("tool", info["tool"]["name"])
    event.setdefault("program", info.get("program_name") or row["nc"].stem)
    event.setdefault("parameter_group", records.file_sha256(row["process"])[:16])
    event.setdefault("event_id", row["sample_id"])
    if "order" in opts:
        if event.get("order", opts["order"]) != opts["order"]:
            raise ValueError("Conflicting order")
        event["order"] = opts["order"]
    if "order" not in event and row.get("acquired_at"):
        stamp = datetime.fromisoformat(row["acquired_at"])
        if stamp.tzinfo is None:
            raise ValueError("acquired_at needs a timezone")
        event["order"] = int(stamp.timestamp() * 1000)
    missing = [k for k in ("machine_sn", "tool", "material", "part", "purpose", "order") if k not in event]
    if strict and missing:
        raise ValueError(f"{row['sample_id']}: supply event fields {missing}")
    return event, missing


def _ref(stage, path, **kw):
    return dict(path=path.relative_to(stage).as_posix(), sha256=records.file_sha256(path), **kw)


def _idle(stage, dest, row, opts, strict):
    rec = row["measurement"]
    if rec is None:
        raise ValueError("Independent no-load sample needs speed and power")
    if not isinstance(rec, Measurement):
        rec = read_measurement(rec, sample_period_s=opts.get("sample_period_s"))
        records.verify(row["measurement"], row["source_sha256"])
    rec.require("spindle_speed_rpm", "spindle_power_w")
    if not rec.valid.all():
        raise ValueError("Incomplete independent no-load time series")
    target = dest / "idle.npz"
    speed = rec.values["spindle_speed_rpm"]
    with target.open("xb") as out:
        np.savez_compressed(out, time_s=rec.time_s, rpm_measured=speed, measured_w=rec.values["spindle_power_w"])
    order = opts.get("order")
    if order is None and row.get("acquired_at"):
        stamp = datetime.fromisoformat(row["acquired_at"])
        if stamp.tzinfo is None:
            raise ValueError("acquired_at needs a timezone")
        order = int(stamp.timestamp() * 1000)
    role = opts["idle_role"]
    if strict and (role not in ("train", "validation") or opts.get("independent") is not True
                   or type(order) is not int or not row["machine_sn"]):
        raise ValueError("Provide independent no-load role, machine and order")
    return _ref(stage, target, independent=opts.get("independent"), role=role,
                order=order, machine_sn=row["machine_sn"]), dict(points=len(speed), min_rpm=float(speed.min()))


def _sample(stage, i, folder, row, opts, mode):
    key = f"sample-{i:06d}"
    dest = stage / "tensors" / key
    dest.mkdir(parents=True)
    strict = mode != "prepare"
    audit = {k: row[k] for k in ("sample_id", "machine_sn", "acquired_at", "source_sha256",
                                "description_sha256") if k in row}
    if isinstance(row["measurement"], Measurement):
        audit["acquisition"] = dict(row["measurement"].metadata, points=len(row["measurement"].time_s))
    if "idle_role" in opts:
        item, stats = _idle(stage, dest, row, opts, strict)
        audit.update(idle=item, **stats)
    else:
        event, missing = _event(row, opts, strict)
        a, meta = business.prepare(row.get("context_path", row["context"]), row["nc"], row["process"])
        csv = dest / "ProcessInfo.csv"
        business.export_plan_csv(row["process"], a, meta, csv)
        sha = records.plan_packet(dest, event, a, meta)
        path = dest / "plan.json"
        job = dict(plan=_ref(stage, path))
        if not missing:
            entry, _ = records.plan(path, sha, verify_source=False)
        audit.update(event=event, missing=missing, machine_sn=event.get("machine_sn"),
                     process_csv=_ref(stage, csv), points=meta["source_count"], segmentation=meta["segmentation"])
        if row["measurement"] is not None:
            alignment = {}
            obs = business.observe(a, meta, row["measurement"], audit=alignment)
            if isinstance(row["measurement"], Path):
                records.verify(row["measurement"], row["source_sha256"])
            quality = opts.get("quality", {})
            if not isinstance(quality, dict) or any(type(quality.get(k)) is not bool for k in criteria.QUALITY):
                if strict or quality:
                    raise ValueError("Explicit Boolean complete, healthy, no_alarm and aligned evidence required")
                audit["missing"].append("quality")
            feedback = records.feedback_packet(dest, sha, obs, quality, row["source_sha256"])
            if not missing:
                records.observation(dest / "feedback.json", feedback, entry, a, verify_source=False)
            job["feedback"] = _ref(stage, dest / "feedback.json")
            audit.update(alignment=alignment, steady=int(obs["steady"].sum()),
                         residual=int(obs["residual"].sum()), quality=quality)
        elif strict and mode != "predict":
            raise ValueError("A measured record is required for " + mode)
        audit.update(job=job)
    path = dest / "audit.json"
    digest = records.write(path, audit)
    return audit, dict(record_id=key, file=path.relative_to(stage).as_posix(), mode="prepare", sha256=digest)


def _dependency(root, stage, name, ref):
    """Copy only the named task snapshot and its bound siblings. Never load PT files."""
    src = (root / ref["path"]).resolve(strict=True)
    if not src.is_relative_to(root.resolve()) or src.suffix.lower() != ".json":
        raise ValueError("Expected a mounted JSON receipt: " + name)
    doc = _read(records.verify(src, ref["sha256"]))
    if doc["task_id"] != records.identifier(ref["task_id"]):
        raise ValueError("Task ID mismatch: " + name)
    dest = stage / "dependencies" / name
    dest.mkdir(parents=True)
    files = {src.name: ref["sha256"]}
    if name == "history":
        for key in doc["versions"]:
            if not re.fullmatch("[0-9a-f]{64}", key):
                raise ValueError("Invalid model name")
            files[f"models/{key}.pt"] = key
        for c in doc["conditions"].values():
            for item in c["history"]:
                plan = item["plan_sha256"]
                if not re.fullmatch("[0-9a-f]{64}", plan):
                    raise ValueError("Invalid retained plan")
                files[f"rounds/{plan}/plan.npz"] = item["sha256"]
                files[f"rounds/{plan}/feedback.npz"] = item["observation"]["sha256"]
    if name == "forecast":
        for key, curve in doc["curves"].items():
            if not re.fullmatch("[0-9a-f]{64}", key):
                raise ValueError("Invalid model in forecast")
            files[key + ".json"] = curve["trace"]
            files[key + ".npz"] = curve["power"]
    for path, digest in files.items():
        target = dest / path
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src.parent / path, target)
        records.verify(target, digest)
    return _ref(stage, dest / src.name, task_id=ref["task_id"])


def _job(root, stage, cfg, audits):
    mode = cfg["mode"]
    machines = {r["machine_sn"] for r in audits}
    if len(machines) != 1 or None in machines:
        raise ValueError("One machine SN per task required")
    request = dict(machine_sn=machines.pop())
    idle = sorted([r["idle"] for r in audits if "idle" in r], key=lambda x: x["order"])
    cuts = sorted([r for r in audits if "job" in r], key=lambda x: x["event"]["order"])
    events = [r["event"] for r in cuts]
    orders = [r["order"] for r in idle + events]
    if (any(type(x) is not int or x < 0 for x in orders) or orders != sorted(set(orders))
            or len({e["event_id"] for e in events}) != len(events)):
        raise ValueError("Provide unique IDs and chronological orders, with calibration first")
    times = sorted((datetime.fromisoformat(r["acquired_at"]),
                    (r["event"] if "event" in r else r["idle"])["order"]) for r in audits if r.get("acquired_at"))
    if any(b[1] < a[1] and b[0] > a[0] for a, b in zip(times, times[1:])):
        raise ValueError("Event order conflicts with acquisition timestamps")
    if "history" in cfg:
        if mode == "build":
            raise ValueError("Use build only for a new machine history")
        request["history"] = _dependency(root, stage, "history", cfg["history"])
    elif mode in ("predict", "validate", "update", "replay"):
        raise ValueError(mode + " requires an explicit frozen history")
    else:
        if "policy" not in cfg:
            raise ValueError("Provide frozen training and acceptance policy")
        criteria.check_policy(cfg["policy"])
        request["policy"] = cfg["policy"]
    if mode in ("build", "calibrate"):
        if {r["role"] for r in idle} != {"train", "validation"}:
            raise ValueError("Provide separate calibration and validation samples")
        request["files"] = idle
    elif idle:
        raise ValueError("Unexpected calibration files for " + mode)
    if mode == "build":
        if cfg.get("select_base_if_ready") is not True or len(cuts) < 3:
            raise ValueError("build requires select_base_if_ready=true, fitting rounds and a holdout")
        request["select_base_if_ready"] = True
    if mode in ("build", "replay"):
        if not cuts:
            raise ValueError("Missing machining rounds")
        request["rounds"] = [r["job"] for r in cuts]
    elif mode != "calibrate":
        request.update(_one(cuts, "machining round")["job"])
        if mode == "predict":
            if "source_artifact" in cfg:
                request["source_artifact"] = cfg["source_artifact"]
            else:
                history = records.read(stage / request["history"]["path"])
                p = request["plan"]
                entry, a = records.plan(stage / p["path"], p["sha256"], verify_source=False)
                c = records.condition_for(history, entry)
                active = c["active"].get(entry["route"])
                if not active and criteria.cells_of(a, history["policy"]):
                    active = c["shared"]
                if active:
                    request["source_artifact"] = dict(sha256=active, task_id=history["versions"][active]["task_id"])
        if mode == "validate" or (mode == "update" and ("forecast" in cfg or "validation" in cfg)):
            for name in (["forecast"] if mode == "validate" else ["forecast", "validation"]):
                if name not in cfg:
                    raise ValueError("Missing sealed receipt: " + name)
                request[name] = _dependency(root, stage, name, cfg[name])
    elif cuts:
        raise ValueError("Unexpected machining rounds for calibrate")
    task = cfg.get("task_id") or mode + "-" + records.digest(request)[:16]
    if not isinstance(task, str) or not re.fullmatch("[A-Za-z0-9_-]{1,128}", task):
        raise ValueError("Invalid task_id")
    path = stage / "jobs" / (task + ".json")
    path.parent.mkdir()
    sha = records.write(path, request)
    return dict(record_id="job-000001", mode=mode, file=path.relative_to(stage).as_posix(),
                task_id=task, sha256=sha)


def _run(root, stage, params):
    cfg, base = _options(root, params)
    mode = cfg.get("mode", "prepare")
    folders = discover(root, prediction=mode == "predict")
    named = cfg.get("samples", {})
    if not folders or not isinstance(named, dict):
        raise ValueError("Provide description.xml with its files or NC, TXT and context JSON")
    used, ids, audits, samples = set(), set(), [], []
    for i, folder in enumerate(folders, 1):
        key = folder.name
        rel = folder.relative_to(base).as_posix() if folder.is_relative_to(base) else None
        if rel in named:
            key = rel
        if named and (key not in named or key in used):
            raise ValueError("Unmatched or duplicate sample folder: " + key)
        used.add(key)
        opts = {**cfg, **named.get(key, {})}
        if cfg.get("machine_sn") and opts["machine_sn"] != cfg["machine_sn"]:
            raise ValueError("Machine SN mismatch")
        for field in ("event", "quality"):
            path = folder / (field + ".json")
            if path.is_file() and (field != "quality" or mode != "predict"):
                value = _read(path)
                if field in opts and opts[field] != value:
                    raise ValueError("Conflicting " + field + " in " + key)
                opts[field] = value
        need_signal = mode != "predict" and not (mode == "prepare" and opts.get("observe") is False)
        if "idle_role" in opts and mode not in ("prepare", "calibrate", "build"):
            raise ValueError("Unexpected independent no-load sample")
        if (folder / "description.xml").is_file():
            row = read_digital(folder, observe=need_signal, options=dict(opts, idle="idle_role" in opts))
        else:
            row = _local(folder, opts, need_signal)
        if row["sample_id"] in ids:
            raise ValueError("Duplicate sample identity: " + row["sample_id"])
        ids.add(row["sample_id"])
        audit, sample = _sample(stage, i, folder, row, opts, mode)
        audits.append(audit)
        samples.append(sample)
    if named.keys() - used:
        raise ValueError("Configured samples not found: " + str(sorted(named.keys() - used)))
    jobs = samples if mode == "prepare" else [_job(base, stage, cfg, audits)]
    manifest = dict(schema="afc.autonomous_samples.2", synthetic=cfg.get("synthetic", False),
                    mode=mode, sources=samples, source_count=len(samples), samples=jobs, sample_count=len(jobs))
    records.write(stage / "manifest.json", manifest)
    return manifest


def parse(source, output, params):
    if output.is_symlink() or (output.exists() and any(output.iterdir())):
        raise ValueError("Parser requires an empty output directory")
    if output.resolve().is_relative_to(source.resolve()):
        raise ValueError("Output must be outside the input directory")
    raw = params.get("raw_json") or {}
    if isinstance(raw, str):
        raw = json.loads(raw, object_pairs_hook=_unique)
    args = {**params, **raw}
    plan_only = args.get("mode") == "predict" or (
        args.get("mode", "prepare") == "prepare" and args.get("observe") is False)
    with raw_root(source, prediction=plan_only) as root:
        # Jishu mounts only OUTPUT_DIR writable. Its parent and the mount point
        # itself cannot be created, removed or renamed by the parser.
        output.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output) as temp:
            stage = Path(temp) / "result"
            stage.mkdir()
            manifest = _run(root, stage, params)
            for part in sorted(stage.iterdir(), key=lambda p: p.name == "manifest.json"):
                dest = output / part.name
                if dest.exists() or dest.is_symlink():
                    raise FileExistsError(dest)
                part.rename(dest)
            return manifest
