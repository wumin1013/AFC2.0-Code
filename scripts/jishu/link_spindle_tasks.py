"""Bind parsed tensors and previous Jishu task outputs by ID. Never fetch machining originals."""
import argparse
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import re
import tempfile
import time
import urllib.parse
import uuid
import zipfile

PARSER = "parser-37d93496"
HOST = "58.53.41.18"
PORT = 18083


def _sha(blob):
    return hashlib.sha256(blob).hexdigest()


def _id(value):
    if str(uuid.UUID(value)) != value:
        raise ValueError("Expected the canonical platform UUID")
    return value


def _digest(value):
    if not isinstance(value, str) or not re.fullmatch("[a-f0-9]{64}", value):
        raise ValueError("Invalid object digest")
    return value


def request(route, data=None, content="application/json", *, binary=False):
    """Use the configured Jishu service only. No redirection, proxy or credentials in artifacts."""
    if not os.environ.get("JISHU_API_KEY"):
        raise ValueError("Set the user environment variable JISHU_API_KEY")
    if data is not None and not isinstance(data, bytes):
        data = json.dumps(data, ensure_ascii=False).encode("utf-8")
    conn = http.client.HTTPConnection(HOST, PORT, timeout=90)
    try:
        conn.request("GET" if data is None else "POST", "/jishu/api/v1/" + route, data,
                     headers={"X-API-Key": os.environ["JISHU_API_KEY"], "Content-Type": content})
        response = conn.getresponse()
        if not 200 <= response.status < 300:
            raise ValueError(f"Jishu HTTP {response.status} at {route}")
        blob = response.read()
        return blob if binary else json.loads(blob)
    finally:
        conn.close()


def _get(api, remote, out, expected=None):
    blob = request(api + "/files/download?file_path=" + urllib.parse.quote(remote), binary=True)
    if expected is not None and _sha(blob) != _digest(expected):
        raise ValueError("SHA-256 mismatch: " + remote)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as f:
        f.write(blob)
    if out.suffix == ".json":
        return json.loads(blob.decode("utf-8-sig"))


def _output(task, dest, role):
    api = "tasks/" + _id(task)
    info = request(api)
    if info["status"] != "completed" or info["task_type"] != "AFC":
        raise ValueError("Expected a completed AFC task: " + task)
    api += "/output"
    folders = [x["name"] for x in request(api + "/files") if x["is_dir"]]
    if len(folders) != 1 or not re.fullmatch("[A-Za-z0-9_-]{1,128}", folders[0]):
        raise ValueError("Expected one unambiguous AFC output folder: " + task)

    def get(name, sha=None):
        return _get(api, folders[0] + "/" + name, dest / name, sha)

    rec = get("receipt.json")
    if rec["task_id"] != folders[0] or rec.get("replay"):
        raise ValueError("Unexpected or replay-only task output: " + task)
    if role == "history":
        binding = rec.get("history")
        if (not isinstance(binding, dict) or binding.get("path") != "history.json"
                or binding.get("task_id") != rec["task_id"]):
            raise ValueError("Expected an AFC history task: " + task)
        state = get("history.json", _digest(binding.get("sha256")))
        if state["task_id"] != rec["task_id"] or state["replay"]:
            raise ValueError("History does not match the selected task")
        for key in state["versions"]:
            get("models/" + _digest(key) + ".pt", key)
        for c in state["conditions"].values():
            for item in c["history"]:
                prefix = "rounds/" + _digest(item["plan_sha256"]) + "/"
                get(prefix + "plan.npz", item["sha256"])
                get(prefix + "feedback.npz", item["observation"]["sha256"])
    elif role == "forecast" and rec["mode"] == "predict":
        for key, pair in rec["curves"].items():
            get(_digest(key) + ".npz", pair["power"])
            get(key + ".json", pair["trace"])
    elif role != "validation" or rec["mode"] != "validate":
        raise ValueError("Expected " + role + " receipt from " + task)
    return dest


def _source(sample_set, number, dest, prediction):
    api = "datasets/" + _id(sample_set)
    info = request(api)
    if info["status"] != "parsed" or info["parser_id"] != PARSER:
        raise ValueError("Expected a parsed AFC V2 sample set")
    manifest = json.loads(request(api + "/files/download?file_path=parse_outputs/manifest.json", binary=True))
    if manifest.get("schema") != "afc.autonomous_samples.2" or manifest.get("mode") != "prepare":
        raise ValueError("Select a prepare sample set")
    if not number and len(manifest["sources"]) != 1:
        raise ValueError("Select the exact sample-000001 style record ID with --record")
    key = number or manifest["sources"][0]["record_id"]
    if not re.fullmatch("sample-[0-9]{6}", key):
        raise ValueError("Invalid parsed sample record ID")
    item, = [x for x in manifest["sources"] if x["record_id"] == key]
    prefix = "tensors/" + key + "/"
    if item["file"] != prefix + "audit.json":
        raise ValueError("Unexpected sample layout")
    blob = request(api + "/files/download?file_path=parse_outputs/" + item["file"], binary=True)
    # Use the original, immutable audit as a binding only, never pass it to the task.
    if _sha(blob) != item["sha256"]:
        raise ValueError("Audit digest differs")
    audit = json.loads(blob.decode("utf-8-sig"))
    missing = [k for k in audit["missing"] if not (prediction and k == "quality")]
    if missing:
        raise ValueError("Supply these fields when parsing the sample: " + ", ".join(missing))
    for name in (["plan"] if prediction else ["plan", "feedback"]):
        ref = audit["job"].get(name)
        if not ref or ref["path"] != prefix + name + ".json":
            raise ValueError("Missing or mismatched packet: " + name)
        doc = _get(api, "parse_outputs/" + ref["path"], dest / (name + ".json"), ref["sha256"])
        _get(api, "parse_outputs/" + prefix + name + ".npz", dest / (name + ".npz"), doc["sha256"])
    return dest, manifest["synthetic"]


def _upload(blob, name):
    boundary = "----AFC" + uuid.uuid4().hex
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="files"; filename="afc_bound.zip"'
             '\r\nContent-Type: application/zip\r\n\r\n'.encode(), blob, b"\r\n"]
    for key, value in dict(data_name=name, data_source="本地上传", data_type="结构化数据",
                           description="机枢任务与已解析张量自动关联。仅含指定版本和任务依赖。").items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode())
    parts.append(f"--{boundary}--\r\n".encode())
    return request("datasets/upload", b"".join(parts), "multipart/form-data; boundary=" + boundary)


def link(args):
    from linked_job import assemble
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", args.task_id):
        raise ValueError("Invalid AFC task ID")
    roles = {"select": {"choice"}, "predict": {"source"}, "validate": {"source", "forecast"},
             "update": {"source", "forecast", "validation"}}
    if {k for k in ("source", "forecast", "validation", "choice") if getattr(args, k)} != roles[args.mode]:
        raise ValueError(f"Expected {sorted(roles[args.mode])} with mode={args.mode}")
    with tempfile.TemporaryDirectory(prefix="afc-link-") as tmp:
        root = Path(tmp)
        opts = {}
        if args.source:
            opts["plan"], synthetic = _source(args.source, args.record, root / "sample", args.mode == "predict")
            if synthetic != args.synthetic:
                raise ValueError("Wrong synthetic flag for selected sample")
        for role in ("history", "forecast", "validation"):
            task = getattr(args, role)
            if task:
                opts[role] = _output(task, root / role, role)
        blob, index = assemble(args.mode, args.task_id, choice=args.choice, synthetic=args.synthetic, **opts)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        if _sha(z.read("afc_v2.json")) != index:
            raise ValueError("Invalid generated index")
        job, = json.loads(z.read("afc_v2.json"))["jobs"]
    cfg = dict(mode=args.mode, task_id=args.task_id, execute=args.mode in ("select", "update"),
               request_path=job["path"], request_sha256=job["sha256"])
    result = dict(index_sha256=index, training_params=cfg, synthetic=args.synthetic)
    if not args.create_sample_set:
        return result
    name = "AFC V2.0 " + ("合成验收" if args.synthetic else "任务关联") + " · " + args.task_id
    if any(d["data_name"] == name for d in request("datasets")):
        raise ValueError("Choose a new task ID. Existing dataset: " + name)
    _upload(blob, name)
    item, = [d for d in request("datasets") if d["data_name"] == name]
    data_id = _id(item["id"])
    run = request("datasets/" + data_id + "/sample-sets",
                  dict(parser_id=PARSER, parse_params=dict(index_sha256=index), custom_name=name))
    sample = _id(run["sample_set_id"])
    for _ in range(90):
        status = request("datasets/" + sample)["status"]
        if status in ("error", "failed"):
            raise ValueError("See run.log in sample set " + sample)
        if status == "parsed":
            remote = request("datasets/" + sample + "/files/download?file_path=parse_outputs/" + job["path"],
                             binary=True)
            if _sha(remote) != job["sha256"]:
                raise ValueError("Parsed job digest differs")
            return dict(result, dataset=data_id, sample_set=sample)
        time.sleep(2)
    raise TimeoutError("Check sample set " + sample)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("select", "predict", "validate", "update"))
    cli.add_argument("--task-id", required=True)
    cli.add_argument("--history", required=True, type=_id, help="Platform UUID of the selected history task")
    cli.add_argument("--choice", type=_digest, help="Explicit candidate SHA for select")
    cli.add_argument("--source", type=_id, help="Parsed sample-set UUID")
    cli.add_argument("--record", help="Record ID for a multi-sample set")
    cli.add_argument("--forecast", type=_id)
    cli.add_argument("--validation", type=_id)
    cli.add_argument("--synthetic", action="store_true")
    cli.add_argument("--create-sample-set", action="store_true", help="Create the dataset and sample set only")
    print(json.dumps(link(cli.parse_args()), ensure_ascii=False, indent=2))
