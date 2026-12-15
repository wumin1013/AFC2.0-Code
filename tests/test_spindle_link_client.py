"""Offline HTTP checks for the task-ID client. No connection, key or platform data required."""
from argparse import Namespace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import runpy
import sys
from urllib.parse import unquote
from uuid import UUID

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts/jishu"), str(ROOT / "scripts/verification"), str(ROOT / "src")]
import link_spindle_tasks as client
from autonomous_fixture import scope_files
from fixture_raw_v2 import make_batch
from import_spindle_v2 import process_samples
from linked_job import assemble
from test_spindle_linked_job import _run
from verify_autonomous_spindle import QUALITY
from spindle_power.autonomous import records, tasks


DATASET, BUILD, HISTORY, FORECAST, VALIDATION = [str(UUID(int=i)) for i in range(1, 6)]


@pytest.fixture
def api(monkeypatch):
    """Replace HTTP below request(), and fail immediately on any write or unlisted GET."""
    routes, seen = {}, []
    monkeypatch.setenv("JISHU_API_KEY", "fake-test-value")

    class Offline:
        def __init__(self, host, port, timeout):
            assert (host, port) == (client.HOST, client.PORT)

        def request(self, method, path, body, headers):
            assert method == "GET" and body is None, "Unexpected upload or submission"
            assert headers["X-API-Key"] == "fake-test-value"
            prefix = "/jishu/api/v1/"
            assert path.startswith(prefix)
            self.route = unquote(path[len(prefix):])
            seen.append(self.route)
            assert self.route in routes, self.route

        def getresponse(self):
            value = routes[self.route]
            data = value if isinstance(value, bytes) else records.encode(value)
            return Namespace(status=200, read=BytesIO(data).read)

        def close(self):
            pass

    monkeypatch.setattr(client.http.client, "HTTPConnection", Offline)
    return routes, seen


def _task(routes, uid, name, files):
    prefix = "tasks/" + uid
    routes[prefix] = dict(status="completed", task_type="AFC", id=uid)
    routes[prefix + "/output/files"] = [dict(name=name, is_dir=True)]
    base = prefix + "/output/files/download?file_path=" + name + "/"
    routes.update({base + key: value for key, value in files.items()})
    return base


def _mount(routes, uid, directory):
    return _task(routes, uid, directory.name, {
        p.relative_to(directory).as_posix(): p.read_bytes() for p in directory.rglob("*") if p.is_file()})


def _dataset(routes, directory):
    root = "datasets/" + DATASET
    routes[root] = dict(id=DATASET, status="parsed", parser_id=client.PARSER)
    prefix = root + "/files/download?file_path=parse_outputs/"
    for path in directory.rglob("*"):
        if path.is_file():
            routes[prefix + path.relative_to(directory).as_posix()] = path.read_bytes()
    return prefix


def _args(mode, **kw):
    values = dict(mode=mode, task_id="job-" + mode, history=HISTORY, source=None, record=None,
                  forecast=None, validation=None, choice=None, synthetic=True, create_sample_set=False)
    return Namespace(**dict(values, **kw))


def test_offline_client_binds_all_four_steps_and_default_cli(tmp_path, api, monkeypatch, capsys):
    routes, seen = api
    process_samples(make_batch(tmp_path / "batch"), tmp_path / "b", {})
    built = tasks.run("update", dict(mode="build", execute=True, data_path=str(tmp_path / "b"),
                                     output_path=str(tmp_path / "out")))
    branch = tmp_path / "out" / built["task_id"]
    _mount(routes, BUILD, branch)
    sha = built["result"]["candidate"]["sha256"]
    source = tmp_path / "raw"
    scope_files(source, power=506., rpm=5000.)
    event = records.read(tmp_path / "batch/afc_raw.json")["samples"]["round3"]["event"]
    event.update(order=6, event_id="event-6", part="P6", parameter_group="F600S5000")
    prepared = tmp_path / "prepared"
    process_samples(source, prepared, dict(mode="prepare", synthetic=True, event=event, quality=QUALITY))
    prefix = _dataset(routes, prepared)
    plan = prepared / "tensors/sample-000001"

    def exercise(args, *paths):
        seen.clear()
        result = client.link(args)
        payload = assemble(args.mode, args.task_id, *paths, choice=args.choice, synthetic=True)
        assert result["index_sha256"] == payload[1] and result["synthetic"]
        assert set(result) == {"index_sha256", "training_params", "synthetic"}
        config = result["training_params"]
        assert config["mode"] == args.mode and config["execute"] == (args.mode in ("select", "update"))
        assert config["request_path"] == f"jobs/{args.task_id}.json"
        assert "fake-test-value" not in json.dumps(result)
        request, receipt, directory = _run(tmp_path, args.mode, payload)
        assert config["request_sha256"] == records.file_sha256(tmp_path / ("p-" + args.mode) / config["request_path"])
        return result, request, receipt, directory

    _, _, selected, previous = exercise(_args("select", history=BUILD, choice=sha), branch)
    assert selected["selected"] == sha
    _mount(routes, HISTORY, previous)
    predict, _, forecast, curves = exercise(_args("predict", source=DATASET), previous, plan)
    sample_reads = [path[len(prefix):] for path in seen if path.startswith(prefix)]
    assert set(sample_reads) == {"manifest.json", "tensors/sample-000001/audit.json",
                                 "tensors/sample-000001/plan.json", "tensors/sample-000001/plan.npz"}
    assert forecast["binding"]["selection"]["active"] == sha
    assert not any(path.endswith(("/candidate.pt", "/selected.pt")) for path in seen)
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", [client.__file__, "predict", "--task-id", "job-predict",
                                     "--history", HISTORY, "--source", DATASET, "--synthetic"])
    runpy.run_path(client.__file__, run_name="__main__")
    assert json.loads(capsys.readouterr().out) == predict
    _mount(routes, FORECAST, curves)
    _, _, scored, scores = exercise(_args("validate", source=DATASET, forecast=FORECAST), previous, plan, curves)
    assert scored["assessment"]["scores"][sha]["points"] == 80
    _mount(routes, VALIDATION, scores)
    _, _, advanced, _ = exercise(_args("update", source=DATASET, forecast=FORECAST, validation=VALIDATION),
                                  previous, plan, curves, scores)
    assert advanced["result"]["evaluation"] == scored["assessment"]
    assert advanced["result"]["proposal"]["status"] == "hold"
    assert any(path.endswith("sample-000001/feedback.npz") for path in seen)


def test_wrong_task_and_tampered_receipts(api, tmp_path):
    routes, _ = api
    doc = dict(mode="predict", task_id="pre", replay=False, curves={})
    prefix = _task(routes, FORECAST, "pre", {"receipt.json": doc})
    task = "tasks/" + FORECAST
    with pytest.raises(ValueError, match="UUID|hexadecimal"):
        client._output("not-a-task", tmp_path / "bad", "forecast")
    routes[task]["status"] = "running"
    with pytest.raises(ValueError, match="completed"):
        client._output(FORECAST, tmp_path / "running", "forecast")
    routes[task].update(status="completed", task_type="other")
    with pytest.raises(ValueError, match="AFC"):
        client._output(FORECAST, tmp_path / "wrong", "forecast")
    routes[task]["task_type"] = "AFC"
    for key, change in (("wrong-id", dict(task_id="other")), ("replay", dict(replay=True))):
        routes[prefix + "receipt.json"] = dict(doc, **change)
        with pytest.raises(ValueError, match="Unexpected|replay"):
            client._output(FORECAST, tmp_path / key, "forecast")
    routes[prefix + "receipt.json"] = doc
    with pytest.raises(ValueError, match="validation"):
        client._output(FORECAST, tmp_path / "validation", "validation")
    with pytest.raises(ValueError, match="history"):
        client._output(FORECAST, tmp_path / "history", "history")
    digest = sha256(b"original").hexdigest()
    doc["curves"] = {digest: dict(power=digest, trace=digest)}
    routes[prefix + digest + ".npz"] = b"wrong curve"
    with pytest.raises(ValueError, match="SHA-256"):
        client._output(FORECAST, tmp_path / "corrupt", "forecast")
    history = dict(task_id="pre", mode="select", replay=False,
                   history=dict(task_id="pre", path="history.json", sha256=digest))
    routes[prefix + "receipt.json"] = history
    routes[prefix + "history.json"] = b"wrong history"
    with pytest.raises(ValueError, match="SHA-256"):
        client._output(FORECAST, tmp_path / "corrupt-history", "history")


def test_source_requires_verified_prepare_record(api, tmp_path):
    routes, seen = api
    key = "sample-000001"
    source = tmp_path / "data"
    scope_files(source)
    prepared = tmp_path / "prepared"
    process_samples(source, prepared, dict(mode="prepare", synthetic=True))
    prefix = _dataset(routes, prepared)
    meta = records.read(prepared / "manifest.json")
    routes[prefix + "manifest.json"] = dict(meta, mode="build")
    with pytest.raises(ValueError, match="prepare"):
        client._source(DATASET, None, tmp_path / "mode", True)
    routes[prefix + "manifest.json"] = dict(meta, sources=meta["sources"] * 2)
    with pytest.raises(ValueError, match="record"):
        client._source(DATASET, None, tmp_path / "ambiguous", True)
    routes[prefix + "manifest.json"] = meta
    with pytest.raises(ValueError, match="Supply"):
        client._source(DATASET, key, tmp_path / "missing", True)
    routes[prefix + "tensors/sample-000001/audit.json"] = b"tampered audit"
    with pytest.raises(ValueError, match="digest"):
        client._source(DATASET, key, tmp_path / "bad", True)
    assert not any(path.endswith("feedback.npz") for path in seen)
    seen.clear()
    with pytest.raises(ValueError, match="Expected"):
        client.link(_args("predict", source=DATASET, validation=VALIDATION))
    assert not seen
