"""Synthetic smoke tests of the preprocessing CLI and the two task directories."""
import csv
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "verification"))
from autonomous_fixture import scope_files
import spindle_tasks
from spindle_power.autonomous import records, tasks


def test_plan_and_observe_cli(tmp_path, monkeypatch):
    context, nc, process, scope = scope_files(tmp_path)
    event = dict(event_id="job", machine_sn="M1", tool="D10Z3", material="test",
                 order=1, part="part", program="O123", parameter_group="F600", purpose="development")
    plan, quality = tmp_path / "event.json", tmp_path / "quality.json"
    records.write(plan, event)
    records.write(quality, dict.fromkeys(("aligned", "complete", "healthy", "no_alarm"), True))
    out = tmp_path / "result"
    monkeypatch.setattr(sys, "argv", ["spindle_tasks.py", "plan", "--context", str(context),
                                     "--nc", str(nc), "--process", str(process), "--event", str(plan),
                                     "--output", str(out)])
    spindle_tasks.main()
    with pytest.raises(FileExistsError):
        spindle_tasks.main()
    path = out / "plan.json"
    doc, a = records.plan(path, records.file_sha256(path))
    with (out / "ProcessInfo.csv").open(encoding="utf-8-sig", newline="") as stream:
        assert [int(r["state_code"]) for r in csv.DictReader(stream)] == a["state_code"].tolist()
    monkeypatch.setattr(sys, "argv", ["spindle_tasks.py", "observe", "--plan", str(path),
                                     "--csv", str(scope), "--quality", str(quality), "--output", str(out)])
    spindle_tasks.main()
    path = out / "feedback.json"
    _, obs = records.observation(path, records.file_sha256(path), doc, a)
    np.testing.assert_array_equal(obs["steady"], a["steady_candidate"])
    assert int(obs["steady"].sum()) == 52


def test_standalone_templates(tmp_path):
    root = tmp_path / "templates"
    spindle_tasks.stage(root)
    checked = []
    for template in ("prediction", "update"):
        directory = root / ("spindle_" + template)
        cfg = records.read(directory / "task_config.json")
        metadata = records.read(directory / "template.json")
        assert cfg == {k: metadata[k] for k in ("default_config", "param_schema")}
        manifest = records.read(directory / "manifest.json")
        assert "src/interval_analysis/segmentation/pipeline.py" in manifest
        assert "src/spindle_power/autonomous/segmentation.py" in manifest
        for name, sha in manifest.items():
            records.verify(directory / name, sha)
        result = tasks.run(template, tasks.effective(cfg))
        assert result["check"]["synthetic"] and result["check"]["steady"] == 52
        assert "speed_coverage" not in result["check"] and result["check"]["selected"] == "shared"
        assert not result["check"]["qualified"]
        checked.append((result["code"], result["check"]))
        if template == "prediction":
            with pytest.raises(ValueError, match="not allowed"):
                tasks.run(template, {"mode": "update", "execute": True})
    assert checked[0] == checked[1]
