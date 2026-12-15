"""Local sample preparation, result restoration and self-contained task directories."""
from argparse import ArgumentParser
from pathlib import Path
import json
import os
import shutil
import sys

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np

from spindle_power.autonomous import business, records
from spindle_power.spindle_runtime.package import file_sha256


def stage(output):
    """Copy only runtime and research dependencies, never models or user data."""
    output.mkdir(parents=True)
    for name in ("spindle_prediction", "spindle_update"):
        target = output / name
        shutil.copytree(ROOT / "task_templates" / name, target,
                        ignore=shutil.ignore_patterns("__pycache__"))
        definition = records.read(target / "template.json")
        config = target / "task_config.json"
        if records.read(config) != definition["default_config"]:
            raise ValueError(f"{name}: default configuration differs from template.json")
        config.write_bytes(json.dumps({k: definition[k] for k in ("default_config", "param_schema")},
                                      sort_keys=True, indent=2, ensure_ascii=False).encode("utf-8"))
        packages = {
            "interval_analysis": ["__init__", "interval_process_io", "interval_tool", "release_metadata"],
            "interval_analysis/segmentation": None,
            "afc_common": None, "spindle_power/autonomous": None, "spindle_power/spindle_runtime": None,
            "spindle_power": ["__init__"],
            "spindle_power/load_prediction": """
                __init__ common measurement base_power base_timeline feed sample_rules experiment_protocol
                samples feed_samples feed_model feed_training models memory base_reference base_events
                base_greybox greybox_validation base_recovery recovery_validation condition metrics
                neural process_coordinates load_device main_stability record_idle artifact_paths
            """.split(),
        }
        for package, modules in packages.items():
            source = ROOT / "src" / package
            dest = target / "src" / package
            dest.mkdir(exist_ok=True, parents=True)
            paths = source.glob("*.py") if modules is None else (source / f"{m}.py" for m in modules)
            for path in paths:
                shutil.copyfile(path, dest / path.name)
        records.write(target / "manifest.json", {p.relative_to(target).as_posix(): file_sha256(p)
                                                for p in target.rglob("*") if p.is_file()})


def restore(args):
    forecast = records.read(records.verify(args.forecast, args.forecast_sha256))
    if forecast["mode"] != "predict" or forecast["replay"]:
        raise ValueError("An operational prediction receipt is required")
    row, a = records.plan(args.plan, forecast["binding"]["plan"])
    key = forecast["binding"]["selection"]["active"]
    if key is None:
        raise ValueError("No explicitly selected active version to export")
    pair = forecast["curves"][key]
    path = args.forecast.parent
    power = records.tensors(path / (key + ".npz"), pair["power"])["power"]
    trace = records.read(records.verify(path / (key + ".json"), pair["trace"]))
    obs = None
    if args.feedback:
        valid = records.read(records.verify(args.validation, args.validation_sha256))
        binding = dict(forecast["binding"])
        if "parameter_coverage" not in valid["binding"]:
            binding.pop("parameter_coverage", None)
        if (valid["mode"] != "validate" or valid["binding"] != binding
                or valid["forecast"]["sha256"] != args.forecast_sha256):
            raise ValueError("Validation and forecast differ")
        _, obs = records.observation(args.feedback, valid["feedback"], row, a)
    business.export(a, row["metadata"], power, trace, args.output, obs, process_path=args.process)


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name, names in {
        "stage": [], "idle": ["csv"], "plan": ["event", "context", "nc", "process"],
        "observe": ["plan", "csv", "quality"], "export": ["plan", "forecast", "process"]
    }.items():
        cmd = sub.add_parser(name)
        for field in [*names, "output"]:
            cmd.add_argument("--" + field, type=Path, required=True)
        if name == "export":
            cmd.add_argument("--forecast-sha256", required=True)
            cmd.add_argument("--feedback", type=Path)
            cmd.add_argument("--validation", type=Path)
            cmd.add_argument("--validation-sha256")
    args = parser.parse_args()
    dest = args.output
    if args.mode == "stage":
        stage(dest)
    elif args.mode == "idle":
        from spindle_power.load_prediction.measurement import read_measurement
        rec = read_measurement(args.csv)
        rec.require("spindle_speed_rpm", "spindle_power_w")
        if not rec.valid.all():
            raise ValueError("Incomplete independent no-load file")
        with dest.open("xb") as stream:
            np.savez_compressed(stream, time_s=rec.time_s, rpm_measured=rec.values["spindle_speed_rpm"],
                                measured_w=rec.values["spindle_power_w"])
        print(file_sha256(dest))
    elif args.mode == "plan":
        arrays, meta = business.prepare(args.context, args.nc, args.process)
        event = records.read(args.event)
        for name in ("plan.npz", "plan.json", "ProcessInfo.csv"):
            if (dest / name).exists() or (dest / name).is_symlink():
                raise FileExistsError(dest / name)
        business.export_plan_csv(args.process, arrays, meta, dest / "ProcessInfo.csv")
        print(records.plan_packet(dest, event, arrays, meta))
    elif args.mode == "observe":
        sha = file_sha256(args.plan)
        row, arrays = records.plan(args.plan, sha)
        original = file_sha256(args.csv)
        obs = business.observe(arrays, row["metadata"], args.csv)
        records.verify(args.csv, original)
        print(records.feedback_packet(dest, sha, obs, records.read(args.quality), original))
    else:
        if args.feedback and (not args.validation or not args.validation_sha256):
            parser.error("A measured comparison requires --validation and --validation-sha256")
        restore(args)


if __name__ == "__main__":
    main()
