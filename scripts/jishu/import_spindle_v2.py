"""Jishu and local raw sample processing, with the original sealed V2 import path."""
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import stat
import tempfile


INDEX = "afc_v2.json"
MODES = {"predict", "validate", "build", "calibrate", "select_base", "bind", "transfer",
         "update", "select", "decline", "rollback", "replay", "inspect"}


def _unique(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"Duplicate JSON key: {name}")
        result[name] = value
    return result


def _sha(value, field):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError(f"Invalid SHA-256 for {field}")
    return value


def _regular(path, *, directory=False):
    info = path.lstat()
    linked = (stat.S_ISLNK(info.st_mode) or
              getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    if linked or (not directory and info.st_nlink != 1):
        raise ValueError(f"Links are not permitted: {path}")
    if not (stat.S_ISDIR if directory else stat.S_ISREG)(info.st_mode):
        raise ValueError(f"Unexpected file type: {path}")


def _index_path(folder):
    _regular(folder, directory=True)
    # Jishu may mount either the dataset root or a directory containing it.
    candidates = []
    for parent, dirs, files in os.walk(folder, followlinks=False, onerror=_raise_os_error):
        for name in dirs:
            _regular(Path(parent) / name, directory=True)
        if INDEX in files:
            candidates.append(Path(parent) / INDEX)
    if len(candidates) != 1:
        raise ValueError(f"Expected exactly one {INDEX}, found {len(candidates)}")
    _regular(candidates[0])
    return candidates[0]


def _raise_os_error(error):
    raise error


def _source(root, name):
    parts = name.split("/")
    if (any(part in ("", ".", "..") or part.endswith((" ", ".")) or PureWindowsPath(part).is_reserved()
            for part in parts)
            or re.search(r'[\\:\x00-\x1f<>"|?*]', name)
            or parts[0].casefold() in {INDEX, "manifest.json"}
            or Path(parts[-1]).suffix.lower() not in {".json", ".npz", ".pt"}):
        raise ValueError(f"Invalid relative JSON/NPZ/PT file path: {name!r}")
    path = root
    for i, part in enumerate(parts):
        path = path / part
        _regular(path, directory=i < len(parts) - 1)
    if not path.resolve(strict=True).is_relative_to(root):
        raise ValueError(f"File outside dataset: {name}")
    return path


def _samples(index):
    if (not isinstance(index, dict) or index.get("schema") != "afc.autonomous_input.2"
            or type(index.get("synthetic")) is not bool or not isinstance(index.get("files"), dict)
            or not isinstance(index.get("jobs"), list) or not index["jobs"]):
        raise ValueError("Invalid afc.autonomous_input.2 schema, synthetic, files or jobs")
    seen, samples = set(), []
    for i, job in enumerate(index["jobs"], 1):
        if not isinstance(job, dict):
            raise ValueError(f"Invalid jobs[{i - 1}]")
        mode, name = job.get("mode"), job.get("path")
        if (not isinstance(mode, str) or mode not in MODES or not isinstance(name, str)
                or not name.lower().endswith(".json") or name not in index["files"]
                or _sha(job.get("sha256"), name) != index["files"][name]
                or (mode, name) in seen):
            raise ValueError(f"Duplicate or unbound job at jobs[{i - 1}]")
        seen.add((mode, name))
        samples.append(dict(record_id=f"job-{i:06d}", file=name, mode=mode))
    return samples


def _hash_stream(stream, output=None):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(block)
        if output is not None:
            output.write(block)
    return h.hexdigest()


def _modules():
    import sys
    if "_archive" not in globals() and "__file__" in globals():
        here = Path(__file__).resolve().parent
        if (here / "raw_inputs.py").is_file():
            sys.path[:0] = [str(here), str(here.parents[1] / "src")]
    import raw_inputs
    return raw_inputs


def _verify_jobs(stage, samples, files):
    """Full source verification for concrete V2 references before tensor-only execution."""
    checked = set()
    for job in samples:
        request = json.loads((stage / job["file"]).read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)
        for row in request.get("rounds", [request]):
            plan, obs = row.get("plan"), row.get("feedback")
            if not isinstance(plan, dict):
                continue  # legacy opaque copy-only requests, never auto-bound
            for ref in [plan] + ([obs] if obs is not None else []):
                if (not isinstance(ref, dict) or not isinstance(ref.get("path"), str)
                        or ref["path"] not in files or ref.get("sha256") != files[ref["path"]]):
                    raise ValueError("Unbound plan or feedback in V2 job")
            key = (plan["sha256"], obs["sha256"] if obs else None)
            if key not in checked:
                records = _modules().records
                entry, arrays = records.plan(stage / plan["path"], plan["sha256"])
                if obs is not None:
                    records.observation(stage / obs["path"], obs["sha256"], entry, arrays)
                checked.add(key)
            job.update(sha256=files[job["file"]], task_id="v2-" + job["mode"] + "-" + job["record_id"])


def process_samples(input_dir, output_dir, params, sample_files=None):
    """A sealed index always requires its original digest, even in automatic mode."""
    if not isinstance(params, dict):
        raise ValueError("params must provide index_sha256")
    if not params.get("index_sha256"):
        return _modules().parse(Path(input_dir), Path(output_dir), params)
    expected = _sha(params.get("index_sha256"), "index_sha256")
    source = _index_path(Path(input_dir))
    root = source.parent.resolve(strict=True)
    payload = source.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("SHA-256 mismatch: afc_v2.json")
    index = json.loads(payload.decode("utf-8-sig"), object_pairs_hook=_unique)
    samples = _samples(index)
    files = index["files"]
    if len({name.casefold() for name in files}) != len(files):
        raise ValueError("File paths collide ignoring case")
    sources = {name: (_source(root, name), _sha(value, name)) for name, value in files.items()}
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    _regular(destination, directory=True)
    if any(destination.iterdir()):
        raise ValueError("Parser requires an empty output directory")
    manifest = dict(schema="afc.autonomous_samples.2", index_sha256=expected,
                    synthetic=index["synthetic"], samples=samples, sample_count=len(samples))
    # Validate every streamed source and its on-disk copy before publishing any job.
    with tempfile.TemporaryDirectory(dir=destination) as tmp:
        stage = Path(tmp)
        for name, (path, sha) in sources.items():
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with path.open("rb") as src, target.open("xb") as dst:
                if _hash_stream(src, dst) != sha:
                    raise ValueError(f"SHA-256 mismatch: {name}")
            with target.open("rb") as copy:
                if _hash_stream(copy) != sha:
                    raise ValueError(f"Copied file SHA-256 mismatch: {name}")
        _verify_jobs(stage, samples, files)
        for item in list(stage.iterdir()):
            item.rename(destination / item.name)
    with (destination / "manifest.json").open("x", encoding="utf-8") as out:
        json.dump(manifest, out, ensure_ascii=False, indent=2)
    return manifest


def main():
    if "PARSE_CONFIG_PATH" in os.environ:
        config = json.loads(Path(os.environ["PARSE_CONFIG_PATH"]).read_text(encoding="utf-8-sig"),
                            object_pairs_hook=_unique)
        result = process_samples(os.environ["INPUT_DIR"], os.environ["OUTPUT_DIR"],
                                 config.get("params") or {}, config.get("sample_files"))
    else:
        import argparse
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--input", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--params", type=Path)
        args = parser.parse_args()
        params = json.loads(args.params.read_text(encoding="utf-8-sig"),
                            object_pairs_hook=_unique) if args.params else {}
        result = process_samples(args.input, args.output, params)
    print(json.dumps({"sample_count": result["sample_count"], "synthetic": result["synthetic"]}))


if __name__ == "__main__":
    main()
