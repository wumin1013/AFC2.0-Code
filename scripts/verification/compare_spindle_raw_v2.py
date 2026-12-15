"""Compare the archived December V2 outputs offline, with no training or raw file access."""
import csv
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from spindle_power.spindle_runtime.package import file_sha256, load_package
from spindle_power.spindle_runtime.full_position import OUT_COLS

BASE = ROOT / "data/paper1/autonomous/raw_v2_20261215"
SIDES = ("local", "cloud")
PAIRS = {"batch": "local02-batch", "digital": "local02-digital", "real": "real-local"}


def read(path):
    return json.loads(path.read_bytes())


def verify(path, sha):
    if file_sha256(path) != sha:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return path


def pair(a, b):
    return dict(local=a, cloud=b, equal=a == b)


def hashes(a, b):
    return pair(file_sha256(a), file_sha256(b))


def compare_json(left, right):
    """Compare every leaf, distinguishing numerical drift from changed structure/identity."""
    result = dict(equal=True, numbers=0, different_numbers=0, max_abs=None, other_changes=0, examples=[])

    def walk(a, b, path):
        if isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys():
            for k in sorted(a):
                walk(a[k], b[k], f"{path}/{k}")
            return
        if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f"{path}/{i}")
            return
        if type(a) in (int, float) and type(b) in (int, float):
            diff = abs(a - b)
            result["numbers"] += 1
            result["different_numbers"] += int(diff != 0)
            if result["max_abs"] is None or diff > result["max_abs"]:
                result["max_abs"] = diff
                if diff:
                    result["worst"] = dict(path=path, local=a, cloud=b)
        elif a != b or type(a) is not type(b):
            result["other_changes"] += 1
            if len(result["examples"]) < 10:
                result["examples"].append(path)
    walk(left, right, "")
    result["equal"] = not (result["different_numbers"] or result["other_changes"])
    return result


def tensor(a, b):
    if a.shape != b.shape or a.dtype != b.dtype or a.dtype.kind not in "biuf":
        raise ValueError(f"Incompatible tensors: {a.shape}/{a.dtype}, {b.shape}/{b.dtype}")
    if np.isinf(a).any() or np.isinf(b).any():
        raise ValueError("Unexpected infinite tensor value")
    valid = np.isfinite(a) & np.isfinite(b)
    changed = np.count_nonzero(a[valid] != b[valid])
    delta = np.abs(a[valid].astype(np.float64) - b[valid].astype(np.float64))
    missing = int(np.count_nonzero(np.isnan(a) != np.isnan(b)))
    row = dict(dtype=str(a.dtype), shape=list(a.shape), finite_pairs=int(valid.sum()),
               missing_mismatches=missing, different_finite=int(changed),
               max_abs=float(delta.max()) if delta.size else None, equal=not (changed or missing))
    if a.dtype.kind == "b":
        row["true_counts"] = pair(int(a.sum()), int(b.sum()))
    return row


def tensors(left, right):
    if not left or left.keys() != right.keys():
        raise ValueError("Missing or mismatched tensor names")
    fields = {k: tensor(left[k], right[k]) for k in sorted(left)}
    maximum = max((r["max_abs"] for r in fields.values() if r["max_abs"] is not None), default=None)
    return dict(count=len(fields), elements=sum(int(x.size) for x in left.values()), max_abs=maximum,
                changed=[k for k, v in fields.items() if not v["equal"]], fields=fields)


def archive(a, b):
    def index(path):
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            if len(names) != len(set(names)):
                raise ValueError(f"Duplicate ZIP member: {path}")
            return names, sorted({i.create_system for i in z.infolist()})
    x, xs = index(a)
    y, ys = index(b)
    return dict(sha256=hashes(a, b), bytes=pair(a.stat().st_size, b.stat().st_size),
                create_system=pair(xs, ys), member_count=pair(len(x), len(y)), same_order=x == y,
                local_only=sorted(set(x) - set(y)), cloud_only=sorted(set(y) - set(x)))


def npz(a, b):
    with np.load(a, allow_pickle=False) as x, np.load(b, allow_pickle=False) as y:
        out = tensors(dict(x), dict(y))
        if "power" in x:
            if x["power"].shape[1] != len(OUT_COLS):
                raise ValueError("Unexpected power column count")
            out["columns"] = {k: tensor(x["power"][:, j], y["power"][:, j]) for j, k in enumerate(OUT_COLS)}
    out["archive"] = archive(a, b)
    return out


def sample(folder):
    doc = read(folder / "audit.json")
    source = dict(source_sha256=doc["source_sha256"])
    if "acquisition" in doc:
        source.update(description_sha256=doc["description_sha256"],
                      channels={k: c["sha256"] for k, c in doc["acquisition"]["channels"].items()})
    if "idle" in doc:
        verify(folder / "idle.npz", doc["idle"]["sha256"])
        return doc, source, {}
    for key in ("plan", "feedback"):
        path = verify(folder / (key + ".json"), doc["job"][key]["sha256"])
        verify(path.with_suffix(".npz"), read(path)["sha256"])
    meta = read(folder / "plan.json")["metadata"]
    feedback = read(folder / "feedback.json")
    verify(folder / "plan.json", feedback["plan_sha256"])
    if feedback["source_sha256"] != source["source_sha256"]:
        raise ValueError(f"Feedback source mismatch: {folder}")
    source.update({k: meta[k] for k in ("context_file_sha256", "nc_file_sha256", "process_file_sha256")})
    path = verify(folder / "ProcessInfo.csv", doc["process_csv"]["sha256"])
    with path.open(encoding="utf-8-sig", newline="") as f, np.load(folder / "plan.npz", allow_pickle=False) as data:
        rows = list(csv.DictReader(f))
        if len(rows) != doc["points"] or not np.array_equal([int(r["state_code"]) for r in rows], data["state_code"]):
            raise ValueError(f"CSV state codes differ from plan: {path}")
    return doc, source, meta


def preprocessing(left, right):
    for root in (left, right):
        manifest = read(root / "manifest.json")
        for row in manifest["sources"] + manifest["samples"]:
            verify(root / row["file"], row["sha256"])
    def inventory(root):
        return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    names = inventory(left)
    if names != inventory(right):
        raise ValueError(f"Different preprocessor outputs: {left}, {right}")
    files = {k: npz(left / k, right / k) for k in sorted(names) if k.endswith(".npz")}
    csvs = {k: hashes(left / k, right / k) for k in sorted(names) if k.lower().endswith(".csv")}
    rows = {}
    for name in sorted(k for k in names if k.endswith("/audit.json")):
        a, sa, ma = sample((left / name).parent)
        b, sb, mb = sample((right / name).parent)
        row = dict(identity=pair(a["sample_id"], b["sample_id"]), points=pair(a["points"], b["points"]),
                   source_hashes=pair(sa, sb), alignment=pair(a.get("alignment"), b.get("alignment")),
                   missing=pair(a.get("missing"), b.get("missing")), event_equal=a.get("event") == b.get("event"))
        if ma:
            row["projection"] = compare_json(ma.pop("projection"), mb.pop("projection"))
            row["remaining_metadata"] = compare_json(ma, mb)
        rows[name] = row
    if not rows or len(rows) != manifest["source_count"]:
        raise ValueError("Missing source audit")
    masks = [v["equal"] for entry in files.values() for v in entry["fields"].values() if v["dtype"] == "bool"]
    states = [v["equal"] for entry in files.values() for k, v in entry["fields"].items()
              if k in ("state_code", "interval_id", "idle_state")]
    return dict(paths=[p.relative_to(BASE).as_posix() for p in (left, right)], samples=rows, csv=csvs,
                tensors=files, tensor_count=sum(v["count"] for v in files.values()),
                max_abs=max(v["max_abs"] for v in files.values()), masks_equal=bool(masks) and all(masks),
                states_equal=bool(states) and all(states), source_hashes_equal=all(v["source_hashes"]["equal"] for v in rows.values()),
                all_csv_byte_equal=bool(csvs) and all(v["equal"] for v in csvs.values()))


def build(left, right):
    def artifacts(root, pre):
        rec = read(root / "receipt.json")
        verify(root / "history.json", rec["history"]["sha256"])
        result = rec["result"]
        for k in ("candidate", "forecast", "validation"):
            verify(root / result[k]["path"], result[k]["sha256"])
        val = read(root / "validation.json")
        for k in ("plan", "feedback"):
            verify(pre / val[k]["path"], val[k]["sha256"])
        sha = result["candidate"]["sha256"]
        pkg = load_package(root / "candidate.pt", expected_sha256=sha)
        if (val["candidate"] != result["candidate"] or val["forecast"] != result["forecast"]
                or val["decisions"] != result["decisions"] or set(val["assessment"]["scores"]) != {sha}):
            raise ValueError(f"Unbound build validation: {root}")
        assessment = val["assessment"]
        assessment["scores"] = assessment["scores"][sha]
        decisions = [{k: v for k, v in d.items() if k not in ("sha", "mae")} for d in val["decisions"]]
        return dict(pkg=pkg, scores=assessment, calibration=result["calibration"]["report"]["mae_w"],
                    decisions=dict(status=result["status"], selected=rec["selected"], actions=decisions,
                                   training_events=result["training_events"], holdout_event=result["holdout_event"]))
    a = artifacts(left, BASE / PAIRS["batch"])
    b = artifacts(right, BASE / "cloud/pre-batch03")
    states = [{k: v.detach().cpu().numpy() for k, v in x["pkg"]["state"].items()} for x in (a, b)]
    return dict(candidate=archive(left / "candidate.pt", right / "candidate.pt"), state=tensors(*states),
                dynamic_base=compare_json(a["pkg"]["base_component"], b["pkg"]["base_component"]),
                calibration_mae_w=pair(a["calibration"], b["calibration"]),
                forecast=npz(left / "forecast.npz", right / "forecast.npz"),
                scores=pair(a["scores"], b["scores"]), score_difference=compare_json(a["scores"], b["scores"]),
                decisions=pair(a["decisions"], b["decisions"]))


def legacy(roots):
    def artifacts(dirs):
        pred, val, update = (read(p / "receipt.json") for p in dirs)
        sha = pred["binding"]["selection"]["active"]
        curve = pred["curves"][sha]
        power = verify(dirs[0] / (sha + ".npz"), curve["power"])
        trace = read(verify(dirs[0] / (sha + ".json"), curve["trace"]))
        result = update["result"]
        verify(dirs[2] / "history.json", update["history"]["sha256"])
        selected = verify(dirs[2] / "selected.pt", update["selected"])
        if not (sha == trace["model_sha256"] == val["binding"]["selection"]["active"]
                == result["selection"]["active"] == update["selected"] and sha in val["assessment"]["scores"]):
            raise ValueError("Legacy model identity mismatch")
        action = dict(selected=update["selected"], status=result["status"], released=result["released"],
                      decisions=result["decisions"], proposal=result["proposal"]["status"])
        refs = dict(forecast=val["forecast"]["sha256"], update_forecast=result["evidence"]["forecast"]["sha256"],
                    update_validation=result["evidence"]["validation"]["sha256"],
                    new_prediction=file_sha256(dirs[0] / "receipt.json"), new_validation=file_sha256(dirs[1] / "receipt.json"))
        refs.update(validation_uses_new_prediction=refs["forecast"] == refs["new_prediction"],
                    update_uses_new_validation=refs["update_validation"] == refs["new_validation"])
        return dict(power=power, trace=trace, model=selected, binding=pred["binding"], assessment=val["assessment"],
                    update=update, references=refs, action=action)
    x, y = map(artifacts, roots)
    return dict(model=hashes(x["model"], y["model"]), binding=pair(x["binding"], y["binding"]),
                prediction=npz(x["power"], y["power"]), trace=compare_json(x["trace"], y["trace"]),
                validation_receipt=hashes(*(dirs[1] / "receipt.json" for dirs in roots)),
                validation=pair(x["assessment"], y["assessment"]), decisions=pair(x["action"], y["action"]),
                update_receipt=compare_json(x["update"], y["update"]),
                references={k: r["references"] for k, r in zip(SIDES, (x, y))})


def contains_coverage(value):
    if isinstance(value, dict):
        return "parameter_coverage" in value or any(map(contains_coverage, value.values()))
    return isinstance(value, list) and any(map(contains_coverage, value))


def main():
    build_dirs = (BASE / "local02-final/raw-build", BASE / "cloud/out-build")
    legacy_dirs = [[BASE / (prefix + name) for name in ("predict", "validate", "update")]
                   for prefix in ("old-final/v2-", "cloud/out-")]
    receipts = [d / "receipt.json" for d in (*build_dirs, *legacy_dirs[0], *legacy_dirs[1])]
    receipts.extend(d / "validation.json" for d in build_dirs)
    coverage = {p.relative_to(BASE).as_posix(): contains_coverage(read(p)) for p in receipts}
    result = dict(schema="afc.raw_v2_offline_comparison.1",
                  notes=["只比较落地的预处理产物、合成首建结果与历史任务回放。源文件哈希来自已保存的工况、采集及样本记录。",
                         "逐元素核对，缺失位置单列。最大绝对差只统计两端均有限的值。未规定容差，不作浮点误差合格判定。",
                         "Windows 与 Linux 生成的 NPZ 的 ZIP 创建系统标志分别为 0 和 3。模型包另列成员顺序、条数和权重差异。",
                         "首建按各自回执的候选 SHA 匹配评分。决定单独比较动作及状态。旧版验证和更新引用封存回执，引用关系见 references。"],
                  preprocessing={k: preprocessing(BASE / v, BASE / "cloud" / ("pre-" + k + "03")) for k, v in PAIRS.items()},
                  build=build(*build_dirs), legacy=legacy(legacy_dirs),
                  parameter_coverage_present=coverage, all_receipts_without_parameter_coverage=not any(coverage.values()))
    path = BASE / "raw-verification.json"
    content = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    path.write_text(content, encoding="utf-8")
    if read(path) != result:
        raise ValueError("Report readback mismatch")
    print(path, file_sha256(path))


if __name__ == "__main__":
    main()
