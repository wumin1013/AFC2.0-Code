"""Run the verified local AFC spindle-power model for a set of three business inputs."""

from __future__ import annotations

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
SOFTWARE = ROOT.parent / "历史归档/发布版本/主轴功率_正式V1.0_20261126/software_command_trace_stage"
MODEL = SOFTWARE / "model/SpindlePowerPredictionModel_V1.0.pt"
PROFILE = MODEL.with_name("model_profile.json")
MANIFEST = SOFTWARE / "FILES_SHA256.json"
MANIFEST_SHA256 = "b4ef30c5280c8f960875a04316f3e6100e36ab67adcf8c97b277c4ede3edfb35"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_release() -> dict[str, str]:
    if not MANIFEST.is_file() or sha256(MANIFEST) != MANIFEST_SHA256:
        raise ValueError(f"正式 V1.0 发布清单缺失或 SHA-256 不符：{MANIFEST}")
    entries = json.loads(MANIFEST.read_bytes())["files"]
    for entry in entries:
        path = SOFTWARE / entry["path"]
        if not path.is_file() or path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
            raise ValueError(f"正式 V1.0 发布文件缺失或内容不同：{path}")
    return {entry["path"]: entry["sha256"] for entry in entries}


def predict(context: Path, nc: Path, process: Path, output: Path) -> None:
    context, nc, process, output = (path.resolve() for path in (context, nc, process, output))
    inputs = {"context": context, "nc": nc, "process": process}
    release_root = SOFTWARE.resolve()
    if output in inputs.values() or output.is_relative_to(release_root.parent):
        raise ValueError("预测输出路径必须与输入文件及正式发布包分开。")
    digests = {role: sha256(path) for role, path in inputs.items()}
    release_files = verify_release()

    sys.dont_write_bytecode = True
    sys.path.insert(0, str(release_root))
    from afc_software import predict_local, write_prediction
    import torch

    if Path(predict_local.__code__.co_filename).resolve() != release_root / "afc_software.py":
        raise ValueError("当前载入的 AFC 预测入口与正式发布包不一致。")
    for name, module in sys.modules.items():
        if name.split(".")[0] in {"spindle_power", "afc_vendor", "jishu_tensor_exchange"}:
            origin = getattr(module, "__file__", None)
            if origin is None or not Path(origin).resolve().is_relative_to(release_root):
                raise ValueError(f"运行模块 {name} 未从正式发布包加载。")

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    rows, metadata = predict_local(context, nc, process, MODEL, device="cpu")
    if (metadata["model_sha256"] != release_files[MODEL.relative_to(SOFTWARE).as_posix()]
            or metadata["model_profile_sha256"] != release_files[PROFILE.relative_to(SOFTWARE).as_posix()]
            or metadata["training_updates"] != 0):
        raise ValueError("推理返回的模型、配置或训练状态与正式调用不符。")
    if digests != {role: sha256(path) for role, path in inputs.items()}:
        raise ValueError("预测期间输入文件发生变化。请确认输入后重新运行。")
    metadata["released_prediction"] = {
        "model_version": "V1.0",
        "manifest_sha256": MANIFEST_SHA256,
        "input_sha256": digests,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".spindle_prediction_", dir=output.parent) as directory:
        staged = Path(directory) / output.name
        write_prediction(staged, rows, metadata)
        staged.replace(output)
    print(f"{len(rows)} 工艺点，{int(rows.valid.sum())} 个有效预测 → {output}")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--context", required=True, type=Path, help="工况 JSON")
    parser.add_argument("--nc", required=True, type=Path, help="NC 程序")
    parser.add_argument("--process", required=True, type=Path, help="工艺信息表")
    parser.add_argument("--output", required=True, type=Path, help="预测结果 JSON")
    args = parser.parse_args()
    predict(args.context, args.nc, args.process, args.output)


if __name__ == "__main__":
    main()
