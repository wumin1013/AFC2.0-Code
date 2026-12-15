"""预测与验证。只响应本次显式任务配置。"""
import os
from pathlib import Path
import sys

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src" if (ROOT / "src").is_dir() else ROOT.parents[1] / "src"))
from spindle_power.autonomous.tasks import main

if __name__ == "__main__":
    main("prediction", ROOT)
