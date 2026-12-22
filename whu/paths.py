"""Private inputs and caches can live outside this checkout."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("WHU_ROOT", Path(__file__).parent)).resolve()
BASE = ROOT / "results"
CROSS = BASE / "whu_cross"
OUTPUT = Path(os.environ.get("WHU_OUTPUT", ROOT / "output")).resolve()
OUT = OUTPUT / "全景骨干对照"
OBS = OUTPUT / "前馈联合实验/global_query/whu_windows.npz"
CITIES = ["Wuhan", "Shanghai", "Nanjing"]
