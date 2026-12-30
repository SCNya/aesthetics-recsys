"""Run plan_part1 cells sequentially, logging each. Detached-friendly."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CELLS = sys.argv[1:] or ["setup", "data", "exp_popular", "exp_itemknn",
                         "exp_ease", "exp_ials", "exp_text", "exp_cold", "summary"]
for name in CELLS:
    print(f"\n===== {name} =====", flush=True)
    r = subprocess.run([str(ROOT / ".venv" / "Scripts" / "python.exe"),
                        str(ROOT / "tools" / "build_plan_cells.py"), name],
                       cwd=ROOT)
    print(f"===== {name} exit {r.returncode} =====", flush=True)
    if r.returncode != 0:
        print(f"STOPPED after {name}", flush=True)
        sys.exit(r.returncode)
print("ALL CELLS DONE", flush=True)
