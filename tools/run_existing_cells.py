"""Run existing plan_part1 cells by marker, in order, checking status.

Usage: python tools/run_existing_cells.py <cell_name> [...]
Marker = first non-empty line of tools/plan_cells/<name>.py.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import os
NOTEBOOK = os.environ.get("MARIMO_NOTEBOOK", "nb-aegez28c5q9e6v2t")
CELLS_DIR = os.environ.get("PLAN_CELLS_DIR", "tools/plan_cells")
MARIMO = "C:\\Users\\Lux\\Desktop\\Arch Aesthetics recsys\\.venv\\Scripts\\marimo.exe"
ROOT = Path(__file__).resolve().parent.parent


def _run(code: str):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(code)
        tmp_path = tmp.name
    import os as _os
    _to = _os.environ.get("PAIR_TIMEOUT")
    result = subprocess.run([MARIMO, "pair", "execute", "--notebook", NOTEBOOK,
                             "--file", tmp_path], capture_output=True, text=True,
                            cwd=ROOT, timeout=int(_to) if _to else None)
    print(result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr)
    return result


def _marker(src: str) -> str:
    """Unique marker = first '#' comment line (first code line may collide
    after cleanup-header patches)."""
    for _l in src.splitlines():
        if _l.strip().startswith("#"):
            return _l.strip()
    return next(_l.strip() for _l in src.splitlines() if _l.strip())


def edit_cell(name: str) -> int:
    """Replace the notebook cell matching the marker with the source file."""
    src = (ROOT / CELLS_DIR / f"{name}.py").read_text(encoding="utf-8")
    marker = _marker(src)
    result = _run("import marimo._code_mode as cm\n"
                  "async with cm.get_context() as ctx:\n"
                  f"    for _c in ctx.cells.values():\n"
                  f"        if {marker!r} in _c.code:\n"
                  f"            ctx.edit_cell(_c.id, {src!r})\n"
                  "            print('EDITED', _c.id)\n"
                  "            break\n"
                  "    else:\n"
                  "        print('NOT FOUND')\n")
    return 0 if "EDITED" in result.stdout else 1


def run_cell(name: str) -> int:
    src = (ROOT / CELLS_DIR / f"{name}.py").read_text(encoding="utf-8")
    marker = _marker(src)
    first = _run("import marimo._code_mode as cm\n"
                 "async with cm.get_context() as ctx:\n"
                 f"    for _c in ctx.cells.values():\n"
                 f"        if {marker!r} in _c.code:\n"
                 "            ctx.run_cell(_c.id)\n"
                 "            print('RAN', _c.id)\n"
                 "            break\n"
                 "    else:\n"
                 "        print('NOT FOUND')\n")
    cid = None
    try:
        for _line in json.loads(first.stdout).get("stdout", "").splitlines():
            if _line.startswith("RAN "):
                cid = _line.split()[1]
    except Exception:
        pass
    if not cid:
        print(f"FAILED to run {name}", flush=True)
        return 1
    # Poll: run_cell only queues; the cell runs after the async-with block.
    import time as _time
    _poll_code = ("import marimo._code_mode as cm\n"
                  "async with cm.get_context() as ctx:\n"
                  f"    _c = ctx.cells[{cid!r}]\n"
                  "    print('STATUS', _c.status)\n"
                  "    print('ERRORS', _c.errors)\n"
                  "    for _o in _c.console_outputs:\n"
                  "        print('OUT', _o.data)\n")
    second = None
    _seen_running = False
    while True:
        second = _run(_poll_code)
        _is_idle = "STATUS idle" in second.stdout or '"STATUS", "idle"' in second.stdout
        if "STATUS exception" in second.stdout or "STATUS marimo-error" in second.stdout:
            break
        if _is_idle and not _seen_running:
            # May be idle *before* the queued cell starts — confirm once.
            _time.sleep(20)
            second = _run(_poll_code)
            if "STATUS idle" in second.stdout or '"STATUS", "idle"' in second.stdout:
                break
        else:
            _seen_running = True
        print(f"... {name} still running, polling in 30s", flush=True)
        _time.sleep(30)
    ok = not _errors_in(second.stdout)
    print(f"===== {name}: {'OK' if ok else 'CHECK ERRORS ABOVE'} =====", flush=True)
    return 0 if ok else 2


def _errors_in(stdout: str) -> bool:
    for _line in stdout.splitlines():
        if _line.startswith("ERRORS ") and _line.strip() != "ERRORS []":
            return True
    return False


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--edit":
        for _name in args[1:]:
            print(f"edit { _name}", flush=True)
            if edit_cell(_name) != 0:
                sys.exit(1)
        print("EDITS DONE", flush=True)
        sys.exit(0)
    names = args or ["setup", "data", "exp_popular", "exp_itemknn",
                     "exp_ease", "exp_ials", "exp_text", "exp_cold", "summary"]
    for _name in names:
        rc = run_cell(_name)
        if rc != 0:
            sys.exit(rc)
    print("ALL DONE", flush=True)
