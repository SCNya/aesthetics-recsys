"""Run existing plan_part1 cells by marker, in order, checking status.

Usage: python tools/run_existing_cells.py <cell_name> [...]
Marker = first non-empty line of tools/plan_cells/<name>.py.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

NOTEBOOK = "nb-aegez28c5q9e6v2t"
MARIMO = "C:\\Users\\Lux\\Desktop\\Arch Aesthetics recsys\\.venv\\Scripts\\marimo.exe"
ROOT = Path(__file__).resolve().parent.parent


def _run(code: str):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(code)
        tmp_path = tmp.name
    result = subprocess.run([MARIMO, "pair", "execute", "--notebook", NOTEBOOK,
                             "--file", tmp_path], capture_output=True, text=True,
                            cwd=ROOT, timeout=1800)
    print(result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr)
    return result


def edit_cell(name: str) -> int:
    """Replace the notebook cell matching the marker with the source file."""
    src = (ROOT / "tools" / "plan_cells" / f"{name}.py").read_text(encoding="utf-8")
    marker = next(_l.strip() for _l in src.splitlines() if _l.strip())
    result = _run("import marimo._code_mode as cm\n"
                  "async with cm.get_context() as ctx:\n"
                  f"    for _c in ctx.cells.values():\n"
                  f"        if _c.code.strip().startswith({marker!r}):\n"
                  f"            ctx.edit_cell(_c.id, {src!r})\n"
                  "            print('EDITED', _c.id)\n"
                  "            break\n"
                  "    else:\n"
                  "        print('NOT FOUND')\n")
    return 0 if "EDITED" in result.stdout else 1


def run_cell(name: str) -> int:
    src = (ROOT / "tools" / "plan_cells" / f"{name}.py").read_text(encoding="utf-8")
    marker = next(_l.strip() for _l in src.splitlines() if _l.strip())
    first = _run("import marimo._code_mode as cm\n"
                 "async with cm.get_context() as ctx:\n"
                 f"    for _c in ctx.cells.values():\n"
                 f"        if _c.code.strip().startswith({marker!r}):\n"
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
    second = _run("import marimo._code_mode as cm\n"
                  "async with cm.get_context() as ctx:\n"
                  f"    _c = ctx.cells[{cid!r}]\n"
                  "    print('STATUS', _c.status)\n"
                  "    print('ERRORS', _c.errors)\n"
                  "    for _o in _c.console_outputs:\n"
                  "        print('OUT', _o.data)\n")
    ok = '"STATUS", "idle"' in second.stdout or "STATUS idle" in second.stdout
    print(f"===== {name}: {'OK' if ok else 'CHECK ERRORS ABOVE'} =====", flush=True)
    return 0 if ok else 2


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
