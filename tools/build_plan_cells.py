"""Create plan_part1 cells via marimo pair and run them.

Usage: python tools/build_plan_cells.py <cell_name> [--no-run]
Cell sources live in tools/plan_cells/<name>.py. Heavy cells should be
launched detached (Start-Process) so a pair timeout cannot interrupt them.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import os
NOTEBOOK = os.environ.get("MARIMO_NOTEBOOK", "nb-aegez28c5q9e6v2t")
CELLS_DIR = os.environ.get("PLAN_CELLS_DIR", "tools/plan_cells")
MARIMO = "C:\\Users\\Lux\\Desktop\\Arch Aesthetics recsys\\.venv\\Scripts\\marimo.exe"
ROOT = Path(__file__).resolve().parent.parent


def _run(code: str) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(code)
        tmp_path = tmp.name
    result = subprocess.run(
        [MARIMO, "pair", "execute", "--notebook", NOTEBOOK, "--file", tmp_path],
        capture_output=True, text=True, cwd=ROOT, timeout=1800)
    print(result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr)
    return result


def _delete_existing(marker: str):
    _run("import marimo._code_mode as cm\n"
         "async with cm.get_context() as ctx:\n"
         f"    for _c in list(ctx.cells.values()):\n"
         f"        if {marker!r} in _c.code:\n"
         "            print('DELETE', _c.id)\n"
         "            ctx.delete_cell(_c.id)\n")


def main():
    name, *flags = sys.argv[1:]
    src = (ROOT / CELLS_DIR / f"{name}.py").read_text(encoding="utf-8")
    _first_line = next(_l.strip() for _l in src.splitlines() if _l.strip())
    _delete_existing(_first_line)
    if "--no-run" in flags:
        _run("import marimo._code_mode as cm\n"
             "async with cm.get_context() as ctx:\n"
             f"    print('CELL', ctx.create_cell({src!r}))\n")
        return 0
    import json as _json
    _first = _run("import marimo._code_mode as cm\n"
                  "async with cm.get_context() as ctx:\n"
                  f"    cid = ctx.create_cell({src!r})\n"
                  "    ctx.run_cell(cid)\n"
                  "    print('CELL', cid)\n")
    _cid = None
    try:
        for _line in _json.loads(_first.stdout).get("stdout", "").splitlines():
            if _line.startswith("CELL "):
                _cid = _line.split()[1]
    except Exception:
        pass
    if not _cid:
        print("WARNING: cell id not captured", file=sys.stderr)
        return 1
    # Status read must happen in a separate execute (edits apply on exit).
    _run("import marimo._code_mode as cm\n"
         "async with cm.get_context() as ctx:\n"
         f"    _c = ctx.cells[{_cid!r}]\n"
         "    print('STATUS', _c.status)\n"
         "    print('ERRORS', _c.errors)\n"
         "    for _o in _c.console_outputs:\n"
         "        print('OUT', _o.data)\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
