import os
import marimo._code_mode as cm

NAMES = ["hybrid", "evaluation", "demo"]

async with cm.get_context() as ctx:
    for name in NAMES:
        ctx.run_cell(name)
        print("queued", name, flush=True)
