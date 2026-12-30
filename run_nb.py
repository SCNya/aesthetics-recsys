import asyncio
import marimo._code_mode as cm

ORDER = ["intro", "setup", "load_data", "split", "metrics", "popular",
         "itemknn", "ials", "tfidf", "embeddings", "transformer_content",
         "hybrid", "evaluation", "demo", "next_steps"]

async with cm.get_context() as ctx:
    for name in ORDER:
        cell = ctx.cells[name]
        print("before run:", name, cell.status, cell.errors, flush=True)
        ctx.run_cell(name)
        for _ in range(240):  # up to 20 min per cell
            await asyncio.sleep(5)
            cell = ctx.cells[name]
            if cell.status in ("idle", "exception", "marimo-error"):
                break
        print("done:", name, cell.status, flush=True)
        if cell.errors:
            for e in cell.errors:
                print("ERROR", name, e.type, e.value, flush=True)
            break
        if cell.status == "exception":
            break
