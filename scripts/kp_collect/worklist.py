"""Worklist processing order: descending Kion view count, tie-break item_id.

row_no is stable (still assigned by item_id when the worklist is written) so
already-completed rows 1–200 stay completed and are skipped. The next batch
of N is the N highest-view unfinished items, which need not be row 201+.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Optional

import pandas as pd


def item_view_counts(interactions_path: Path, before: Optional[object] = None) -> dict[int, int]:
    """Number of Kion interactions per item_id.

    `before` is an exclusive date. Watches on or after it are the holdout
    and must not rank the catalog.
    """
    path = Path(interactions_path)
    if not path.is_file():
        return {}
    columns = ["item_id"]
    if before is not None:
        columns.append("last_watch_dt")
    frame = pd.read_parquet(path, columns=columns)
    if before is not None and len(frame):
        cutoff = pd.Timestamp(before)
        watched = pd.to_datetime(frame["last_watch_dt"])
        frame = frame[watched < cutoff]
    if not len(frame):
        return {}
    counts = frame["item_id"].astype(int).value_counts()
    return {int(k): int(v) for k, v in counts.items()}


def row_order_by_views(
    work: pd.DataFrame,
    view_counts: dict[int, int],
    stratify: bool = False,
) -> list[int]:
    """Return row_no values.

    Default order is (-views, item_id). With stratify=True the same counts
    are split into cold/mid/hot tertiles and round-robined, so a batch is
    not only the most-watched titles. Tie-break remains item_id.
    """
    rows = []
    for rec in work.itertuples(index=False):
        row_no = int(rec.row_no)
        item_id = int(rec.item_id)
        views = int(view_counts.get(item_id, 0))
        rows.append((views, item_id, row_no))
    if not stratify or len(rows) < 3:
        rows.sort(key=lambda r: (-r[0], r[1]))
        return [r[2] for r in rows]
    ranked = sorted(v for v, _, _ in rows)
    n = len(ranked)
    cold_edge = ranked[n // 3]
    hot_edge = ranked[(2 * n) // 3]
    bins: dict[int, list[tuple[int, int, int]]] = {0: [], 1: [], 2: []}
    for views, item_id, row_no in rows:
        if views <= cold_edge:
            bins[0].append((views, item_id, row_no))
        elif views <= hot_edge:
            bins[1].append((views, item_id, row_no))
        else:
            bins[2].append((views, item_id, row_no))
    for key in bins:
        bins[key].sort(key=lambda r: (-r[0], r[1]))
    order: list[int] = []
    idx = {0: 0, 1: 0, 2: 0}
    while len(order) < len(rows):
        progressed = False
        for key in (2, 1, 0):
            i = idx[key]
            if i < len(bins[key]):
                order.append(bins[key][i][2])
                idx[key] = i + 1
                progressed = True
        if not progressed:
            break
    return order


def select_batch(
    n_rows: int,
    completed: set[int],
    batch_size: int,
    start: Optional[int] = None,
    end: Optional[int] = None,
    order: Optional[list[int]] = None,
) -> list[int]:
    """Return unprocessed row_no values for this run.

    If --start/--end are given (1-based, inclusive), process that row_no
    slice (legacy window; used for rematch of 1–200) and skip completed
    rows, in row_no order. Otherwise walk `order` (view-count order if
    provided) or 1..n_rows and take the next `batch_size` unfinished rows.
    """
    if n_rows < 0:
        raise ValueError("n_rows must be >= 0")
    if batch_size <= 0:
        raise ValueError("--batch-size must be a positive integer")
    if start is not None or end is not None:
        lo = 1 if start is None else int(start)
        hi = n_rows if end is None else int(end)
        if lo < 1 or hi < 1:
            raise ValueError("--start/--end must be 1-based and >= 1")
        if lo > hi:
            raise ValueError("--start must be <= --end")
        if hi > n_rows:
            raise ValueError(f"--end {hi} is past the worklist length {n_rows}")
        return [r for r in range(lo, hi + 1) if r not in completed]
    sequence = order if order is not None else list(range(1, n_rows + 1))
    out: list[int] = []
    for r in sequence:
        r = int(r)
        if r < 1 or r > n_rows or r in completed:
            continue
        out.append(r)
        if len(out) >= batch_size:
            break
    return out
