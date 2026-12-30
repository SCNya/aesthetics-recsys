"""Time boundaries shared by the Kion catalog and the review collector.

The dates live in dataset/split_config.json. Collectors and the worklist
order must read them from here, not from a second hardcoded pair.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Optional


def default_config_path() -> Path:
    return Path(__file__).resolve().parent.parent.parent / "dataset" / "split_config.json"


def load_split_config(path: Optional[Path] = None) -> dict:
    path = Path(path) if path is not None else default_config_path()
    data = json.loads(path.read_text(encoding="utf-8"))
    val_start = date.fromisoformat(data["val_start_inclusive"])
    train_end = date.fromisoformat(data["train_end_inclusive"])
    if val_start > train_end:
        raise ValueError(f"val_start {val_start} is after train_end {train_end}")
    return {
        "val_start": val_start,
        "train_end": train_end,
        "kion_period_start": date.fromisoformat(data["kion_period_start"]),
        "note": data.get("note") or "",
        "path": path,
    }


def split_of(d: Optional[date], val_start: date, train_end: date) -> str:
    """train < val_start <= val <= train_end < test."""
    if d is None:
        return "unknown"
    if d > train_end:
        return "test"
    if d >= val_start:
        return "val"
    return "train"
