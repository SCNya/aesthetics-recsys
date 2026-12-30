#!/usr/bin/env python3
"""Shared helpers for the Kinopoisk / critics collectors.

normalize_title, atomic writes, GracefulStop and signal handling used to be
copied across kp_unofficial_collect.py, critics_collect.py and
klemin_resolve_match.py.
"""
from __future__ import annotations

import json
import os
import re
import signal
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

import pandas as pd

MSK = ZoneInfo("Europe/Moscow")

# Distinct process exit codes (also used as CollectStop.exit_code).
EXIT_OK = 0
EXIT_QUOTA = 3  # quota exhausted, continue tomorrow
EXIT_AUTH = 4  # 401/403 — do not mark the current film complete
EXIT_CIRCUIT = 5  # too many consecutive 429/5xx

PUNCT_RE = re.compile(r"[^\w\s]+", flags=re.UNICODE)
SPACE_RE = re.compile(r"\s+")
YEAR_SPAN_RE = re.compile(r"^(\d{4})(?:\s*[-–—]\s*(\d{4}))?$")


class GracefulStop(Exception):
    """Raised after SIGINT/SIGTERM so the current row can be saved."""


class CollectStop(Exception):
    """Clean mid-run stop: quota, auth, or a circuit breaker.

    Progress must already be (or is about to be) written by the caller.
    """

    def __init__(self, message: str, exit_code: int, reason: str):
        super().__init__(message)
        self.exit_code = int(exit_code)
        self.reason = reason


class QuotaExhausted(CollectStop):
    def __init__(self, message: str = "quota exhausted, continue tomorrow"):
        super().__init__(message, EXIT_QUOTA, "quota")


class AuthDenied(CollectStop):
    def __init__(self, message: str, status: int = 0):
        super().__init__(message, EXIT_AUTH, "auth")
        self.status = int(status)


class CircuitOpen(CollectStop):
    def __init__(self, message: str, status: int = 0):
        super().__init__(message, EXIT_CIRCUIT, "circuit")
        self.status = int(status)


def msk_now() -> datetime:
    return datetime.now(MSK)


def msk_now_iso() -> str:
    return msk_now().isoformat(timespec="seconds")


def msk_date() -> str:
    return msk_now().date().isoformat()


def install_signal_handlers(flag: dict) -> None:
    def handler(signum, _frame):
        flag["stop"] = True
        flag["signum"] = signum

    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)


def normalize_title(s) -> str:
    """Same rule as notes/process_datasets.py and klemin_resolve_match.py."""
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    s = str(s).strip()
    if not s or s.lower() in {"nan", "none"}:
        return ""
    s = unicodedata.normalize("NFKC", s)
    s = s.replace("ё", "е").replace("Ё", "е").lower()
    s = PUNCT_RE.sub(" ", s)
    s = SPACE_RE.sub(" ", s).strip()
    return s


def year_to_int(v) -> Optional[int]:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    try:
        y = int(float(v))
    except (TypeError, ValueError):
        return None
    if 1870 <= y <= 2030:
        return y
    return None


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding=encoding)
    tmp.replace(path)


def atomic_write_json(path: Path, obj: Any, *, indent: Optional[int] = 2) -> None:
    """Write JSON atomically.

    Default indent=2 keeps existing collector state/progress readable.
    Pass indent=None for compact cache payloads.
    """
    text = json.dumps(obj, ensure_ascii=False, indent=indent, default=str)
    if not text.endswith("\n"):
        text += "\n"
    atomic_write_text(path, text)


def atomic_write_dataframe(path: Path, frame: pd.DataFrame) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if path.suffix == ".csv":
        frame.to_csv(tmp, index=False)
    elif path.suffix == ".parquet":
        frame.to_parquet(tmp, index=False)
    else:
        raise ValueError(f"unsupported table suffix: {path.suffix}")
    tmp.replace(path)


def append_jsonl(path: Path, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, default=str) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)


def resolve_project_root(explicit: Optional[Path] = None, env: str = "KP_ROOT", default: str = "/workspace/kp") -> Path:
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    raw = os.environ.get(env)
    if raw:
        return Path(raw).expanduser().resolve()
    here = Path(__file__).resolve().parent.parent
    if (here / "dataset" / "raw").is_dir():
        return here
    return Path(default).expanduser().resolve()
