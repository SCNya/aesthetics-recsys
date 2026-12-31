"""Run logging: every experiment writes runs/<run_id>/ with config,
metrics, git hash, seed, wall time and peak GPU memory (plan rule 4)."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import torch


def git_hash():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


class RunLog:
    def __init__(self, run_id, config, seed=42, runs_root="runs"):
        self.dir = Path(runs_root) / run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.config, self.seed, self.t0 = config, seed, time.time()
        (self.dir / "config.yaml").write_text(
            json.dumps(config, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    def finish(self, metrics, extra=None, per_user=None):
        if per_user is not None:
            per_user.to_parquet(self.dir / "per_user.parquet", index=False)
        wall = time.time() - self.t0
        peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None
        (self.dir / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        (self.dir / "meta.json").write_text(json.dumps(
            {"git": git_hash(), "seed": self.seed, "wall_s": round(wall, 1),
             "peak_gpu_gb": round(peak, 3) if peak else None, **(extra or {})},
            ensure_ascii=False, indent=2), encoding="utf-8")
        return self.dir
