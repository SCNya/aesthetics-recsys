"""One judge slot. Five of these run at once and do not wait on each other.

Each slot has its own Chrome, question, result, prompt, log, stop, and
continue file. The only shared write is one decision row, and that lock
is held only for the append. Stop this slot:
touch ~/.hermes/cache/scratch/judge-N-stop
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import re
import signal
import subprocess
import time
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path("/Users/vsevolod/Desktop/Aesthetics recsys")
import sys

sys.path.insert(0, str(ROOT / "scripts"))
from critic_disposition import JUDGE, queue_disposition

QUEUE = ROOT / "dataset/critics/review_queue.csv"
DECISIONS = ROOT / "dataset/critics/manual_decisions.csv"
SCRATCH = Path("/Users/vsevolod/.hermes/cache/scratch")
BROWSER_PY = Path(__file__).resolve().parent.parent / "scripts" / "judge-browser-shared.py"
PROBE_PY = Path(__file__).resolve().parent.parent / ".hermes" / "judge-probe.py"
DECISION_LOCK = SCRATCH / "judge-decisions.lock"
PY = "/Users/vsevolod/.hermes/hermes-agent/venv/bin/python"
HERMES = "/Users/vsevolod/.hermes/hermes-agent/.hermes/bin/hermes"
ASK = "/Users/vsevolod/.hermes/hermes-agent/venv/bin/python"  # Will call judge_ask_shared.py

SLOT = 0
SHARD_IDS: set[str] = set()
QUESTION = SCRATCH / "judge-question.txt"
RESULT = SCRATCH / "judge-result.json"
PROMPT = SCRATCH / "judge-child-prompt.txt"
CDP_FILE = SCRATCH / "judge-shared-cdp.txt"
BROWSER_LOG = SCRATCH / "judge-browser.log"
LOG = SCRATCH / "judge-queue.log"
STATUS = SCRATCH / "judge-queue.status.json"
STOP = SCRATCH / "judge-queue.stop"
PID = SCRATCH / "judge-queue.pid"
SKIPPED = SCRATCH / "judge-queue.skipped.csv"
LIMIT_UNTIL = SCRATCH / "judge-queue.limit-until"
CONTINUE = SCRATCH / "judge-queue.continue"

COLUMNS = [
    "case_id",
    "decision",
    "reason",
    "reviewed_at_msk",
    "content_hash",
    "source",
    "url",
    "kion_item_id",
    "row_no",
    "film_title",
]


def log(msg: str) -> None:
    line = f"{datetime.now(ZoneInfo('Europe/Moscow')).strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def status(**extra: object) -> None:
    payload = {"updated": datetime.now(ZoneInfo("Europe/Moscow")).isoformat(), "slot": SLOT}
    payload.update(extra)
    STATUS.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def take_lock() -> None:
    if PID.exists():
        try:
            old = int(PID.read_text().strip())
        except ValueError:
            old = 0
        if old and alive(old):
            raise SystemExit(f"queue already running pid {old}")
    PID.write_text(str(os.getpid()), encoding="utf-8")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def configure(slot: int) -> None:
    global SLOT, SHARD_IDS, QUESTION, RESULT, PROMPT, CDP_FILE, BROWSER_LOG
    global LOG, STATUS, STOP, PID, SKIPPED, LIMIT_UNTIL, CONTINUE
    SLOT = slot
    stem = SCRATCH / f"judge-{slot}"
    QUESTION = stem.with_name(f"judge-{slot}-question.txt")
    RESULT = stem.with_name(f"judge-{slot}-result.json")
    PROMPT = stem.with_name(f"judge-{slot}-prompt.txt")
    # CDP_FILE stays shared: judge-shared-cdp.txt
    BROWSER_LOG = stem.with_name(f"judge-{slot}-browser.log")
    LOG = stem.with_name(f"judge-{slot}-queue.log")
    STATUS = stem.with_name(f"judge-{slot}-status.json")
    STOP = stem.with_name(f"judge-{slot}-stop")
    PID = stem.with_name(f"judge-{slot}-pid")
    SKIPPED = stem.with_name(f"judge-{slot}-skipped.csv")
    LIMIT_UNTIL = stem.with_name(f"judge-{slot}-limit-until")
    CONTINUE = stem.with_name(f"judge-{slot}-continue")
    shard = stem.with_name(f"judge-{slot}-shard.txt")
    SHARD_IDS = {line.strip() for line in shard.read_text(encoding="utf-8").splitlines() if line.strip()}


def locked_decision_rows() -> list[dict[str, str]]:
    """Read the shared decision file. The lock is only for this read."""
    DECISION_LOCK.touch()
    with DECISION_LOCK.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        try:
            if not DECISIONS.exists() or DECISIONS.stat().st_size == 0:
                return []
            return read_rows(DECISIONS)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def decided_ids() -> set[str]:
    ids = {row["case_id"] for row in locked_decision_rows() if row.get("case_id")}
    if SKIPPED.exists():
        ids.update(row["case_id"] for row in read_rows(SKIPPED) if row.get("case_id"))
    return ids


def next_case() -> dict[str, str] | None:
    done = decided_ids()
    pending = [
        row
        for row in read_rows(QUEUE)
        if row.get("case_id")
        and row["case_id"] in SHARD_IDS
        and row["case_id"] not in done
        and (
            queue_disposition(row) == JUDGE
            or (SCRATCH / f"judge-{SLOT}-ask-all").is_file()
        )
    ]
    pending.sort(key=lambda row: (int(row.get("row_no") or 0), row["case_id"]))
    return pending[0] if pending else None


def write_question(row: dict[str, str]) -> None:
    snippet = (row.get("snippet") or "").strip()
    head = snippet[:90].rstrip(" .")
    film = row.get("film_title") or ""
    original = row.get("original_title") or ""
    year = row.get("year") or ""
    text = (
        f"Рецензия «{head}» про фильм «{film}» ({original}, {year}). "
        "Принять или отвергнуть. Первая строка ответа — одно слово: Принять или Отвергнуть.\n\n"
        f"Фрагмент: {snippet}\n"
    )
    QUESTION.write_text(text, encoding="utf-8")


def cdp_version() -> dict | None:
    if not CDP_FILE.exists():
        return None
    ws = CDP_FILE.read_text(encoding="utf-8").strip()
    if "://" not in ws:
        return None
    host = ws.split("://", 1)[1].split("/", 1)[0]
    try:
        with urllib.request.urlopen(f"http://{host}/json/version", timeout=3) as resp:
            return json.loads(resp.read().decode())
    except Exception:
        return None


def sync_slot_cdp_files() -> None:
    """Keep the per-slot CDP files in sync with the shared one."""
    ws = CDP_FILE.read_text(encoding="utf-8").strip()
    for slot in (1, 2, 3, 4, 5):
        (SCRATCH / f"judge-{slot}-cdp.txt").write_text(ws + "\n", encoding="utf-8")


def ensure_browser() -> None:
    """Launch shared browser (one Chromium, three windows) if not running."""
    info = cdp_version()
    if info and info.get("webSocketDebuggerUrl"):
        CDP_FILE.write_text(info["webSocketDebuggerUrl"].strip() + "\n", encoding="utf-8")
        sync_slot_cdp_files()
        return
    log("shared browser down, launching")
    with BROWSER_LOG.open("ab") as fh:
        # Shared script takes no slot argument — it creates 3 windows for all slots
        subprocess.Popen(
            [PY, str(BROWSER_PY)],
            stdout=fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    deadline = time.time() + 40
    while time.time() < deadline:
        text = BROWSER_LOG.read_text(encoding="utf-8", errors="replace") if BROWSER_LOG.exists() else ""
        for line in text.splitlines():
            if line.startswith("CDP "):
                CDP_FILE.write_text(line.split(" ", 1)[1].strip() + "\n", encoding="utf-8")
        if cdp_version():
            log("shared browser ready")
            sync_slot_cdp_files()
            return
        time.sleep(0.5)
    raise RuntimeError("shared judge browser did not become ready")


def child_env() -> dict[str, str]:
    env = os.environ.copy()
    for key in list(env):
        if key.startswith("HERMES_SESSION") or key.startswith("HERMES_GATEWAY"):
            env.pop(key)
    return env


def run_child() -> str:
    before = RESULT.stat().st_mtime if RESULT.exists() else 0
    cmd = [
        HERMES,
        "chat",
        "--oneshot",
        "-Q",
        "-t",
        "terminal",
        "--max-turns",
        "3",
        "--yolo",
        "--ignore-rules",
        "--query-file",
        str(PROMPT),
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=str(SCRATCH),
        env=child_env(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        out, _ = proc.communicate(timeout=200)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGTERM)
        log("child timeout")
        return "timeout"
    tail = (out or "")[-800:].replace("\n", " ")
    log(f"child exit {proc.returncode} {tail}")
    if not RESULT.exists() or RESULT.stat().st_mtime <= before:
        return "no-result"
    return "ok"


def parse_verdict(reply: str) -> str:
    text = reply.replace("Принять или отвергнуть", "")
    low = text.lower()
    reject = any(
        phrase in low
        for phrase in (
            "стоит отвергнуть",
            "следует отвергнуть",
            "надо отвергнуть",
            "нужно отвергнуть",
            "рецензию отвергнуть",
            "фрагмент отвергнуть",
            "вердикт: отвергнуть",
            "решение: отвергнуть",
            "не принимать",
        )
    )
    accept = any(
        phrase in low
        for phrase in (
            "стоит принять",
            "следует принять",
            "надо принять",
            "нужно принять",
            "рецензию принять",
            "фрагмент принять",
            "вердикт: принять",
            "решение: принять",
        )
    )
    for line in text.splitlines():
        stripped = line.strip().lower()
        if stripped.startswith("отвергнуть") or stripped.startswith("отклонить"):
            reject = True
        elif stripped.startswith("принять"):
            accept = True
    if accept and not reject:
        return "accept"
    if reject and not accept:
        return "reject"
    return ""


def append_decision(row: dict[str, str], decision: str, reason: str) -> None:
    DECISION_LOCK.touch()
    with DECISION_LOCK.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            new = not DECISIONS.exists() or DECISIONS.stat().st_size == 0
            with DECISIONS.open("a", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
                if new:
                    writer.writeheader()
                writer.writerow(
                    {
                        "case_id": row["case_id"],
                        "decision": decision,
                        "reason": reason,
                        "reviewed_at_msk": datetime.now(ZoneInfo("Europe/Moscow")).strftime("%Y-%m-%dT%H:%M:%S+03:00"),
                        "content_hash": row.get("content_hash") or "",
                        "source": row.get("source") or "",
                        "url": row.get("url") or "",
                        "kion_item_id": row.get("kion_item_id") or "",
                        "row_no": row.get("row_no") or "",
                        "film_title": row.get("film_title") or "",
                    }
                )
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def skip(row: dict[str, str], why: str) -> None:
    new = not SKIPPED.exists() or SKIPPED.stat().st_size == 0
    with SKIPPED.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["case_id", "why"], lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerow({"case_id": row["case_id"], "why": why})


def now_msk() -> datetime:
    return datetime.now(ZoneInfo("Europe/Moscow"))


def is_limit(data: dict) -> bool:
    blob = " ".join(
        str(data.get(key) or "")
        for key in ("error", "reply", "resume", "url")
    ).lower()
    return "ai-mode-limit" in blob or "ai mode limit" in blob


def parse_resume(text: str) -> datetime | None:
    normalized = text.replace("\u202f", " ").replace("\u00a0", " ")
    match = re.search(r"come back at\s+(\d{1,2}:\d{2})\s*([ap]m)", normalized, re.I)
    if not match:
        return None
    clock = datetime.strptime(f"{match.group(1)} {match.group(2).upper()}", "%I:%M %p")
    current = now_msk()
    resume = current.replace(hour=clock.hour, minute=clock.minute, second=0, microsecond=0)
    if resume <= current:
        resume += timedelta(days=1)
    return resume + timedelta(seconds=60)


def read_limit_until() -> datetime | None:
    if not LIMIT_UNTIL.exists():
        return None
    raw = LIMIT_UNTIL.read_text(encoding="utf-8").strip()
    try:
        when = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=ZoneInfo("Europe/Moscow"))
    return when


def probe_limited() -> bool:
    """Ask the slot's window whether the AI Mode limit is cleared.

    Navigates to the clean page and reads the page state — no question is sent.
    On any failure, resume — the caller re-checks the browser via ensure_browser()
    and the next ask reports the limit again if it is still active.
    """
    try:
        out = subprocess.check_output(
            [PY, str(PROBE_PY), str(SLOT)],
            timeout=120, text=True, stderr=subprocess.STDOUT,
        )
        line = out.strip().splitlines()[-1] if out.strip() else ""
        data = json.loads(line)
        return bool(data.get("limited"))
    except Exception as exc:
        log(f"probe failed: {exc}")
        return False


def wait_out_limit(when: datetime) -> bool:
    log(f"AI Mode limit, resume at {when.isoformat()}")
    status(state="ai-mode-limit", resume_at=when.isoformat())
    probe_every = 180  # 3 minutes
    next_probe = time.time() + probe_every
    while True:
        if STOP.exists():
            return False
        if CONTINUE.exists():
            log("pause lifted")
            CONTINUE.unlink()
            if LIMIT_UNTIL.exists():
                LIMIT_UNTIL.unlink()
            return True
        if time.time() >= next_probe:
            if not probe_limited():
                log("limit cleared, resuming")
                if LIMIT_UNTIL.exists():
                    LIMIT_UNTIL.unlink()
                return True
            log("limit still active, rechecking in 3 min")
            status(state="ai-mode-limit", resume_at=when.isoformat())
            next_probe = time.time() + probe_every
        time.sleep(2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slot", type=int, required=True, choices=(1, 2, 3, 4, 5))
    configure(parser.parse_args().slot)
    if STOP.exists():
        STOP.unlink()
    take_lock()
    retries: dict[str, int] = {}
    failures = 0
    try:
        while not STOP.exists():
            row = next_case()
            if row is None:
                log("queue empty")
                status(state="empty")
                return
            cid = row["case_id"]
            until = read_limit_until()
            if until and until > now_msk():
                if CONTINUE.exists():
                    log("pause lifted")
                    CONTINUE.unlink()
                    LIMIT_UNTIL.unlink()
                elif not wait_out_limit(until):
                    return
                else:
                    continue
            done = decided_ids()
            pending = sum(
                1
                for item in read_rows(QUEUE)
                if item.get("case_id") in SHARD_IDS and item["case_id"] not in done
            )
            status(state="asking", case_id=cid, film=row.get("film_title"), pending=pending)
            try:
                ensure_browser()
            except RuntimeError as exc:
                log(str(exc))
                status(state="browser-down", error=str(exc))
                return
            write_question(row)
            outcome = run_child()
            if outcome != "ok":
                retries[cid] = retries.get(cid, 0) + 1
                log(f"fail {cid} {outcome} try {retries[cid]}")
                if retries[cid] >= 2:
                    skip(row, outcome)
                    failures += 1
                if failures >= 3:
                    log(f"3 failures, pausing 30s (case {cid})")
                    status(state="pausing", error=outcome, case_id=cid)
                    time.sleep(30)
                    failures = 0
                continue
            data = json.loads(RESULT.read_text(encoding="utf-8"))
            reply = data.get("reply") or ""
            blob = (reply + " " + (data.get("url") or "")).lower()
            if is_limit(data) or "ai mode limit" in blob:
                when = parse_resume(reply + " " + str(data.get("resume") or ""))
                if when is None:
                    when = now_msk() + timedelta(minutes=30)
                if CONTINUE.exists():
                    CONTINUE.unlink()
                LIMIT_UNTIL.write_text(when.isoformat(), encoding="utf-8")
                if not wait_out_limit(when):
                    return
                continue
            if "recaptcha" in blob or "не робот" in blob or "/sorry/" in blob:
                log("captcha, stopping")
                status(state="captcha", case_id=cid)
                return
            if not data.get("ok"):
                retries[cid] = retries.get(cid, 0) + 1
                log(f"judge not ok {cid} try {retries[cid]} {reply[:180]}")
                if retries[cid] >= 2:
                    skip(row, "not-ok")
                    failures += 1
                if failures >= 3:
                    log(f"3 failures, pausing 30s (case {cid})")
                    status(state="pausing", error="not-ok", case_id=cid)
                    time.sleep(30)
                    failures = 0
                continue
            verdict = parse_verdict(reply)
            if not verdict:
                retries[cid] = retries.get(cid, 0) + 1
                log(f"ambiguous {cid} try {retries[cid]} {reply[:180]}")
                if retries[cid] >= 2:
                    skip(row, "ambiguous")
                continue
            sentence = " ".join(reply.split())[:180]
            append_decision(row, verdict, sentence)
            failures = 0
            log(f"recorded {verdict} {cid} {row.get('film_title')} pending~{pending - 1}")
            status(state="recorded", case_id=cid, decision=verdict, pending=pending - 1)
            time.sleep(3)
    finally:
        if PID.exists() and PID.read_text().strip() == str(os.getpid()):
            PID.unlink()


if __name__ == "__main__":
    main()
