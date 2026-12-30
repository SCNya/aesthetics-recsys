#!/usr/bin/env python3
"""Shared judge browser: one Chromium, three windows, launched directly.

No keeper, no hermes launcher. Launches Chrome via command line, creates three
windows (one per judge slot), writes CDP URL to scratch, exits. The browser
process runs independently.

Usage: judge-browser-shared.py
Output: judge-shared-cdp.txt in scratch dir with websocket URL.
"""
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SCRATCH = Path(os.environ.get("HERMES_SCRATCH_DIR", Path("~/.hermes/cache/scratch").expanduser()))
CDP_FILE = SCRATCH / "judge-shared-cdp.txt"
CHROME = "/Users/vsevolod/.hermes/tools/chromium-1254/chrome-mac-arm64/Google Chrome for Testing.app/Contents/MacOS/Google Chrome for Testing"
PROFILE_DIR = SCRATCH / "judge-shared-profile"


def main():
    # Clean profile dir
    if PROFILE_DIR.exists():
        shutil.rmtree(PROFILE_DIR)
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)

    # Launch Chrome with 3 windows (about:blank each)
    argv = [
        CHROME,
        f"--user-data-dir={PROFILE_DIR}",
        "--remote-debugging-port=0",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-background-networking",
        "--disable-sync",
        "--disable-translate",
        "--disable-extensions",
        "--new-window", "about:blank",
        "--new-window", "about:blank",
        "--new-window", "about:blank",
    ]

    print(f"Launching Chrome (PID parent: {os.getpid()})", flush=True)
    proc = subprocess.Popen(
        argv,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    print(f"Chrome PID: {proc.pid}", flush=True)

    # Wait for DevToolsActivePort file
    devtools_file = PROFILE_DIR / "DevToolsActivePort"
    deadline = time.time() + 30
    while time.time() < deadline:
        if devtools_file.exists():
            break
        time.sleep(0.2)
    else:
        print("ERROR: DevToolsActivePort not found after 30s", flush=True)
        sys.exit(1)

    # Read port and browser ID
    lines = devtools_file.read_text().strip().splitlines()
    port = int(lines[0])
    browser_path = lines[1] if len(lines) > 1 else ""
    
    # browser_path already starts with /devtools/browser/...
    if browser_path.startswith("/"):
        cdp_url = f"ws://127.0.0.1:{port}{browser_path}"
    else:
        cdp_url = f"ws://127.0.0.1:{port}/devtools/browser/{browser_path}"
    
    print(f"CDP {cdp_url}", flush=True)
    print(f"PORT {port}", flush=True)
    print(f"PID {proc.pid}", flush=True)

    # Write CDP file
    CDP_FILE.parent.mkdir(parents=True, exist_ok=True)
    CDP_FILE.write_text(cdp_url + "\n", encoding="utf-8")
    print(f"Wrote: {CDP_FILE}", flush=True)

    # Verify browser is responding
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version", timeout=5) as resp:
            info = json.loads(resp.read().decode())
            print(f"Browser: {info.get('Browser', 'unknown')}", flush=True)
    except Exception as e:
        print(f"WARNING: Could not verify browser: {e}", flush=True)

    print("READY", flush=True)


if __name__ == "__main__":
    main()