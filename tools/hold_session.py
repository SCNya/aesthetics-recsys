"""Hold a marimo WS session open for a headless server (no browser).

Usage: python tools/hold_session.py <port> <file_path> [session_id]
Keeps the connection alive until killed; the notebook then appears in
`marimo pair list` and `marimo pair execute` can run against it.
"""
import asyncio
import sys
import urllib.parse
import uuid

import websockets


async def main(port, file_path, session_id=None):
    session_id = session_id or f"agent-{uuid.uuid4().hex[:12]}"
    qs = urllib.parse.urlencode({"session_id": session_id, "file": file_path})
    url = f"ws://127.0.0.1:{port}/ws?{qs}"
    print(f"connecting {url}", flush=True)
    async with websockets.connect(url, max_size=None) as ws:
        print(f"session {session_id} held", flush=True)
        while True:
            try:
                await ws.recv()
            except websockets.ConnectionClosed:
                print("connection closed", flush=True)
                return


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:3], *(sys.argv[3:] or [None])))
