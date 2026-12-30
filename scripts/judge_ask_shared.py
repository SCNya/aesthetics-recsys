"""Ask the judge in the shared Chrome for Testing (one browser, three windows).

Not the user's Chrome. Resets to the clean AI-mode URL before and after.
Each slot uses its own window (slot 1 → window 0, slot 2 → window 1, etc.).
"""
import asyncio
import json
import sys
from pathlib import Path

import websockets

CLEAN = "https://www.google.com/search?atvm=2&udm=50"
SCRATCH = Path("/Users/vsevolod/.hermes/cache/scratch")
CDP_FILE = SCRATCH / "judge-shared-cdp.txt"
RESULT = SCRATCH / "judge-result.json"
READY = "AI Mode response is ready"
PAGE_STATE = r"""(() => {
  const body = document.body ? document.body.innerText : '';
  const limit = /AI Mode limit/i.test(body);
  const resumeMatch = body.match(/Come back at.{0,60}/i);
  const clean = location.href.includes('udm=50')
    && !location.href.includes('q=')
    && !body.includes('AI Mode response is ready')
    && !!document.querySelector('textarea')
    && !limit;
  return JSON.stringify({
    limit,
    clean,
    resume: resumeMatch ? resumeMatch[0].trim() : '',
    url: location.href.slice(0, 180)
  });
})()"""


class Cdp:
    def __init__(self, ws):
        self.ws = ws
        self.n = 0

    async def call(self, method, params=None, session_id=None):
        self.n += 1
        mid = self.n
        msg = {"id": mid, "method": method, "params": params or {}}
        if session_id:
            msg["sessionId"] = session_id
        await self.ws.send(json.dumps(msg))
        while True:
            got = json.loads(await self.ws.recv())
            if got.get("id") == mid:
                if "error" in got:
                    raise RuntimeError(f"{method}: {got['error']}")
                return got.get("result") or {}


async def page_session(cdp, slot):
    """Get session for the specific window assigned to this slot.
    
    Slot 1 → window 0, slot 2 → window 1, slot 3 → window 2.
    Does NOT close other windows (they belong to other slots).
    """
    targets = await cdp.call("Target.getTargets")
    pages = [
        t for t in targets.get("targetInfos", [])
        if t.get("type") == "page" and not str(t.get("url", "")).startswith("chrome")
    ]
    
    # Sort by creation order (CDP returns them in order)
    # Use slot-1 as index (slot 1 → 0, slot 2 → 1, etc.)
    window_idx = int(slot) - 1
    
    if window_idx >= len(pages):
        # Not enough windows — create one
        created = await cdp.call("Target.createTarget", {"url": CLEAN})
        target_id = created["targetId"]
    else:
        target_id = pages[window_idx]["targetId"]
    
    attached = await cdp.call(
        "Target.attachToTarget", {"targetId": target_id, "flatten": True}
    )
    return attached["sessionId"]


async def evaluate(cdp, session_id, expression):
    result = await cdp.call(
        "Runtime.evaluate",
        {"expression": expression, "returnByValue": True, "awaitPromise": True},
        session_id,
    )
    return (result.get("result") or {}).get("value")


async def wait_for(cdp, session_id, expression, timeout_s=25):
    for _ in range(timeout_s * 2):
        if await evaluate(cdp, session_id, expression):
            return True
        await asyncio.sleep(0.5)
    return False


def emit(result: dict) -> None:
    RESULT.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


def limit_result(state: dict) -> dict:
    return {
        "ok": False,
        "error": "ai-mode-limit",
        "reset": CLEAN,
        "url": state.get("url") or "",
        "resume": state.get("resume") or "",
        "reply": state.get("resume") or "You've hit your AI Mode limit",
    }


async def main():
    global CDP_FILE, RESULT
    slot = sys.argv[2]
    RESULT = SCRATCH / f"judge-{slot}-result.json"
    question = Path(sys.argv[1]).read_text(encoding="utf-8").strip()
    browser_ws = CDP_FILE.read_text(encoding="utf-8").strip()
    async with websockets.connect(browser_ws, max_size=8_000_000) as ws:
        cdp = Cdp(ws)
        session_id = await page_session(cdp, slot)
        await cdp.call("Page.enable", session_id=session_id)
        await cdp.call("Runtime.enable", session_id=session_id)
        await cdp.call("Page.navigate", {"url": CLEAN}, session_id)
        state = {}
        for _ in range(40):
            state = json.loads(await evaluate(cdp, session_id, PAGE_STATE) or "{}")
            if state.get("limit") or state.get("clean"):
                break
            await asyncio.sleep(0.5)
        if state.get("limit"):
            emit(limit_result(state))
            return
        if not state.get("clean"):
            emit({"ok": False, "error": "clean page not ready", "reset": CLEAN})
            return
        await evaluate(
            cdp,
            session_id,
            "document.querySelector('textarea').focus(); document.querySelector('textarea').click(); true",
        )
        await cdp.call("Input.insertText", {"text": question}, session_id)
        await asyncio.sleep(0.4)
        clicked = await evaluate(
            cdp,
            session_id,
            """(() => {
              const buttons = [...document.querySelectorAll('button')];
              const send = buttons.find(b => /send|submit|ask/i.test((b.getAttribute('aria-label') || '') + ' ' + (b.innerText || '')));
              if (send) { send.click(); return 'click'; }
              return 'enter';
            })()""",
        )
        if clicked != "click":
            for kind in ("keyDown", "keyUp"):
                await cdp.call(
                    "Input.dispatchKeyEvent",
                    {"type": kind, "key": "Enter", "code": "Enter", "windowsVirtualKeyCode": 13},
                    session_id,
                )
        prefix = json.dumps(question[:90], ensure_ascii=False)
        full_q = json.dumps(question, ensure_ascii=False)
        ready = False
        reply = ""
        url = ""
        saw_submitted = False
        blocked = False
        limited = False
        resume = ""
        for _ in range(70):
            await asyncio.sleep(1)
            raw = await evaluate(
                cdp,
                session_id,
                f"""(() => {{
                  const body = document.body ? document.body.innerText : '';
                  const ready = body.includes('AI Mode response is ready');
                  const submitted = location.href.includes('q=');
                  const blocked = /recaptcha|не робот/i.test(body) || location.href.includes('/sorry/');
                  const limit = /AI Mode limit/i.test(body);
                  const resumeMatch = body.match(/Come back at.{{0,60}}/i);
                  const q = {prefix};
                  const idx = body.lastIndexOf(q);
                  let text = idx >= 0 ? body.slice(idx + q.length) : '';
                  for (const stop of ['Skip to previous prompt', 'AI Mode response is ready']) {{
                    const at = text.indexOf(stop);
                    if (at >= 0) text = text.slice(0, at);
                  }}
                  const stripped = text.replaceAll('Принять или отвергнуть', '');
                  const verdict = stripped.includes('Принять') || stripped.includes('Отвергнуть');
                  return JSON.stringify({{
                    ready, submitted, verdict, blocked, limit,
                    resume: resumeMatch ? resumeMatch[0].trim() : '',
                    url: location.href.slice(0, 180),
                    text: text.trim().slice(0, 1400)
                  }});
                }})()""",
            ) or "{}"
            parsed = json.loads(raw)
            ready = bool(parsed.get("ready"))
            reply = parsed.get("text") or ""
            url = parsed.get("url") or ""
            if parsed.get("submitted"):
                saw_submitted = True
            blocked = bool(parsed.get("blocked"))
            if parsed.get("limit"):
                limited = True
                resume = parsed.get("resume") or resume
                ready = False
                break
            if blocked:
                ready = False
                break
            if saw_submitted and ready and len(reply) > 40:
                break
        else:
            ready = False
        result = {
            "ok": bool(ready and saw_submitted and not blocked and not limited),
            "reset": CLEAN,
            "url": url,
            "reply": reply[:1400],
        }
        if limited:
            result["ok"] = False
            result["error"] = "ai-mode-limit"
            result["resume"] = resume
        await cdp.call("Page.navigate", {"url": CLEAN}, session_id)
        emit(result)


if __name__ == "__main__":
    asyncio.run(main())