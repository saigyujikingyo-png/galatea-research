"""Opt-in vLLM 0.31 lifecycle middleware for one exclusive subject window.

Use --middleware vllm_subject_lifecycle.SubjectLifecycle with server dev mode off.
The original engine implements draining; this adapter never changes weights,
clears caches, aborts unrelated requests, or powers down hardware.
"""
import asyncio
import json
import os
from pathlib import Path
import re


def _identity():
    window = os.environ.get("GALATEA_SUBJECT_WINDOW_ID", "")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,95}", window):
        raise RuntimeError("SUBJECT_WINDOW_ID")
    # Linux process start ticks, not a wall-clock estimate or a reused PID alone.
    birth = Path("/proc/self/stat").read_text().rsplit(") ", 1)[1].split()[19]
    return {"windowId": window, "pid": os.getpid(), "birthTicks": birth}


class SubjectLifecycle:
    def __init__(self, app):
        self.app = app
        self.lock = asyncio.Lock()
        self.identity = None
        self.generation = 0

    async def __call__(self, scope, receive, send):
        prefix = "/galatea/subject/"
        if scope["type"] != "http" or not scope.get("path", "").startswith(prefix):
            return await self.app(scope, receive, send)
        operation = scope["path"][len(prefix):]
        expected = {"pause": "POST", "resume": "POST", "state": "GET"}
        if operation not in expected:
            return await self.reply(send, 404, {"error": "SUBJECT_OPERATION"})
        if scope["method"] != expected[operation] or scope.get("query_string", b""):
            return await self.reply(send, 400, {"error": "SUBJECT_REQUEST"})
        try:
            async with self.lock:
                identity = _identity()
                if self.identity is None:
                    self.identity = identity
                if identity != self.identity:
                    raise RuntimeError("SUBJECT_IDENTITY_CHANGED")
                engine = scope["app"].state.engine_client
                if operation == "pause":
                    await engine.pause_generation(mode="wait", clear_cache=False)
                    self.generation += 1
                elif operation == "resume":
                    await engine.resume_generation()
                    self.generation += 1
                paused = await engine.is_paused()
                if type(paused) is not bool or (operation != "state" and paused != (operation == "pause")):
                    raise RuntimeError("SUBJECT_STATE")
                body = {"version": 1, "identity": identity, "generation": self.generation,
                        "operation": operation, "paused": paused}
            await self.reply(send, 200, body)
        except asyncio.CancelledError:
            # An interrupted HTTP caller has no physical-settlement receipt.
            raise
        except Exception:
            await self.reply(send, 503, {"error": "SUBJECT_LIFECYCLE_UNKNOWN"})

    @staticmethod
    async def reply(send, status, body):
        raw = json.dumps(body, separators=(",", ":")).encode("utf-8")
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(raw)).encode("ascii"))]})
        await send({"type": "http.response.body", "body": raw})
