"""Portable protocol checks; actual vLLM/TP2 acceptance is separate."""
import asyncio
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from vllm_subject_lifecycle import SubjectLifecycle

IDENTITY = {"windowId": "synthetic-window", "pid": 123, "birthTicks": "456"}


class Engine:
    def __init__(self):
        self.paused = False
        self.calls = []
        self.drained = asyncio.Event()
        self.drained.set()

    async def pause_generation(self, **kwargs):
        self.calls.append(("pause", kwargs))
        await self.drained.wait()
        self.paused = True

    async def resume_generation(self):
        self.calls.append(("resume", {}))
        self.paused = False

    async def is_paused(self):
        return self.paused


class LifecycleTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.engine = Engine()
        self.forwarded = []
        async def app(scope, receive, send):
            self.forwarded.append(scope)
        self.subject = SubjectLifecycle(app)
        self.identity = patch("vllm_subject_lifecycle._identity", return_value=IDENTITY)
        self.identity.start()
        self.addCleanup(self.identity.stop)

    async def call(self, operation, method=None, query=b""):
        messages = []
        async def send(message): messages.append(message)
        scope = {"type": "http", "path": "/galatea/subject/" + operation,
                 "method": method or ("GET" if operation == "state" else "POST"),
                 "query_string": query, "app": SimpleNamespace(state=SimpleNamespace(engine_client=self.engine))}
        await self.subject(scope, None, send)
        return messages[0]["status"], json.loads(messages[1]["body"])

    async def test_pause_waits_for_actual_engine_drain_then_resumes(self):
        self.engine.drained.clear()
        task = asyncio.create_task(self.call("pause"))
        await asyncio.sleep(0)
        self.assertFalse(task.done())
        self.assertEqual(self.engine.calls, [("pause", {"mode": "wait", "clear_cache": False})])
        self.engine.drained.set()
        status, body = await task
        self.assertEqual(status, 200)
        self.assertEqual(body, {"version": 1, "identity": IDENTITY, "generation": 1, "operation": "pause", "paused": True})
        self.assertEqual((await self.call("state"))[1]["generation"], 1)
        self.assertEqual((await self.call("resume"))[1]["paused"], False)
        self.assertEqual(self.subject.generation, 2)

    async def test_original_requests_forward_without_new_engine_calls(self):
        scope = {"type": "http", "path": "/v1/chat/completions"}
        await self.subject(scope, None, None)
        self.assertEqual(self.forwarded, [scope])
        self.assertEqual(self.engine.calls, [])

    async def test_controls_are_serial(self):
        self.engine.drained.clear()
        a = asyncio.create_task(self.call("pause"))
        b = asyncio.create_task(self.call("resume"))
        await asyncio.sleep(0)
        self.assertFalse(b.done())
        self.assertEqual(len(self.engine.calls), 1)
        self.engine.drained.set()
        self.assertEqual((await a)[1]["generation"], 1)
        self.assertEqual((await b)[1]["generation"], 2)

    async def test_unknown_identity_or_engine_error_never_yields_settlement(self):
        await self.call("state")
        with patch("vllm_subject_lifecycle._identity", return_value={**IDENTITY, "birthTicks": "999"}):
            self.assertEqual((await self.call("pause"))[0], 503)
        self.assertEqual(self.engine.calls, [])
        async def fail(**kwargs): raise RuntimeError("private engine detail")
        self.engine.pause_generation = fail
        status, body = await self.call("pause")
        self.assertEqual((status, body), (503, {"error": "SUBJECT_LIFECYCLE_UNKNOWN"}))

    async def test_cancelled_drain_is_not_a_success(self):
        self.engine.drained.clear()
        task = asyncio.create_task(self.call("pause"))
        await asyncio.sleep(0)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError): await task
        self.assertFalse(self.engine.paused)
        self.assertEqual(self.subject.generation, 0)

    async def test_no_parameters_or_extra_operations(self):
        for args in [("pause", "GET", b""), ("pause", "POST", b"mode=abort"), ("update_weights", "POST", b"")]:
            self.assertIn((await self.call(*args))[0], [400, 404])
        self.assertEqual(self.engine.calls, [])


if __name__ == "__main__": unittest.main()
