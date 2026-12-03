"""One normal, isolated AsyncLLM.generate per UID. The station owns the engine loop and both leases."""
import asyncio
import json
import struct
from contextlib import aclosing
from dataclasses import asdict
from time import monotonic_ns
from model.engine import EnginePort
from model.payload import Binding, encoded, sha
from model.registration import FILES_SHA256
from model.worker import RPCReceiver
from galatea_duplex.contracts import EventPacket

from .book import canonical, digest, require


async def public_rpc(engine, action, data):
    replies = await engine.collective_rpc("native_public", args=(action, data))
    require(len(replies) == 1, "public worker requires TP1")
    return replies[0]


def target_params(**kwargs):
    from vllm import SamplingParams
    return SamplingParams(**kwargs)


async def _generate(engine, params_factory, spec, data, guard):
    uid, nonce = data["uid"], data["nonce"]
    prompt = {"prompt_token_ids": list(data["ids"]), "cache_salt": nonce}
    params = params_factory(**spec, n=1, detokenize=True, extra_args={"public_nonce": nonce})
    guard()
    async with asyncio.timeout(guard()):
        await public_rpc(engine, "arm", data)
        taken = False
        try:
            start = monotonic_ns()
            final = None
            async with aclosing(engine.generate(prompt, params, uid)) as stream:
                async for reply in stream:
                    guard()
                    require(final is None and reply.request_id == uid and
                            list(reply.prompt_token_ids) == data["ids"], "unexpected model reply or input")
                    if reply.finished:
                        final = reply
            require(final is not None and len(final.outputs) == 1, "missing terminal decoder output")
            result = final.outputs[0]
            tokens = list(result.token_ids)
            require(isinstance(result.text, str) and 0 < len(tokens) <= spec["max_tokens"]
                    and all(type(i) is int and 0 <= i < 262144 for i in tokens)
                    and result.finish_reason in ("stop", "length"), "incomplete decoder stream")
            guard()
            observed = await public_rpc(engine, "take", dict(session=data["session"], nonce=nonce))
            taken = True
            worker_uid = observed["worker_uid"]
            require(observed["uid"] == uid and observed["nonce"] == nonce and
                    (worker_uid == uid or worker_uid.startswith(uid+"-"))
                    and observed["prompt_token_ids"] == data["ids"] and len(observed["steps"]) == len(tokens)
                    and observed["consumed_handles"] == data.get("handles", []), "worker and client disagree")
            steps = observed["steps"]
            require(steps[0]["physical_token_ids"] == data["ids"] and
                    [s["physical_token_ids"] for s in steps[1:]] == [[i] for i in tokens[:-1]],
                    "continuation was not fed the previously emitted token")
            return dict(**observed, token_ids=tokens, emitted=result.text, finish_reason=result.finish_reason,
                        stop_reason=result.stop_reason, started_ns=start, finished_ns=monotonic_ns())
        except BaseException as original:
            if not taken:
                # generate/aclosing aborts the client request. Discard the local history even on a partial stream.
                try:
                    await public_rpc(engine, "abort", dict(session=data["session"], nonce=nonce))
                except Exception as cleanup:
                    original.add_note("worker abort returned " + repr(cleanup))
            raise


async def generate(engine, params_factory, spec, data, guard):
    """Poll the live station fence even when the next decoder response has not arrived."""
    request = asyncio.create_task(_generate(engine, params_factory, spec, data, guard))
    try:
        while not request.done():
            await asyncio.wait({request}, timeout=min(0.1, guard()))
        guard()
        return request.result()
    finally:
        if not request.done():
            request.cancel()
            try:
                await request
            except asyncio.CancelledError:
                pass


class ModelPort:
    origin = "target"

    def __init__(self, port, guard, identity):
        require(isinstance(port, EnginePort), "station must provide its running EnginePort")
        require(identity["files_sha256"] == sha(encoded(identity["files"])) == FILES_SHA256
                and identity["revision"] == "a19cfe00be84568a6867111c9a68c9c44fdcffe6", "executing checkpoint")
        self.port, self.guard = port, guard
        self.identity = identity
        self.params = target_params

    def rpc(self, action, data):
        async def bounded():
            timeout = 5 if action in ("discard", "close") else self.guard()
            async with asyncio.timeout(timeout):
                return await public_rpc(self.port.engine, action, data)
        return self.port.run(bounded)

    def open(self, session):
        self.rpc("open", {"session": session})
        self.session = session

    def close(self, *, complete):
        self.rpc("close", {"session": self.session, "complete":complete})

    def receiver(self):
        return RPCReceiver(lambda act, d: self.rpc(act, {**d, "session": self.session}), layout="event30")

    def withdraw_donor(self, grant):
        return self.rpc("withdraw_donor", dict(session=self.session, source=asdict(grant)))

    def inspect_read(self, handle, uid):
        result = self.rpc("use", dict(session=self.session, handle=handle.handle, uid=uid))
        require(result["uid"] == uid and result["handle"] == handle.handle and result["worker_pid"] > 0
                and set(result["samples"]) == {str(i) for i in range(1, 31)}, "incomplete mounted read")
        return result

    def run(self, spec, kind, uid, ids, **data):
        nonce = digest(canonical([self.session, uid]))[:32]
        return self.port.run(generate, self.port.engine, self.params, spec,
                             dict(**data, session=self.session, kind=kind, uid=uid, nonce=nonce,
                                  ids=list(ids), limit=spec["max_tokens"]), self.guard)

    def capture(self, ref, ids, span, uid):
        nonce = digest(canonical([self.session, uid]))[:32]
        binding = Binding(ref, nonce, "event30", *span)
        item = self.run(dict(max_tokens=1, temperature=0, ignore_eos=False, stop_token_ids=[]),
                        "capture", uid, ids, binding=asdict(binding))
        raw = item.pop("payload")
        require(type(raw) is bytes and sha(raw) == item["sha256"], "B return payload SHA")
        reg = item["text_registration"]
        require(reg["uid"] == uid and reg["ref"] == asdict(ref) and reg["nonce"] == nonce
                and reg["source_ids_sha256"] == digest(canonical(ids))
                and reg["source_range"] == list(span), "B worker returned another text registration")
        hlen, = struct.unpack_from(">I", raw)
        require(0 < hlen <= 32768, "event30 header extent")
        header = json.loads(raw[4:4+hlen])
        require(header["binding"] == asdict(binding) and
                [(s["layer"], s["field"]) for s in header["segments"]] ==
                [(d,f) for d,f,_ in binding.segments()], "B event30 segment identity")
        item.update(event30_header=header, header_sha256=sha(raw[4:4+hlen]))
        return binding, EventPacket(ref, memoryview(raw), item["sha256"]), item
