"""Normal one-token AsyncLLM entry points for the separately initialized A and B."""
import asyncio
from time import monotonic_ns
from dataclasses import asdict
from contextlib import aclosing

from .payload import require
from .worker import captured_packet


async def call_worker(engine, action, data):
    results = await engine.collective_rpc("native_duplex", args=(action,data))
    require(len(results)==1,"expected exactly one TP1 worker")
    return results[0]


class EnginePort:
    """Synchronous bridge owner calls into its already running AsyncLLM event loop."""
    def __init__(self,engine,loop):
        self.engine,self.loop = engine,loop

    def run(self,async_fn,*args):
        try:
            current = asyncio.get_running_loop()
        except RuntimeError:
            current = None
        require(self.loop.is_running() and self.loop is not current,"call bridge operations outside the engine loop")
        return asyncio.run_coroutine_threadsafe(async_fn(*args),self.loop).result()

    def rpc(self,action,data):
        return self.run(call_worker,self.engine,action,data)


async def _forward(engine, action, data, prompt, uid):
    from vllm import SamplingParams
    nonce = data["nonce"]
    require(type(uid) is str and uid and prompt.get("cache_salt")==nonce,"fresh registered request salt required")
    params = SamplingParams(n=1,max_tokens=1,temperature=0,detokenize=False,
                            extra_args={"gemma_pilot":nonce,"native_kv_nonce":nonce})
    await call_worker(engine,action,{**data,"client_uid":uid})
    try:
        final = None
        async with aclosing(engine.generate(prompt,params,uid)) as stream:
            async for response in stream:
                require(final is None and response.request_id==uid,"response after terminal or wrong client UID")
                if response.finished:
                    final = response
        require(final is not None and len(final.outputs)==1 and len(final.outputs[0].token_ids)==1,"incomplete single token response")
        take_start = monotonic_ns()
        terminal = {"client_uid": uid, "token_id": final.outputs[0].token_ids[0]}
        result = await call_worker(engine, "take", {"nonce": nonce, "terminal": terminal})
        require(result["nonce"]==nonce and (result["uid"]==uid or result["uid"].startswith(uid+"-"))
                and result["argmax"]==final.outputs[0].token_ids[0],"client/worker token or UID mismatch")
        result.update(client_uid=uid,worker_uid=result["uid"],take_rpc_ns=monotonic_ns()-take_start)
        return result
    except BaseException as failure:
        # A newer request can already be active when cleanup reaches the worker.
        try:
            await call_worker(engine, "abort", {"nonce": nonce})
        except Exception as cleanup_error:
            failure.add_note(f"Scoped abort for {nonce!r} also failed: {cleanup_error}")
        raise


async def capture_event(engine,binding,ids,prompt,uid,receipt=None,*,projected_look=None):
    data = dict(binding=asdict(binding),ids=ids,nonce=binding.donor_nonce)
    if projected_look is not None:
        from .projected_merge import expected_image_rows
        expected = expected_image_rows(projected_look,binding,ids)
        require(projected_look["client_uid"] == uid, "foreign projected control UID")
        data["projected_look"] = projected_look
    result = await _forward(engine,"arm_capture",data,prompt,uid)
    verify_started = monotonic_ns()
    packet = captured_packet(result)
    require(packet.ref==binding.ref,"wrong captured event")
    if projected_look is not None:
        observed = result["projected_merge"]
        require(observed == dict(origin="edge_projection",worker_uid=result["uid"],client_uid=uid,
                                 nonce=binding.donor_nonce,edge_sha256=projected_look["edge_sha256"],images=expected),
                "projected merge evidence differs from B control")
    if receipt is not None:
        if projected_look is not None:
            receipt["projected_merge"] = observed
        receipt.update(client_uid=uid,worker_uid=result["uid"],nonce=result["nonce"],argmax=result["argmax"],
                       payload_sha256=packet.sha256,payload_bytes=packet.payload.nbytes,costs=dict(result["costs"],take_rpc_ns=result["take_rpc_ns"],
                       engine_packet_verify_ns=monotonic_ns()-verify_started))
        if "worker_weights" in result:
            receipt["worker_weights"] = dict(result["worker_weights"])
    return packet


async def consume_event(engine,handle,ids,prompt,uid,nonce):
    """Call within Peer.with_mount's synchronous operation via EnginePort.run."""
    return await _forward(engine,"arm_receive",dict(handle=handle.handle,ids=ids,nonce=nonce),prompt,uid)
