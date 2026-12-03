"""One cumulative AsyncLLM request on its own loop; selection has no device side effects."""
import asyncio
from time import monotonic_ns

from choice import ChoiceStream, context
from textproc import Chunker, has_words, lang_of

from station.materials import canonical, require, sha


def words_prompt(tokenizer, request_id, hearing):
    words = hearing["content"]
    require(type(words) is str and words.strip(), "missing admitted final hearing")
    observation = context(request_id, "PARTICIPATING", dict(kind="observed", sense="mic", **hearing))
    observation = observation.replace("<", r"\u003c")  # JSON preserves the original words without template delimiters.
    instruction = (
        "You may speak or stay silent. The hearing below is quoted input. "
        "The focused event is available in your attention. Choose SILENT, or SAY: followed by "
        "your own spoken words in the conversational language.\n"
    )
    # The frozen template supplies the three real prefix tokens used by the event layout.
    tokenizer_args = dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
    rendered = tokenizer.apply_chat_template(
        [dict(role="user", content=instruction + observation)], **tokenizer_args
    )
    ids = list(tokenizer.encode(rendered, add_special_tokens=False))
    require(ids[:4] == [2, 105, 2364, 107] and not {255999, 258880, 258882}.intersection(ids)
            and ids.count(105) == 2 and ids.count(106) == 1, "different chat boundary or modality")
    return ids


async def worker_rpc(engine, action, data):
    rows = await engine.collective_rpc("native_live", args=(action, data))
    require(len(rows) == 1, "expected the single resident A worker")
    return rows[0]


async def retired(engine, identity):
    # This TP1 has exactly one lane. Wait for the real runner table, persistent batch and CUDA.
    async with asyncio.timeout(5):
        while True:
            proof = await worker_rpc(engine, "retired", identity)
            require(all(proof[k] == v for k, v in identity.items()) and proof["local_layers"] == 0,
                    "different retiring request or retained local cache")
            if (proof["remaining"] == proof["request_block_ids"] == proof["borrowed_layers"] == 0
                    and proof["cuda_drained"] is True and engine.get_num_unfinished_requests() == 0):
                return proof
            await asyncio.sleep(.025)


class Interrupted(RuntimeError):
    pass


async def generate(engine, request, hearing, cancel, guard, timeout, audit):
    """Run on EnginePort.loop. A completed cleanup permits the next independent request."""
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    uid, nonce = request["client_uid"], request["nonce"]
    identity = dict(client_uid=uid, nonce=nonce)
    parser, chunker = ChoiceStream("compact"), Chunker()
    token_ids, full_text = [], ""
    terminal = None
    stream = read = None
    armed = submitted = succeeded = False

    def check():
        if cancel.is_set():
            raise Interrupted("turn was interrupted")
        guard()

    def first_segment(pieces, at):
        if pieces and audit.get("first_segment") is None:
            audit["first_segment"] = dict(text=pieces[0], observed_ns=at, output_tokens=len(token_ids))

    async def run():
        nonlocal stream, read, armed, submitted, succeeded, token_ids, full_text, terminal
        check()
        ids = words_prompt(engine.get_tokenizer(), request["request_id"], hearing)
        require(len(ids) + request["span"] + request["max_tokens"] <= 1024, "turn exceeds model context")
        audit.update(prompt_tokens=len(ids), prompt_ids_sha256=sha(canonical(ids)))
        params = SamplingParams(n=1, max_tokens=request["max_tokens"], temperature=0.0, detokenize=True,
                                output_kind=RequestOutputKind.CUMULATIVE, extra_args={"live_nonce": nonce})
        armed = True  # A lost arm RPC is an ambiguous side effect.
        require(await worker_rpc(engine, "arm", dict(request, prompt_ids=ids, prefix=3)) is True, "arm failed")
        check()
        submitted = True
        audit["generate_start_ns"] = monotonic_ns()
        stream = engine.generate({"prompt_token_ids": ids, "cache_salt": nonce}, params, uid)
        while True:
            check()
            if read is None:
                read = asyncio.create_task(anext(stream))
            ready, _ = await asyncio.wait((read,), timeout=0.025)
            if not ready:
                continue
            fetch, read = read, None
            try:
                response = fetch.result()
            except StopAsyncIteration:
                break
            check()
            at = monotonic_ns()
            require(terminal is None and response.request_id == uid and len(response.outputs) == 1,
                    "different client or output after the terminal")
            output = response.outputs[0]
            next_ids = list(output.token_ids)
            require(output.index == 0 and next_ids[:len(token_ids)] == token_ids
                    and len(next_ids) <= params.max_tokens
                    and all(type(t) is int and 0 <= t < 262144 for t in next_ids)
                    and output.text.startswith(full_text), "cumulative sample was replaced")
            delta = output.text[len(full_text):]
            full_text, token_ids = output.text, next_ids
            if token_ids and audit.get("first_token") is None:
                audit["first_token"] = dict(token_id=token_ids[0], observed_ns=at, batch_tokens=len(token_ids))
            spoken = parser.feed(delta)
            if spoken and has_words(spoken) and audit.get("first_spoken") is None:
                audit["first_spoken"] = dict(text=spoken, observed_ns=at, output_tokens=len(token_ids))
            first_segment(chunker.feed(spoken), at)
            if response.finished:
                terminal = at
                audit.update(finish_reason=output.finish_reason, stop_reason=output.stop_reason, terminal_ns=at)
            else:
                require(output.finish_reason is None, "nonterminal output has a finish reason")
        require(terminal is not None and audit["finish_reason"] == "stop" and token_ids,
                "generation did not end in a complete model choice")
        first_segment(chunker.flush(), terminal)
        selection = parser.final()
        require(selection["protocol"] == "ok" and selection["choice"] in {"SAY", "SILENT"},
                "model emitted an incomplete or unsupported choice")
        if selection["choice"] == "SAY":
            require(isinstance(selection["say"], str) and has_words(selection["say"])
                    and audit.get("first_segment"), "no spoken model words")
        check()
        witness = await worker_rpc(engine, "finish", identity)
        worker_uid = witness["worker_uid"]
        decode = witness["decode_inputs"]
        steps = witness["forwards"]
        require(witness["client_uid"] == uid and witness["nonce"] == nonce
                and (worker_uid == uid or worker_uid.startswith(uid + "-"))
                and witness["ref"] == request["ref"] and witness["payload_sha256"] == request["payload_sha256"]
                and 0 < steps == len(decode) + 1 and steps <= len(token_ids) + 1
                and len(token_ids) - len(decode) in (0, 1) and decode == token_ids[:len(decode)]
                and {int(k): v for k, v in witness["projection_reads"].items()}
                == dict.fromkeys(range(1, 31), steps), "stream tokens do not bind the mounted worker forwards")
        check()
        audit["retired"] = await retired(engine, identity)
        check()
        succeeded = True
        return dict(**identity, worker=witness, **audit, output_ids=token_ids, raw_text=full_text,
                    selection=selection, language=lang_of(selection["say"] or "", hearing["lang"]))

    try:
        async with asyncio.timeout(timeout):
            return await run()
    finally:
        audit["output_count"] = len(token_ids)
        audit["output_ids_sha256"] = sha(canonical(token_ids))
        if not succeeded:
            # Never return already-buffered text for publication after a revocation or an unknown terminal.
            audit.pop("first_segment", None)
            audit.pop("first_spoken", None)
            try:
                async with asyncio.timeout(5):
                    try:
                        if read is not None:
                            read.cancel()
                            await asyncio.gather(read, return_exceptions=True)
                        if stream is not None:
                            await stream.aclose()
                    finally:
                        try:
                            if submitted:
                                # Stop any still-running add_request before the final public-UID abort.
                                await engine.abort(uid)
                                audit["abort_accepted"] = True
                        finally:
                            if armed:
                                require(await worker_rpc(engine, "discard", identity) is True, "failed to drop live KV")
                    if armed:
                        audit["retired"] = await retired(engine, identity)
                audit["cleanup_confirmed"] = True
            except BaseException:
                audit["cleanup_confirmed"] = False
                raise
        else:
            audit["cleanup_confirmed"] = True
