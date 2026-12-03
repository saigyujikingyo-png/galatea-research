"""Native GB10 free-name and first-token readout from the signed public content panel."""
import asyncio
import hashlib
import io
import itertools
import json
import os
from pathlib import Path
import re
import sys
from unittest.mock import patch
from uuid import UUID, uuid4

from fixed_o300_records import require, sha

TAG = "right-cache-content-positive-01"
PNG = "25204c2e092ce3412394c5d1679ddc4a5c2618881b117239173d6acb0a9cd652"
RGB = "096be96d917a56f94571991d8d533e42d33e25443b549660f3ff7958f90ec8d7"
INDEX = "ac5e677ed9f8d9b689170bbae0c88ce163e284d02b09100e14afddaa9ec4a15c"
LIMIT = {"free": 32, "choice": 1}
LABELS = ("id", "event", "order", "axis", "mode")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _append(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def _views(a, book, stage, processor):
    from PIL import Image
    from campaign_cache import render
    from pilot_capture import cpu_prepare
    from pilot_inputs import ASSETS

    require(book.get("schema") == "galatea.right-cache-content-positive.book.v1"
            and book.get("ticket") == TAG and book.get("kind") == "donor", "different native input book")
    event_bytes = (a.data / "events.jsonl").read_bytes()
    require(book["rgb_sha256"] == RGB and book["source_sha256"] == {
        "events.jsonl": _sha(event_bytes), "questions.jsonl": sha(a.data / "questions.jsonl"), "event.png": PNG,
        "tokenizer.json": ASSETS["tokenizer.json"], "chat_template.jinja": ASSETS["chat_template.jinja"]},
        "different public content sources")
    events = [json.loads(line)["event"] for line in event_bytes.splitlines()]
    require(len(set(events)) == len(events) == 4, "different public event panel")
    modes = ("free",) if stage == "free" else ("original", "reversed")
    cells = set(itertools.product(events, ("original", "swapped"), ("current", "first"), modes))
    all_rows = book["rows"]
    require(len(all_rows) == 48 and all((row["mode"] == "free") == (i < 16)
            and row["id"] == "-".join(row[key] for key in ("event", "order", "axis", "mode"))
            for i, row in enumerate(all_rows)), "different stage order or registered row ID")
    rows = [row for row in all_rows if row["mode"] in modes]
    require(len(rows) == len({r["id"] for r in rows}) == len(cells)
            and {(r["event"], r["order"], r["axis"], r["mode"]) for r in rows} == cells,
            "different registered stage cells")
    blob = (a.data / "event.png").read_bytes()
    require(_sha(blob) == PNG, "different public PNG bytes")
    with Image.open(io.BytesIO(blob)) as src:
        image = src.convert("RGB")
    require(image.size == (192, 192) and _sha(image.tobytes()) == RGB, "different public pixel bytes")
    views = []
    for row in rows:
        member = {"event": row["event"], "target": None, "png_sha256": PNG, "pixel_sha256": RGB}
        prompt = render(processor.tokenizer, "donor", row["body"], row["id"], member=member, image=image)
        batch = cpu_prepare(processor, prompt)
        expanded = batch.input_ids[0].tolist()
        require(_sha(row["body"].encode()) == row["body_sha256"]
                and _sha(prompt.rendered.encode()) == row["rendered_sha256"] and prompt.lexical == row["lexical_ids"]
                and expanded == row["expanded_ids"] and expanded[-1] == row["last_token"]
                and len(expanded)-1 == row["last_position"] and len(expanded) + LIMIT[stage] <= 1024,
                "signed prompt, processor expansion or read position differs")
        views.append((row, prompt, batch))
    return views


def _board(expected_uuid):
    import torch
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "expected a single GB10")
    prop = torch.cuda.get_device_properties(0)
    actual = UUID(str(prop.uuid).lower().removeprefix("gpu-"))
    require(actual == UUID(expected_uuid.lower().removeprefix("gpu-")) and "gb10" in prop.name.lower()
            and (prop.major, prop.minor) == (12, 1), "different physical device")
    return {"device": "gb10", "name": prop.name, "sm": [12, 1], "uuid_sha256": _sha(str(actual).encode())}


def _free(reserve_mib):
    import torch
    free, total = torch.cuda.mem_get_info(0)
    require(free >= reserve_mib * 1024**2, f"insufficient CUDA reserve: free={free}, total={total}")
    return free


def _engine(model):
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    # Same eager single-rank configuration as the issued pilot_capture.native_session.
    # Its one-token callback drops finish_reason and cannot carry a multi-token response.
    args = AsyncEngineArgs(model=str(model), tokenizer=str(model), trust_remote_code=False, tensor_parallel_size=1,
                           dtype="bfloat16", kv_cache_dtype="bfloat16", load_format="safetensors",
                           enable_prefix_caching=False, enforce_eager=True, async_scheduling=False, max_num_seqs=1,
                           max_model_len=1024, max_num_batched_tokens=1024, kv_cache_memory_bytes=1<<30,
                           mm_processor_cache_gb=0, seed=0,
                           limit_mm_per_prompt={"image":{"count":1,"height":224,"width":224},"video":0,"audio":0},
                           worker_extension_cls="content_worker.ContentWorker")
    return AsyncLLM.from_engine_args(args)


async def _rpc(engine, action, data=None):
    values = await engine.collective_rpc("content_probe", args=(action, data or {}))
    require(len(values) == 1, "expected one physical worker")
    return values[0]


def _result(a, stage, index, row, prompt, batch, nonce, uid, response, state, stops, tokenizer):
    import torch
    from campaign_native_cache import native_values
    from pilot_inputs import CHOICES

    require(response is not None and response.request_id == uid and response.finished and len(response.outputs) == 1
            and list(response.prompt_token_ids) == row["expanded_ids"], "incomplete or foreign engine response")
    output = response.outputs[0]
    tokens = list(output.token_ids)
    require(state["nonce"] == nonce and state["kind"] == "donor" and state["choice"] is (stage == "choice")
            and tokens == state["greedy_ids"] and 1 <= len(tokens) <= LIMIT[stage]
            and all(type(t) is int and 0 <= t < 262144 for t in tokens)
            and isinstance(output.text, str), "emission differs from executing request's greedy tokens")
    reason, stop = output.finish_reason, output.stop_reason
    require(state["stop_token_ids"] == stops and not any(token in stops for token in tokens[:-1]),
            "emitted tokens after a registered stop")
    stopped = tokens[-1] in stops
    require((reason == "stop" and stopped and (stop is None or (type(stop) is int and stop == tokens[-1])))
            or (reason == "length" and not stopped and len(tokens) == LIMIT[stage] and stop is None),
            "unexplained termination")
    visible = tokens[:-1] if stopped else tokens
    require(tokenizer.decode(visible, skip_special_tokens=True, clean_up_tokenization_spaces=False) == output.text,
            "engine text differs from frozen tokenizer decoding")
    fields = state["fields"]
    fields["external_uid"] = uid
    ids, _, _, trace = native_values(prompt, fields, batch, nonce, tokens[0], uid, uid.rsplit("-",1)[0])
    require(ids[0].tolist() == row["expanded_ids"] and trace["last_token"] == row["last_token"]
            and trace["last_position"] == row["last_position"] and trace["event"] == row["event"],
            "worker consumed a different input")
    observed_ids, positions = state["step_input_ids"], state["step_positions"]
    require(all(type(x) is int for values in (observed_ids, positions) for x in values)
            and observed_ids == [trace["last_token"], *tokens[:-1]]
            and positions == list(range(trace["last_position"], trace["last_position"] + len(tokens))),
            "worker decode inputs or positions differ from the emitted sequence")
    result = {key:row[key] for key in LABELS}
    result.update(step_input_ids=observed_ids, step_positions=positions)
    result.update(body_sha256=row["body_sha256"], rendered_sha256=row["rendered_sha256"],
                  emitted_ids=tokens, text=output.text, finish_reason=reason, stop_reason=stop,
                  stop_token_id=tokens[-1] if reason == "stop" else None, physical_uid=trace["uid"],
                  external_uid=uid, nonce=nonce, trace=trace, last_position=trace["last_position"],
                  last_token=trace["last_token"], expanded_ids=ids[0].tolist(), greedy_ids=state["greedy_ids"])
    if stage == "choice":
        final = fields["final_logits"]
        require(final.shape == (1,262144) and final.dtype in (torch.float32, torch.bfloat16, torch.float16)
                and not torch.isnan(final).any().item() and not torch.isposinf(final).any().item()
                and final[0].argmax().item() == tokens[0] and torch.isfinite(final[0,list(CHOICES)]).all().item(),
                "invalid final pre-sampling vocabulary")
        raw = final.contiguous().view(torch.uint8).numpy().tobytes()
        name = f"vocab-{index:03d}.bin"
        with (a.out / name).open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        result.update(scores_ab=final[0,list(CHOICES)].float().tolist(), candidate_ids=list(CHOICES),
                      vocab_file=name, vocab_sha256=_sha(raw), vocab_dtype=str(final.dtype), vocab_shape=list(final.shape))
    return result


async def _run(a, stage, views, runtime, board, before, stops, rows, requests, tokenizer):
    import torch
    from vllm import SamplingParams

    engine = _engine(a.model)
    attached = False
    uids = set()
    emitted_count = 0
    try:
        worker = await _rpc(engine, "attach")
        attached = True
        require(worker["model_class"] == "Gemma4ForConditionalGeneration" and worker["gpu"] == board["name"]
                and worker["uuid_sha256"] == board["uuid_sha256"]
                and worker["extension_sha256"] == runtime["worker_extension_sha256"]
                and worker["pilot_worker_sha256"] == sha(a.source_kit / "channels/pilot_worker.py")
                and worker["device_capability"] == board["sm"] and worker["global_sites"] == [6,12,18,24,30]
                and any("expert" in k and "nvfp4" in v.lower() for k,v in worker["packed_methods"].items()),
                "different model or executing packed worker")
        worker_pid = worker["process_id"]
        require(type(worker_pid) is int and worker_pid > 0, "missing worker process identity")
        runtime["worker"] = worker
        free_attach = _free(a.reserve_mib)
        minimum = min(before, free_attach)
        for i, (row, prompt, batch) in enumerate(views):
            nonce = uuid4().hex
            uid = f"{a.run}-{stage}-{i:03d}-{nonce}"
            model_input = {"prompt_token_ids":prompt.lexical, "cache_salt":nonce, "multi_modal_data":{"image":prompt.image},
                           "multi_modal_uuids":{"image":nonce}}
            sampling = SamplingParams(temperature=0, n=1, max_tokens=LIMIT[stage], stop_token_ids=stops,
                                      ignore_eos=False, detokenize=True, skip_special_tokens=True,
                                      extra_args={"gemma_pilot":nonce})
            _append(requests, {"index":i,"id":row["id"],"external_uid":uid,"nonce":nonce,"max_tokens":LIMIT[stage]})
            await _rpc(engine, "arm", {"kind":"donor","nonce":nonce,"choice":stage=="choice","stop_token_ids":stops})
            response = raw = None
            try:
                try:
                    async for response in engine.generate(model_input, sampling, uid):
                        pass
                finally:
                    raw = await _rpc(engine, "take")
                state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
                result = _result(a, stage, i, row, prompt, batch, nonce, uid, response, state, stops, tokenizer)
                require(result["physical_uid"] not in uids, "repeated physical request")
                _append(rows, result)
                uids.add(result["physical_uid"])
                emitted_count += len(result["emitted_ids"])
            except BaseException:
                if raw is not None:
                    with (a.out / f"failed-{i:03d}.pt").open("xb") as stream:
                        stream.write(raw)
                raise
            minimum = min(minimum, _free(a.reserve_mib))
    finally:
        try:
            if attached:
                await _rpc(engine, "detach")
        finally:
            engine.shutdown()
    return {"row_count":len(uids), "physical_requests":len(uids), "generated_tokens":emitted_count,
            "max_new_tokens":LIMIT[stage], "stop_token_ids":stops, "temperature":0, "actual_updates":0,
            "actual_device":board, "runtime_identity":runtime, "reserve_mib":a.reserve_mib,
            "stage_pid":os.getpid(), "worker_pid":worker_pid,
            "free_before_attach_bytes":before, "free_after_attach_bytes":free_attach,
            "minimum_observed_free_bytes":minimum}


def run_stage(a, book, stage):
    """Run one owner-admitted stage, never resuming or replaying a partial directory."""
    from pilot_inputs import REV, inputs_identity
    require(stage in LIMIT and getattr(a, "stage", stage) == stage and a.run == getattr(a,"tag",a.run) == TAG and a.out == a.job / stage
            and a.reserve_mib == 12288 and a.device_class == "gb10" and sys.byteorder == "little",
            "wrong physical stage or device profile")
    paths = [str(Path(__file__).resolve().parent),str(a.source_kit / "channels")]
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    env = {"HF_HUB_OFFLINE":"1", "TRANSFORMERS_OFFLINE":"1", "VLLM_USE_V2_MODEL_RUNNER":"0",
           "PYTHONPATH":os.pathsep.join(paths)}
    with patch.dict(os.environ, env):
        import vllm
        from transformers import AutoProcessor, __version__ as hf_version
        require(vllm.__version__.split("+")[0] == "0.32.0", "wrong native engine")
        files = inputs_identity(a.model, weights=True)
        require(len(files) == 10 and files["model.safetensors.index.json"] == INDEX, "different original model files")
        processor = AutoProcessor.from_pretrained(str(a.model), local_files_only=True, trust_remote_code=False)
        views = _views(a, book, stage, processor)
        configured = json.loads((a.model / "generation_config.json").read_bytes()).get("eos_token_id", [])
        turn_end = processor.tokenizer.convert_tokens_to_ids("<turn|>")
        require(turn_end == 106, "different official turn terminator")
        stops = sorted(set(([configured] if type(configured) is int else configured) + [processor.tokenizer.eos_token_id, turn_end]))
        require(all(type(t) is int and 0 <= t < 262144 for t in stops), "invalid model EOS configuration")
        runtime = {"backend":"vllm-modelopt","revision":REV,"verified_model_files":files,"vllm":vllm.__version__,
                   "processor":type(processor).__name__,"transformers":hf_version,
                   "worker_extension_sha256":sha(Path(__file__).with_name("content_worker.py"))}
        board = _board(a.expected_uuid)
        before = _free(a.reserve_mib)
        rows_path, requests_path = a.out / "rows.jsonl", a.out / "requests.jsonl"
        with rows_path.open("x",encoding="utf-8",newline="\n") as rows, requests_path.open("x",encoding="utf-8",newline="\n") as requests:
            result = asyncio.run(_run(a, stage, views, runtime, board, before, stops, rows, requests, processor.tokenizer))
        require(result["row_count"] == len(views), "missing physical requests")
        return {**result, "rows_sha256":sha(rows_path), "requests_sha256":sha(requests_path)}
