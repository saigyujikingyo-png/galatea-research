"""Capture the same pinned Gemma checkpoint on one independent rank per role."""
import argparse
import asyncio
import io
import json
import os
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

import torch
from pilot_inputs import (CHOICES, PILOT, REV, TRAIN, check_expansion, file_sha,
                          ids_sha, inputs_identity, prepared, require)
from pilot_worker import tensor_sha

GLOBAL = (6,12,18,24,30)


def select(rows,role):
    chosen = [r for r in rows if (r.kind == "right") == (role == "source")]
    expected = {"right":12} if role == "source" else {"question":6,"anchor":4,"donor":12}
    require(dict(Counter(r.kind for r in chosen)) == expected, "pilot coverage")
    return chosen


def cpu_prepare(proc, prompt):
    image = [prompt.image] if prompt.image is not None else None
    batch = proc(text=prompt.rendered,images=image,add_special_tokens=False,return_tensors="pt")
    ids = batch["input_ids"][0].tolist()
    locations = check_expansion(prompt,ids)
    require(torch.all(batch.attention_mask == 1).item(), "expected an unpadded, single-example prefill")
    require((batch.mm_token_type_ids[0] == 1).nonzero().flatten().tolist() == locations,
            "actual processor modality membership")
    if prompt.kind in ("donor","question"):
        for label, choice in zip(("A","B"),CHOICES):
            appended = proc(text=prompt.rendered+label,images=image,return_tensors="pt",add_special_tokens=False)
            require(appended.input_ids[0].tolist() == ids+[choice], "physical contextual choice changed")
    return batch


def describe_row(prompt, backend, fields, batch, nonce, emitted=None, *, width=2816, native_file_sha256=None):
    ids = fields["embed_ids"].tolist()
    require(ids == batch["input_ids"][0].tolist(), "engine and official processor input IDs differ")
    loc = check_expansion(prompt,ids)
    pos = fields["position_ids"]
    n = len(ids)
    require(torch.equal(pos,torch.arange(n)) and fields["batch"]["bounds"] == [0,n]
            and fields["batch"]["computed"] == 0, "physical layout")
    for layer in (24,30):
        require(torch.equal(fields[f"positions_{layer}"],pos), "layer positions differ")
        x = fields[f"layer_{layer}"]
        require(x.shape == ((n if prompt.kind == "right" else 1),width) and x.dtype == torch.bfloat16
                and torch.isfinite(x).all().item(), "hidden-state shape, dtype or nonfinite output")
    if prompt.kind == "right":
        for layer in GLOBAL:
            k = fields[f"raw_kv_{layer}"]
            require(k.ndim == 2 and k.shape[0] == n and k.dtype == torch.bfloat16 and torch.isfinite(k).all().item(),
                    "raw shared projection")
    if loc:
        dtype_name = fields["pixels"]["dtype"]
        pixel_dtype = {"torch.float32":torch.float32,"torch.bfloat16":torch.bfloat16,"torch.float16":torch.float16}[dtype_name]
        pixels = batch["pixel_values"].reshape(-1,batch["pixel_values"].shape[-1]).to(pixel_dtype)
        patches = batch["image_position_ids"].reshape(-1,2)
        require(fields["pixels"]["shape"] == list(pixels.shape) and fields["pixels"]["sha256"] == tensor_sha(pixels),
                "actual vision pixels differ from the corresponding registered image")
        require(torch.equal(fields["patch_positions"],patches), "actual image patch positions differ")
        require(fields["encoded_image"].shape == (len(loc),width), "number of physical vision features")
    else:
        require(not any(k in fields for k in ("pixels","encoded_image","patch_positions")), "image reached a blind prompt")
    logits = fields["native_logits"]
    require(logits.shape == (1,262144) and torch.isfinite(logits).all().item(),"pre-sampling full logits")
    if emitted is not None:
        require(fields["sampler_argmax"] == emitted,"returned token differs from the sampled logits row")
    idx = n-1
    row = dict(backend=backend, nonce=nonce, kind=prompt.kind, pair=prompt.pair, event=prompt.event,
               key=prompt.key, target=prompt.target, png_sha256=prompt.png_sha256, rgb_sha256=prompt.rgb_sha256,
               lexical_ids_sha256=ids_sha(prompt.lexical), expanded_ids_sha256=ids_sha(ids),
               lexical_count=len(prompt.lexical), length=n, image_rows=loc, last_index=idx,
               last_position=int(pos[idx]), last_token=ids[idx], physical_uid=fields["batch"]["uid"],
               tensor_shapes={k:list(v.shape) for k,v in fields.items() if isinstance(v,torch.Tensor)},
               logits_dtype=str(logits.dtype), logits_sha256=tensor_sha(logits), emitted=emitted)
    if prompt.kind in ("donor","question"):
        row["candidate_ids"] = list(CHOICES)
        row["candidate_logits"] = logits[0,list(CHOICES)].float().tolist()
    if native_file_sha256 is not None:
        row["native_file_sha256"] = native_file_sha256
    return row


def save_row(out, prompt, backend, fields, batch, nonce, emitted=None, *, width=2816, native_file_sha256=None):
    row = describe_row(prompt, backend, fields, batch, nonce, emitted, width=width, native_file_sha256=native_file_sha256)
    name = prompt.kind+"-"+prompt.key+".pt"
    with (out/name).open("xb") as f:
        torch.save({"row":row,"rendered":prompt.rendered,"lexical_ids":prompt.lexical,
                    "actual":fields},f)
    return {**row,"file":name,"sha256":file_sha(out/name)}


def write_json(path,doc):
    with path.open("x",encoding="utf-8") as f:
        json.dump(doc,f,ensure_ascii=False,indent=2)
        f.write("\n")


@asynccontextmanager
async def native_session(args, manifest):
    """Own one sealed V1 Gemma engine. Each callback sees only the live, nonce-matched prefill it issued."""
    import vllm
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    require(vllm.__version__.split("+")[0] == "0.32.0", "this native adapter supports vLLM 0.32.0")
    require(torch.cuda.device_count() == 1, "select exactly one visible GPU for this role")
    args0 = AsyncEngineArgs(model=str(args.model),tokenizer=str(args.model),trust_remote_code=False,
            tensor_parallel_size=1,dtype="bfloat16",kv_cache_dtype="bfloat16",load_format="safetensors",
            enable_prefix_caching=False,enforce_eager=True,
            async_scheduling=False,max_num_seqs=1,max_model_len=1024,max_num_batched_tokens=1024,
            kv_cache_memory_bytes=1<<30,mm_processor_cache_gb=0,seed=0,
            limit_mm_per_prompt={"image":{"count":1,"height":224,"width":224},"video":0,"audio":0},
            worker_extension_cls="pilot_worker.PilotWorker")
    manifest["engine_version"] = vllm.__version__
    manifest["stage"] = "native_engine_load"
    engine = AsyncLLM.from_engine_args(args0)
    async def rpc(action,data=None):
        result = await engine.collective_rpc("gemma_pilot",args=(action,data or {}))
        require(len(result) == 1,"expected one physical worker")
        return result[0]
    attached = False
    try:
        manifest["stage"] = "native_worker_attach"
        manifest["worker"] = await rpc("attach")
        attached = True
        manifest["stage"] = "native_prefills"
        async def capture(proc, prompt, uid_prefix, consume):
            nonce = uuid4().hex
            uid = f"{uid_prefix}-{nonce}"
            batch = cpu_prepare(proc,prompt)
            require(batch.input_ids.shape[-1]+1 <= 1024,"pilot exceeds the registered context")
            model_input = {"prompt_token_ids":prompt.lexical,"cache_salt":nonce}
            if prompt.image is not None:
                model_input.update(multi_modal_data={"image":prompt.image},
                                   multi_modal_uuids={"image":nonce})
            sampling = SamplingParams(temperature=0,max_tokens=1,detokenize=False,
                                      extra_args={"gemma_pilot":nonce})
            response, raw = None, None
            manifest["active_request"] = {"run":args.run,"external_uid":uid,"nonce":nonce,"kind":prompt.kind,
                                          "key":prompt.key,"lexical_ids_sha256":ids_sha(prompt.lexical)}
            try:
                await rpc("arm",{"kind":prompt.kind,"nonce":nonce})
                try:
                    async for response in engine.generate(model_input,sampling,uid):
                        pass
                finally:
                    raw = await rpc("take")
                require(response and response.finished and response.request_id == uid and len(response.outputs) == 1,
                        "incomplete or wrong response")
                tokens = list(response.outputs[0].token_ids)
                require(len(tokens) == 1 and response.outputs[0].finish_reason in ("stop","length"),"incomplete sampled token")
                state = torch.load(io.BytesIO(raw),map_location="cpu",weights_only=True)
                require(state["nonce"] == nonce and state["kind"] == prompt.kind
                        and list(response.prompt_token_ids) == state["fields"]["embed_ids"].tolist(), "request attribution")
                state["fields"]["external_uid"] = uid
                result = consume(state["fields"], batch, nonce, tokens[0], uid)
            except BaseException:
                if raw is not None:
                    with (args.out / f"failed-{prompt.kind}-{prompt.key}.pt").open("xb") as f:
                        f.write(raw)
                raise
            del manifest["active_request"]
            return result
        yield capture
    finally:
        try:
            if attached:
                await rpc("detach")
        finally:
            engine.shutdown()


async def run_native(args, proc, rows, manifest):
    async with native_session(args, manifest) as capture:
        for prompt in rows:
            def save(fields, batch, nonce, emitted, _uid):
                return save_row(args.out, prompt, "vllm-modelopt", fields, batch, nonce, emitted)
            row = await capture(proc, prompt, f"{args.run}-{args.role}-{prompt.kind}-{prompt.key}", save)
            manifest["rows"].append(row)
            print(prompt.kind,prompt.key,row["last_position"],flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model",type=Path,required=True)
    ap.add_argument("--train",type=Path,required=True)
    ap.add_argument("--pilot",type=Path,required=True)
    ap.add_argument("--role",choices=("source","receiver"),required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--run",required=True,help="Same new campaign ID on both role hosts")
    args = ap.parse_args()
    require(args.run.strip() and len(args.run) <= 128, "invalid run ID")
    args.model = args.model.resolve()
    args.out.mkdir(parents=True,exist_ok=False)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    manifest = {"revision":REV, "inputs_sha256":TRAIN,"pilot_sha256":PILOT,"role":args.role,
                "backend":"vllm-modelopt","run":args.run,"stage":"verify_local_source","rows":[]}
    try:
        from transformers import AutoProcessor
        manifest["verified_model_files"] = inputs_identity(args.model,weights=True)
        proc = AutoProcessor.from_pretrained(str(args.model),local_files_only=True,trust_remote_code=False)
        rows = select(prepared(proc.tokenizer,args.train,args.pilot),args.role)
        manifest["stage"] = "native_runtime_check"
        asyncio.run(run_native(args,proc,rows,manifest))
    except BaseException as exc:
        status = "NATIVE_FORWARD_INCOMPLETE" if manifest["stage"] == "native_prefills" else "NATIVE_NOT_READY"
        write_json(args.out/"failed.json",{**manifest,"status":status,"error":repr(exc)})
        raise
    write_json(args.out/"complete.json",{**manifest,"stage":"returned","status":"COMPLETE"})


if __name__ == "__main__":
    main()
