"""Observe the first six layers of the sign-changing donor, one prefill on each backend."""
import argparse
import asyncio
import io
import json
import os
from contextlib import ExitStack
from pathlib import Path
from uuid import uuid4

import torch

from layer_probe import attention_replay, read_layers
from layer_probe_hooks import Hooks, source_id
from native_alignment import panel as original_panel, read_manifest, read_row, rows_by_case, score_logits
from native_pair_cache import save_json
from pilot_capture import cpu_prepare
from pilot_inputs import PILOT, REV, SHARDS, ASSETS, TRAIN, file_sha, ids_sha, inputs_identity, prepared, require
from pilot_worker import cpu, same, tensor_sha


PAIR = "6ca46a84e85357a071afd1c9"
KEY = "b9494ddc2aeb592443510c71"
CASES = (("donor",KEY),)
DEPTH = 6
SOURCES = ("7e2421cd63a69f0e461ad769435ab8127a83be066d9a0eacc1574630161e5de9",)
DONOR_SHA = "8fb648ea6da4b9ee4080995e5a67a5d99909291169b7d4ee6f8c683c0bbce3e9"
OLD_HF_SHA = "b429e685f9cae07bf527ac4f469f0ab342e04e207c036c57bd3505b98340cb7d"


def load_original(args):
    require(file_sha(args.train)==TRAIN and file_sha(args.pilot)==PILOT,"unregistered panel")
    plan=json.loads(args.pilot.read_bytes())
    expected=original_panel(plan,"receiver")
    m=read_manifest(args.receiver,args.receiver_sha256)
    require(m["role"]=="receiver" and m["backend"]=="vllm-modelopt" and m["status"]=="COMPLETE"
            and all(m["verified_model_files"].get(k)==v for k,v in (ASSETS|SHARDS).items()),"different original source")
    key=CASES[0]
    desc=rows_by_case(m,expected)[key]
    require(desc["sha256"]==DONOR_SHA,"different donor file")
    raw=read_row(args.receiver,desc,expected[key],"vllm-modelopt",2816)
    require(raw["row"]["target"]==0 and raw["row"]["pair"]==PAIR and raw["row"]["length"]==349,"different original member")
    origin=dict(role="receiver",manifest_sha256=args.receiver_sha256,file_sha256=DONOR_SHA,
                uid=desc["physical_uid"],file=desc["file"])
    return {"run":m["run"],"raw":raw,"origin":origin}


def panel(args, processor, old):
    chosen=[p for p in prepared(processor.tokenizer,args.train,args.pilot) if (p.kind,p.key)==CASES[0]]
    require(len(chosen)==1,"missing or duplicate registered donor")
    p=chosen[0]
    native=old["raw"]
    batch=cpu_prepare(processor,p)
    ids=batch.input_ids[0].tolist()
    r=native["row"]
    require(native["rendered"]==p.rendered and list(native["lexical_ids"])==list(p.lexical)
            and ids==native["actual"]["embed_ids"].tolist() and r["png_sha256"]==p.png_sha256
            and r["rgb_sha256"]==p.rgb_sha256 and r["target"]==p.target,"different original input")
    yield p,batch,dict(kind=p.kind,key=p.key,pair=PAIR,target=p.target,origin=old["origin"],
                       ids_sha256=ids_sha(ids),png_sha256=p.png_sha256,rgb_sha256=p.rgb_sha256)


def save_case(out, receipt, identity, fields):
    f = out / (identity["kind"]+"-"+identity["key"]+".pt")
    actual = dict(identity=identity,job=receipt["run"],backend=receipt["backend"],**fields)
    require(fields["trace"]["ids"] and fields["logits"].shape==(1,262144) and torch.isfinite(fields["logits"]).all(),
            "incomplete vocabulary")
    with f.open("xb") as stream:
        torch.save(actual,stream)
    receipt["rows"].append(dict(**identity,file=f.name,sha256=file_sha(f),physical_uid=fields["physical_uid"]))


def load_manifest(root, signature, backend):
    require(file_sha(root/"complete.json")==signature,"different input manifest")
    m=json.loads((root/"complete.json").read_bytes())
    require(m["status"]=="COMPLETE" and m["backend"]==backend and m["pilot"]==PILOT and m["train"]==TRAIN
            and m["revision"]==REV and m["sources"]==list(SOURCES) and m["pair"]==PAIR,"wrong source/backend")
    require(all(m["verified_model_files"].get(k)==v for k,v in (ASSETS|SHARDS).items()), "wrong checkpoint on capture")
    require([(r["kind"],r["key"]) for r in m["rows"]]==list(CASES)
            and len({r["physical_uid"] for r in m["rows"]})==len(CASES),"wrong or duplicated native panel")
    return m


def load_case(root, manifest, i):
    r=manifest["rows"][i]
    path=root/(r["kind"]+"-"+r["key"]+".pt")
    require(r["file"]==path.name and file_sha(path)==r["sha256"],"different capture bytes")
    data=torch.load(path,map_location="cpu",weights_only=True)
    require(data["backend"]==manifest["backend"] and data["job"]==manifest["run"]
            and data["physical_uid"]==r["physical_uid"] and data["identity"]=={k:v for k,v in r.items() if k not in
            ("file","sha256","physical_uid")} and ids_sha(data["trace"]["ids"])==r["ids_sha256"],"capture identity mismatch")
    original=data["identity"]
    require(original["pair"]==PAIR and original["target"]==0 and original["origin"]["file_sha256"]==DONOR_SHA and
            original["origin"]["manifest_sha256"]==SOURCES[0] and original["ids_sha256"]==
            "68ef974a5cb11974ddf862b657fd4dc69cec0d0a47e5a102fdf7908a2d209683" and original["png_sha256"]==
            "f22d53fa69d7fc5f53368fe5bd0ad09152cc8dc733954b284be310f797037a9e" and original["rgb_sha256"]==
            "4d4b472d61a5bbcdfcee3a9f00966051e709b7b7d65f59de649541f247694cd1","different registered donor")
    return data


async def native(args, old, receipt):
    import vllm
    from transformers import AutoProcessor
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    require(vllm.__version__.split("+")[0]=="0.32.0" and torch.cuda.device_count()==1,"requires registered V1 TP1")
    receipt["verified_model_files"]=inputs_identity(args.model,weights=True)
    processor=AutoProcessor.from_pretrained(args.model,local_files_only=True,trust_remote_code=False)
    engine=AsyncLLM.from_engine_args(AsyncEngineArgs(model=str(args.model),tokenizer=str(args.model),trust_remote_code=False,
                tensor_parallel_size=1,dtype="bfloat16",kv_cache_dtype="bfloat16",load_format="safetensors",
                enable_prefix_caching=False,enforce_eager=True,async_scheduling=False,max_num_seqs=1,max_model_len=1024,
                max_num_batched_tokens=1024,kv_cache_memory_bytes=1<<30,mm_processor_cache_gb=0,seed=0,
                limit_mm_per_prompt={"image":{"count":1,"height":224,"width":224},"video":0,"audio":0},
                worker_extension_cls="layer_probe_hooks.LayerWorker"))
    async def rpc(action,data=None):
        reply=await engine.collective_rpc("gemma_layers",args=(action,data or {}))
        require(len(reply)==1,"unexpected worker count")
        return reply[0]
    attached=False
    try:
        receipt["worker"]=await rpc("attach")
        attached=True
        for p,batch,identity in panel(args,processor,old):
            nonce=uuid4().hex
            uid=f"{args.run}-{p.kind}-{p.key}-{nonce}"
            ids=batch.input_ids[0].tolist()
            payload={"prompt_token_ids":p.lexical,"cache_salt":nonce}
            if p.image is not None:
                payload.update(multi_modal_data={"image":p.image},multi_modal_uuids={"image":nonce})
            await rpc("arm",dict(nonce=nonce,external_uid=uid,ids=ids))
            last=None
            async for last in engine.generate(payload,SamplingParams(temperature=0,max_tokens=1,detokenize=False),uid):
                pass
            require(last is not None and last.finished and last.request_id==uid and len(last.outputs)==1
                    and last.outputs[0].finish_reason in ("stop","length") and len(last.outputs[0].token_ids)==1,
                    "generation incomplete")
            fields=torch.load(io.BytesIO(await rpc("take")),map_location="cpu",weights_only=True)
            require(fields["external_uid"]==uid and fields["nonce"]==nonce and fields["trace"]["ids"]==ids,"unbound capture")
            # vLLM V1's public RequestOutput may retain the pre-expansion lexical IDs.
            public=list(last.prompt_token_ids)
            require(public==ids or public==list(p.lexical),"wrong public prompt")
            fields["public_prompt_form"]="expanded" if public==ids else "lexical"
            fields["emitted"]=int(last.outputs[0].token_ids[0])
            require(fields["sampler_argmax"]==fields["emitted"],"different emitted token or sampled UID")
            expected=old["raw"]
            require(fields.get("pixels")==expected["actual"].get("pixels") and
                    (p.image is None or torch.equal(fields["patch_positions"],expected["actual"]["patch_positions"])),
                    "different native image tensor or patch coordinates")
            fields["old_input_sha256"]=expected["actual"]["embeddings_sha256"]
            fields["old_logits_sha256"]=expected["row"]["logits_sha256"]
            fields["old_logits"]=expected["actual"]["native_logits"]
            save_case(args.out,receipt,identity,fields)
    finally:
        try:
            if attached:
                await rpc("detach")
        finally:
            engine.shutdown()


def reference(args, old, receipt):
    from transformers.models.gemma4 import modeling_gemma4
    from native_counterfactual import check_input, projected_image
    from native_expert_math import correction
    from packed_pilot import runtime
    source=load_manifest(args.native,args.native_sha256,"native")
    require(source["run"]==args.run,"different campaign")
    receipt.update(native_manifest_sha256=args.native_sha256,
                   hf_module_sha256=source_id(modeling_gemma4))
    require(receipt["hf_module_sha256"]=="a6d2bf3da6693806d91c29c8da34378565d6f1159cc2a483308228ded411ea55",
            "different training-side Gemma4 forward")
    args.cpu_fixture=False
    with runtime(args,receipt) as (net,proc,dev), torch.no_grad(), ExitStack() as stack:
        require(net.config.text_config._attn_implementation=="eager" and receipt["verified_model_files"]==source["verified_model_files"],
                "incompatible checkpoint or attention")
        receipt["correction_scales"]=stack.enter_context(correction(net,"w4a4-ste"))
        h=Hooks(net.model.language_model.layers[:DEPTH],"hf",stack)
        h.install_hf_attention(modeling_gemma4)
        for i,(p,batch,identity) in enumerate(panel(args,proc,old)):
            original=load_case(args.native,source,i)
            require(original["identity"]==identity,"different native origin/model input")
            check_input(p,batch,old["raw"])
            uid="hf-"+uuid4().hex
            h.start(batch.input_ids[0].tolist())
            audit={}
            with projected_image(net.model.embed_vision,original.get("encoded_image"),audit):
                inputs={k:t.to(device=dev,dtype=torch.bfloat16 if t.is_floating_point() else t.dtype) for k,t in batch.items()}
                result=net(**inputs,logits_to_keep=1,use_cache=False,return_dict=True)
            trace=h.take()
            require(same(trace["layers"][1]["sites"]["input"]["full"],original["trace"]["layers"][1]["sites"]["input"]["full"]),
                    "reference did not consume identical multimodal language input")
            fields=dict(physical_uid=uid,native_uid=original["physical_uid"],native_file_sha256=source["rows"][i]["sha256"],
                        trace=trace,logits=cpu(result.logits[0]),image_replacement=audit)
            save_case(args.out,receipt,identity,fields)


def compare(args):
    n=load_manifest(args.native,args.native_sha256,"native")
    h=load_manifest(args.reference,args.reference_sha256,"reference")
    require(n["run"]==h["run"] and n["verified_model_files"]==h["verified_model_files"]
            and h["native_manifest_sha256"]==args.native_sha256,"different physical/packed campaigns")
    rows=[]
    for i,key in enumerate(CASES):
        a,b=load_case(args.native,n,i),load_case(args.reference,h,i)
        require(a["identity"]==b["identity"] and b["native_uid"]==a["physical_uid"]
                and b["native_file_sha256"]==n["rows"][i]["sha256"],"wrong physical parent")
        x,y=a["trace"],b["trace"]
        require(len(x["layers"])==len(y["layers"])==DEPTH and same(x["layers"][1]["sites"]["input"]["full"],
                    y["layers"][1]["sites"]["input"]["full"]), "missing layers or different applied input")
        require(tensor_sha(a["old_logits"])==a["old_logits_sha256"],"different previous native logits")
        prior={"native_without_new_hooks_vs_current":score_logits(a["old_logits"],a["logits"],True),
               "hf_without_new_hooks_vs_current":None, "old_hf_file_sha256":OLD_HF_SHA,
               "old_hf_minus_current_category":"two-candidate marginal sign and full logits"}
        if args.prior_reference is not None:
            require(file_sha(args.prior_reference)==OLD_HF_SHA,"different original packed W4A4 result")
            old_hf=torch.load(args.prior_reference,map_location="cpu",weights_only=True)
            require(old_hf["mode"]=="w4a4-ste" and old_hf["returned_vision"] and old_hf["inputs"]==a["identity"]["origin"]
                    and old_hf["actual"]["embed_ids"].tolist()==x["ids"], "different original HF condition")
            prior["hf_without_new_hooks_vs_current"]=score_logits(old_hf["actual"]["native_logits"],b["logits"],True)
        else:
            # Independently recorded in the frozen original row for OLD_HF_SHA.
            m=b["logits"][0,[236776,236799]].float()
            new_margin=(m[0]-m[1]).item()
            prior["hf_original_row_summary"]={"margins":[-4.25,new_margin],"same_direction":new_margin<0,
                                            "full_distribution":"ORIGINAL_ARRAY_NOT_SUPPLIED"}
        raw=y["layers"][1]["attention"]["mask"]
        rows.append(dict(**a["identity"],native_uid=a["physical_uid"],hf_uid=b["physical_uid"],
                         native_input_sha256=tensor_sha(x["layers"][1]["sites"]["input"]["full"]),
                         native_repeat_input_equal=tensor_sha(x["layers"][1]["sites"]["input"]["full"])==a["old_input_sha256"],
                         native_repeat_logits_equal=tensor_sha(a["logits"])==a["old_logits_sha256"],
                         previous=prior, logits=score_logits(a["logits"],b["logits"],True),
                         **read_layers(x,y),attention_replays=[attention_replay(t,raw,s) for t,s in
                         ((x,"native"),(y,"reference"))]))
    save_json(args.out,dict(status="MEASURED",run=n["run"],native_sha256=args.native_sha256,
                            reference_sha256=args.reference_sha256,rows=rows))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_subparsers(dest="action",required=True)
    for action in ("native","reference","compare"):
        cmd=modes.add_parser(action)
        if action=="compare":
            cmd.add_argument("--out",type=Path,required=True)
        else:
            for name in ("train","pilot","out","receiver"):
                cmd.add_argument("--"+name,type=Path,required=True)
            cmd.add_argument("--receiver-sha256",required=True)
            cmd.add_argument("--model",type=Path,required=True)
            cmd.add_argument("--run",required=True)
        if action!="native":
            cmd.add_argument("--native",type=Path,required=True)
            cmd.add_argument("--native-sha256",required=True)
        if action=="compare":
            cmd.add_argument("--reference",type=Path,required=True)
            cmd.add_argument("--reference-sha256",required=True)
            cmd.add_argument("--prior-reference",type=Path,help="previous W4A4 result for an exact old/current HF distribution comparison")
        if action=="reference":
            cmd.add_argument("--decoder",type=Path,required=True)
            cmd.add_argument("--reserve-mib",type=int,default=12288)
            cmd.add_argument("--expert-cache-mib",type=int,default=512)
    args=parser.parse_args()
    torch.set_num_threads(1)
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",VLLM_USE_V2_MODEL_RUNNER="0")
    if args.action=="compare":
        return compare(args)
    require((args.receiver_sha256,)==SOURCES and args.run.strip(),"unregistered original panel")
    args.out.mkdir(parents=True,exist_ok=False)
    receipt=dict(status="STARTED",run=args.run,revision=REV,pilot=PILOT,train=TRAIN,sources=list(SOURCES),
                 pair=PAIR,backend=args.action,rows=[])
    try:
        original=load_original(args)
        require(args.run!=original["run"],"use a fresh campaign name")
        if args.action=="native":
            asyncio.run(native(args,original,receipt))
        else:
            reference(args,original,receipt)
        require(len(receipt["rows"])==1,"missing donor prefill")
    except BaseException as error:
        save_json(args.out/"failed.json",dict(receipt,status="INCOMPLETE",error=repr(error)))
        raise
    save_json(args.out/"complete.json",dict(receipt,status="COMPLETE"))


if __name__=="__main__":
    main()
