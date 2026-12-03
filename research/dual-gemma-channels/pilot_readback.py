"""Read the two complete role directories, verify every row hash and recompute the pilot candidate margins."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoProcessor

from pilot_capture import GLOBAL, cpu_prepare, select, write_json
from pilot_inputs import CHOICES, PILOT, REV, TRAIN, check_expansion, file_sha, ids_sha, prepared, require
from pilot_worker import tensor_sha


def load_role(root,role,cases,proc):
    manifest = json.loads((root/"complete.json").read_bytes())
    require(manifest["role"] == role and manifest["inputs_sha256"] == TRAIN and manifest["pilot_sha256"] == PILOT,
            "different plan or role")
    backend = manifest["backend"]
    require(backend in ("vllm-modelopt","tiny-random-hf-cpu"),"unknown backend")
    official = backend == "vllm-modelopt"
    require(manifest.get("revision",manifest.get("asset_revision")) == REV, "different revision")
    width = 2816 if official else 16
    results = {}
    for prompt,row in zip(select(cases,role),manifest["rows"],strict=True):
        require(row["key"]==prompt.key and row["kind"]==prompt.kind and row["backend"]==backend,"row order or role")
        require((row["event"],row["pair"],row["target"])==(prompt.event,prompt.pair,prompt.target),"member assignment")
        name = prompt.kind+"-"+prompt.key+".pt"
        require(row["file"]==name and file_sha(root/name)==row["sha256"],"raw result identity")
        raw = torch.load(root/name,weights_only=True,map_location="cpu")
        actual = raw["actual"]
        require(raw["row"]=={k:v for k,v in row.items() if k not in ("file","sha256")}
                and raw["rendered"]==prompt.rendered and raw["lexical_ids"]==prompt.lexical,"raw row mismatch")
        batch = cpu_prepare(proc,prompt)
        ids=actual["embed_ids"].tolist()
        loc=check_expansion(prompt,ids)
        n=len(ids)
        require(batch.input_ids[0].tolist()==ids and row["expanded_ids_sha256"]==ids_sha(ids)
                and row["image_rows"]==loc and row["last_index"]==row["last_position"]==n-1
                and torch.equal(actual["position_ids"],torch.arange(n)),"readback layout")
        require(actual["batch"]["bounds"]==[0,n] and actual["batch"]["computed"]==0
                and actual["batch"]["uid"]==row["physical_uid"],"physical request")
        if official:
            require(row["nonce"] in actual["external_uid"] and actual["external_uid"].startswith(manifest["run"]+"-"),
                    "run request does not match")
        if loc:
            pixels=batch.pixel_values.reshape(-1,batch.pixel_values.shape[-1])
            dtype=getattr(torch,actual["pixels"]["dtype"].split(".")[-1])
            require(tensor_sha(pixels.to(dtype))==actual["pixels"]["sha256"] and
                    torch.equal(batch.image_position_ids.reshape(-1,2),actual["patch_positions"]),"image origin")
        for layer in (24,30):
            h=actual[f"layer_{layer}"]
            require(h.shape==((n if role=="source" else 1),width) and h.dtype==torch.bfloat16,"hidden boundary")
        if role=="source":
            for layer in GLOBAL:
                require(actual[f"raw_kv_{layer}"].shape[0]==n,"source KV positions")
        logits=actual["native_logits"]
        require(logits.shape==(1,262144) and tensor_sha(logits)==row["logits_sha256"],"raw vocabulary")
        margins=None
        if prompt.kind in ("question","donor"):
            a,b=logits[0,list(CHOICES)].float().tolist()
            require(row["candidate_logits"]==[a,b] and row["candidate_ids"]==list(CHOICES),"candidate column")
            margins=[a-b,b-a]
        key=(prompt.kind,prompt.key)
        require(key not in results,"duplicate role/key")
        results[key]={"identity":row["sha256"],"uid":row["physical_uid"],"last":n-1,"image":len(loc),
                      "margin_by_target":margins}
    require(len({x["uid"] for x in results.values()})==len(results),"reused physical request UID")
    return manifest,results


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","train","pilot","source","receiver","out"):
        ap.add_argument("--"+name,type=Path,required=True)
    args=ap.parse_args()
    proc=AutoProcessor.from_pretrained(str(args.assets),local_files_only=True,trust_remote_code=False)
    cases=prepared(proc.tokenizer,args.train,args.pilot)
    src,source=load_role(args.source,"source",cases,proc)
    rx,receiver=load_role(args.receiver,"receiver",cases,proc)
    require(src["backend"]==rx["backend"] and src.get("run")==rx.get("run"),"different runs")
    if src["backend"]=="vllm-modelopt":
        require(src["verified_model_files"]==rx["verified_model_files"],"different target weights")
    scores=[]
    for row in [p for p in cases if p.kind=="donor"]:
        blind=receiver["question",row.pair]
        donor=receiver["donor",row.key]
        scores.append({"pair":row.pair,"event":row.event,"target":row.target,
                       "source_last":source["right",row.key]["last"],"donor_last":donor["last"],
                       "question_last":blind["last"],"donor_margin":donor["margin_by_target"][row.target],
                       "question_margin":blind["margin_by_target"][row.target]})
    result={"backend":src["backend"],"role_forwards":{"source":len(source),"receiver":len(receiver)},
            "paired_rows":scores,"images":sum(bool(r["image"]) for r in [*source.values(),*receiver.values()]),
            "source_manifest":file_sha(args.source/"complete.json"),
            "receiver_manifest":file_sha(args.receiver/"complete.json")}
    write_json(args.out,result)
    print(json.dumps({k:v for k,v in result.items() if k!="paired_rows"}))


if __name__ == "__main__":
    main()
