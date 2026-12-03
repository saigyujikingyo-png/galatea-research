"""Read a pinned first TAR from the Spark native refill ticket, including partial returns."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace

import torch

from native_gate import c0_row
from trace_plan import check_result, plan

BOOK = "d8fd3ce7002381de496333ddb8f39bf78258f52aa7e009ca54a227836278a995"
METHOD = "native-triton-bf16-same-position-v1"


def need(check, reason):
    if not check:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def vocab(a, b):
    out = {}
    for k in ("native_logits","sampler_logits"):
        x, y = a[k].reshape(-1), b[k].reshape(-1)
        need(x.numel()==y.numel()==262144, "missing complete vocabulary")
        try:
            row = c0_row(x,y,a["argmax"],b["argmax"])
        except ValueError as exc:
            row = {"passed":False,"error":str(exc)}
        out[k] = {**row,"bit_equal":x.dtype==y.dtype and torch.equal(x.view(torch.uint8), y.view(torch.uint8))}
    out["emitted"] = [a["argmax"],b["argmax"]]
    return out


def read(raw, expected, book, tag):
    need(sha(book)==BOOK,"different ordered question book")
    with raw.open("rb") as f:
        need(hashlib.file_digest(f,"sha256").hexdigest()==expected,"different first TAR")
    rows = plan(json.loads(book))
    with tarfile.open(raw) as tar:
        names = set(tar.getnames())
        need(len(names)==len(tar.getmembers()),"duplicate return member")
        def get(name):
            info=tar.getmember(name)
            need(info.isfile(),"expected original file")
            return tar.extractfile(info).read()
        lease=json.loads(get("lease.json"))
        need(lease["ticket"]==tag,"wrong physical ticket")
        if "wave/receipts.jsonl" not in names:
            return {"tar_sha256":expected,"ticket":tag,"wave_evidence":"absent","scientific_comparisons":{}}
        lines=[json.loads(line) for line in get("wave/receipts.jsonl").splitlines()]
        status=json.loads(get("wave/wave-status.json")) if "wave/wave-status.json" in names else None
        intents=[x for x in lines if "request" in x]
        returns=[x for x in lines if "returned" in x]
        need(len(intents)<=8 and len(returns)<=len(intents),"invalid request denominator")
        if status is not None:
            need((status["intents"],status["returned"])==(len(intents),len(returns)),"different wave denominator")
        arm_meta=next((x["model"] for x in lines if "model" in x),None)
        if not returns:
            return {"tar_sha256":expected,"ticket":tag,"intents":len(intents),"returns":0,"wave_status":status,"scientific_comparisons":{}}
        need(arm_meta is not None and arm_meta.get("refill_method")==METHOD
             and arm_meta["moe_backend"]=="VLLM_CUTLASS" and arm_meta["actual_expert_layers"]==30,
             "missing actual native refill attachment and expert identity")
        need(len(set(x["uid"] for x in intents))==len(intents)
             and len(set(x["nonce"] for x in intents))==len(intents),"reused request identity")
        for i, intent in enumerate(intents):
            need(all(intent[k]==rows[i][k] for k in ("index","arm","source_id","row_id","event")),"wrong ordered intent")
        seen=[]
        for i,rec in enumerate(returns):
            row=rows[i]
            intent=intents[i]
            need(rec["returned"]==intent["request"] and all(rec[k]==intent[k] for k in ("uid","nonce","arm","row_id","index")),
                 "return differs from intent")
            data=get("wave/"+rec["returned"]+".pt")
            need(sha(data)==rec["sha256"],"wrong original tensor bytes")
            record=torch.load(io.BytesIO(data),map_location="cpu",weights_only=True)
            need(record["uid"]==rec["worker_uid"],"different worker UID")
            receipt_reply=SimpleNamespace(finished=True,request_id=intent["uid"],outputs=[SimpleNamespace(token_ids=[rec["argmax"]])])
            check_result(record,row,rec["nonce"],rec["uid"],receipt_reply)
            seen.append(record)
        report={"tar_sha256":expected,"ticket":tag,"intents":len(intents),"returns":len(returns),
                "wave_status":status,"emitted":[r["argmax"] for r in seen],"scientific_comparisons":{}}
        ordinary=seen[:6]
        report["cold_vs_warm"]=[vocab(ordinary[0],b) for b in ordinary[1:]]
        report["within_warm"]=[vocab(a,b) for i,a in enumerate(ordinary[1:]) for b in ordinary[i+2:]]
        for i,r in enumerate(seen[6:],6):
            name=rows[i]["arm"]
            report["scientific_comparisons"][name]=[vocab(a,r) for a in ordinary]
            if name!="trace_self":
                continue
            t=r["trace"]; w=t.get("native_refill")
            need(w is not None and w["method"]==METHOD and w["dtype"]=="torch.bfloat16"
                 and w["source_sha256"]==arm_meta["attention_source_sha256"]
                 and (w["worker_uid"],w["client_uid"],w["nonce"])==(r["uid"],intents[i]["uid"],intents[i]["nonce"]),
                 "same-UID, same-implementation CUDA evidence missing")
            need(w["calls"]==["do_kv_cache_update","forward"]*2 and all(w[k] is True for k in (
                "same_stream","independent_cache","original_cache_restored","same_slot_map","same_attention_metadata")),
                "missing isolated same-source native calls")
            stages=t["stages"]; native=w["native_o"]; shadow=w["refilled_o"]
            need(native==stages["native_attention"] and w["handed_to_o"]==stages["o_input"]==stages["hook_return"],
                 "producer or true O consumer differs")
            n=len(rows[i]["ids"]); end=rows[i]["end"]; width=4096
            need(native["shape"]==shadow["shape"]==[n,width] and len(shadow["sha256"])==n
                 and w["event_span"]==[rows[i]["start"],end] and w["local_suffix"]==[end,n],"wrong full position denominator")
            need(w["handed_to_o"]["sha256"]==native["sha256"][:end]+shadow["sha256"][end:],"different delivered suffix")
            unequal=[z for z,(a,b) in enumerate(zip(native["sha256"],shadow["sha256"],strict=True)) if a!=b]
            need(unequal==w["o_unequal_rows"] and w["o_elements"]==n*width and
                 (len(unequal)<=w["o_unequal"]<=width*len(unequal)),"different output comparison")
            need(w["cache_elements"]==n*8*512 and 0<=w["cache_unequal"]<=w["cache_elements"]
                 and ((w["cache_selected_sha256"][0]==w["cache_selected_sha256"][1])==(w["cache_unequal"]==0)),
                 "different actual selected cache comparison")
            report["native_refill"]={k:v for k,v in w.items() if k not in ("native_o","refilled_o","handed_to_o")}
            report["native_refill"]["proof_member"]="wave/"+returns[i]["returned"]+".pt"
        return report


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--tar",type=Path,required=True)
    parser.add_argument("--tar-sha256",required=True)
    parser.add_argument("--ticket",required=True)
    parser.add_argument("--book",type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(read(args.tar,args.tar_sha256,args.book.read_bytes(),args.ticket),
                     ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False))
