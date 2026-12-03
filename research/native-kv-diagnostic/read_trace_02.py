"""CPU readback of the second diagnostic's once-only archives, including partial prefixes."""
import argparse
from contextlib import ExitStack
from collections import Counter
import hashlib
import io
import itertools
import json
import math
from pathlib import Path, PurePosixPath
import tarfile

import numpy as np
import torch
from trace_first_block import STAGES
from trace_plan import plan, SHAPES


# Sources are the actual complete tensors entering each observed operator or composite.
# An opaque expert kernel only exposes its declared inputs and its total output.
DEPS={
    "input_norm":("block_input",),"qkv_projection":("input_norm",),
    "query":("qkv_projection",),"key":("qkv_projection",),"value":("qkv_projection",),
    "native_attention":("query","key","value"),"o_projection":("o_input",),
    "post_attention_norm":("o_projection",),"attention_residual":("post_attention_norm","block_input"),
    "shared_input":("attention_residual",),"shared_mlp":("shared_input",),
    "shared_normalized":("shared_mlp",),"expert_input":("attention_residual",),
    "router_logits":("router_input",),"expert_output":("experts_consume","experts_consume_logits"),
    "expert_normalized":("expert_output",),"branches_merged":("expert_normalized","shared_normalized"),
    "post_ff_norm":("branches_merged",),
}
LIMITS={"rms":1/64,"p99_abs":1/16,"max_abs":1/4,"ab_margin":1/8}
sha=lambda data:hashlib.sha256(data).hexdigest()


def tables(a,b,field):
    u=a[field].detach().reshape(-1).float().numpy()
    v=b[field].detach().reshape(-1).float().numpy()
    assert len(u)==len(v)==262144
    finite=np.isfinite(u)
    if not (np.array_equal(finite,np.isfinite(v)) and not any(x.any() for x in (np.isnan(u),np.isnan(v),np.isposinf(u),np.isposinf(v))) and finite[[236776,236799]].all()):
        return {"passed":False,"mask_error":True}
    d=u[finite].astype(np.float64)-v[finite].astype(np.float64)
    absolute=np.abs(d)
    k=math.ceil(0.99*len(d))-1
    dm=(float(u[236776])-float(u[236799]))-(float(v[236776])-float(v[236799]))
    metrics={"rms":float(np.sqrt(np.mean(d*d))),"p99_abs":float(np.partition(absolute,k)[k]),
             "max_abs":float(absolute.max()),"ab_margin":abs(dm)}
    same=a["argmax"]==b["argmax"]
    return {"finite":int(np.count_nonzero(finite)),"same_emission":same,"metrics":metrics,
            "passed":same and all(val<=LIMITS[key] for key,val in metrics.items())}


def pair(a,b):
    aa,bb=(x["trace"]["stages"] for x in (a,b))
    changed={}
    for name in STAGES:
        ca,cb=aa[name],bb[name]
        assert ca["dtype"]==cb["dtype"] and ca["shape"]==cb["shape"]
        pos=[p for p,(u,v) in enumerate(zip(ca["sha256"],cb["sha256"],strict=True)) if u!=v]
        if pos: changed[name]=pos
    fixed_inputs=[s for s,parents in DEPS.items() if s in changed and all(p not in changed for p in parents)]
    ra,rb=(x["trace"]["observed_routing_selection"] for x in (a,b))
    route=None
    if ra is not None and rb is not None:
        route={f:[i for i,(u,v) in enumerate(zip(ra[f]["sha256"],rb[f]["sha256"],strict=True)) if u!=v]
               for f in ("ids","weights")}
    return {"indices":[a["index"],b["index"]],"first_observed":next(iter(changed),None),
            "changed_positions":changed,"boundaries_with_same_observed_inputs":fixed_inputs,
            "observed_route_changes":route,"emitted":[a["argmax"],b["argmax"]],
            **{k:tables(a,b,k) for k in ("native_logits","sampler_logits")}}


def run(read,names,device):
    book=json.loads((device/"wave-inputs.json").read_bytes());rows=plan(book)
    status=json.loads(read("wave-status.json"));ledger=[json.loads(x) for x in read("receipts.jsonl").splitlines()]
    requests=[x for x in ledger if "request" in x];ret=[x for x in ledger if "returned" in x]
    assert status["intents"]==len(requests)<=8 and status["returned"]==len(ret)<=len(requests)
    assert len({r["nonce"] for r in requests})==len({r["uid"] for r in requests})==len(requests)
    archive=[]
    for i,req in enumerate(requests):
        row=rows[i]
        assert all(req[k]==row[k] for k in ("index","source_id","row_id","event","arm"))
        assert req["request"]==row["arm"]+"-"+row["row_id"]
        if i>=len(ret): continue
        receipt=ret[i];name=receipt["returned"];assert name==req["request"]
        assert all(req[k]==receipt[k] for k in ("index","arm","row_id","source_id","uid","nonce","event"))
        raw=read(name+".pt");assert sha(raw)==receipt["sha256"]
        result=torch.load(io.BytesIO(raw),weights_only=True,map_location="cpu")
        assert result["uid"]==receipt["worker_uid"] and result["argmax"]==receipt["argmax"]
        assert all(result[k]==req[k] for k in ("index","arm","row_id","source_id","nonce","event"))
        assert result["uid"]==req["uid"] or result["uid"].startswith(req["uid"]+"-")
        n=len(row["ids"])
        assert result["last_position"]==n-1 and result["ids_sha256"]==sha(np.asarray(row["ids"],dtype="<i8").tobytes())
        assert result["embeddings_sha256"]=="ee18936a8687cd09c5467eef1860b3dd94513db15ef416eefd1bee4772379160"
        assert all(result[k].numel()==262144 for k in ("native_logits","sampler_logits"))
        assert int(result["sampler_logits"].reshape(-1).argmax())==receipt["argmax"]
        trace=result["trace"];stages=trace["stages"]
        assert set(stages)==set(STAGES)
        for st,entry in stages.items():
            assert entry["shape"]==[n,SHAPES.get(st,2816)] and len(entry["sha256"])==n
            assert entry["dtype"] in {"torch.bfloat16","torch.float32"}
            assert all(len(bytes.fromhex(h))==32 for h in entry["sha256"])
        def diff(left,right):
            return [i for i,(x,y) in enumerate(zip(stages[left]["sha256"],stages[right]["sha256"],strict=True)) if x!=y]
        leaves={}
        for prod,cons in (("hook_return","o_input"),("block_output","next_block_input"),("expert_input","experts_consume"),
                          ("router_logits","experts_consume_logits"),("attention_residual","router_input")):
            if stages[prod]!=stages[cons]:leaves[cons]=diff(prod,cons)
        altered=diff("native_attention","hook_return")
        valid=altered==[n-1] if i==7 else all(x>=row["end"] for x in altered) if i==6 else not altered
        assert leaves==trace["downstream_mismatches"] and altered==trace["modified_positions"]
        assert valid is trace["intervention_ok"] and (valid and not leaves) is trace["downstream_checked"]
        archive.append(result)
    passed=sum(r["trace"]["downstream_checked"] for r in archive)
    assert all(x["trace"]["downstream_checked"] for x in archive[:passed])
    assert ("ordinary.json" in names)==(passed>=6)
    assert ("trace_self.json" in names)==(passed>=7) and ("trace_marker.json" in names)==(passed>=8)
    failure=None
    if status["outcome"]=="numerical_stop":
        assert len(archive)==passed+1
        failure=json.loads(read("downstream-failure.json"))
        assert failure["index"]==passed and failure["mismatches"]==archive[-1]["trace"]["downstream_mismatches"]
    by_group={}
    for group,index_pairs in [("cold_warm",[(0,j) for j in range(1,min(passed,6))]),
                              ("warm_warm",list(itertools.combinations(range(1,min(passed,6)),2)))]:
        comparisons=[pair(archive[a],archive[b]) for a,b in index_pairs]
        by_group[group]={"pairs":comparisons,"first_counts":dict(Counter((c["first_observed"] or "identical") for c in comparisons)),
                         "two_vocabulary_passes":sum(all(c[k]["passed"] for k in ("native_logits","sampler_logits")) for c in comparisons)}
    if passed>=6:
        reported=json.loads(read("ordinary.json"))
        for group,key in [("cold_warm","cold_against_warm"),("warm_warm","within_warm")]:
            for c,r in zip(by_group[group]["pairs"],reported[key],strict=True):
                assert c["first_observed"]==r["first_observed"] and c["changed_positions"]==r["changed_positions"]
                assert c["observed_route_changes"]==r["observed_route_changes"]
                for name in ("native_logits","sampler_logits"):
                    left,right=c[name],r[name];assert left["passed"]==right["passed"]
                    if "metrics" in left:
                        assert left["finite"]==right["finite"] and left["same_emission"]==right["same_emission"]
                        assert all(np.isclose(left["metrics"][k],v,rtol=3e-6,atol=1e-7) for k,v in right["metrics"].items())
    interventions=[{"index":r["index"],"arm":r["arm"],"changed":r["trace"]["modified_positions"],
                    "verified":r["trace"]["downstream_checked"],"mismatches":r["trace"]["downstream_mismatches"]}
                   for r in archive if r["index"]>=6]
    return {"status":status,"passed_consumer_rows":passed,"partial_failure":failure,
            "uid_count":len({r["uid"] for r in archive}), "source_hashes":sorted({r["ids_sha256"] for r in archive}),
            "embedding_hashes":sorted({r["embeddings_sha256"] for r in archive}),
            "support_positions":sorted({r["last_position"]+1 for r in archive}),
            "ordinary":by_group,"interventions":interventions,
            "last_receipt":ret[-1] if ret else None}


def main(args):
    with ExitStack() as stack:
        path=args.path
        if path.is_dir():
            read=lambda n:(path/n).read_bytes()
            names={p.name for p in path.iterdir() if p.is_file()}
            kind="CPU fixture directory"
            rawsha=None
        else:
            with path.open("rb") as f: rawsha=hashlib.file_digest(f,"sha256").hexdigest()
            if not args.sha256 or rawsha!=args.sha256: raise ValueError("expected owner TAR SHA-256")
            tar=stack.enter_context(tarfile.open(path,"r:*"))
            files={}
            for member in tar:
                if not member.isfile():continue
                rel=PurePosixPath(member.name)
                if rel.is_absolute() or ".." in rel.parts or str(rel) in files:raise ValueError("ambiguous archive path")
                files[str(rel)]=member
            wave,=[PurePosixPath(k).parent for k in files if k.endswith("/wave-status.json")]
            names={PurePosixPath(k).name for k in files if PurePosixPath(k).parent==wave}
            read=lambda n:tar.extractfile(files[str(wave/n)]).read()
            kind="owner raw TAR"
        result=run(read,names,args.device)
        result.update(input_kind=kind,original_tar_sha256=rawsha)
        with args.out.open("x") as f:json.dump(result,f,ensure_ascii=False,sort_keys=True,allow_nan=False);f.write("\n")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--device",type=Path,required=True);p.add_argument("--path",type=Path,required=True)
    p.add_argument("--sha256");p.add_argument("--out",type=Path,required=True);main(p.parse_args())
