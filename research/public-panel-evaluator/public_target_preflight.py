"""Engineering readout on exactly the 12 public fit pairs of the original physical two-step shadow."""
import argparse
import hashlib
import platform
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from panel_eval import anchor_kl
from target_readout import O300, digest, require, signed_json, tensor_hash
from target_runtime import config, training_environment
from verify_public_shadow import CHECKPOINTS, RIGHTS, SHADOW


def write_exclusive(path, record):
    with path.open("x",encoding="utf-8") as f:
        json.dump(record,f,ensure_ascii=True,allow_nan=False,sort_keys=True)
        f.write("\n")


def rows(a, runtime, base, parent, step, cold, store, keys, anchors, batches, root):
    from campaign_eval import run_read
    from campaign_slots import Grant, SlotExchange
    from campaign_score import check_use
    from bridge_fit import smoke_panel
    from paired_train import EncodedCache, encode_pair
    from pilot_inputs import CHOICES
    from uuid import uuid4

    manifest={}
    saved={}
    observations={}

    def capture(q, kind, member, event, wire, condition):
        uid=f"{a.run}/{kind}/{q.get('pair',q.get('anchor'))}/{member}/{condition}/{uuid4().hex}"
        logits,ph,use=run_read(SimpleNamespace(arm="B"),ctx.adapter,ctx.view,ctx.device,exchange,grant,q,uid,event,wire,condition)
        check_use({"uid":uid,"physical":ph,"use":use},wire,event,uid,"B",condition,q,a.run,parent["sender_sha256"])
        require(logits.shape==(262144,) and torch.isfinite(logits).all().item(),"incomplete original full vocabulary")
        key=(kind,q.get("pair",q.get("anchor")),member,condition)
        value={"uid":uid,"event":event,"boundary":q["boundary"],"input_ids_sha256":tensor_hash(q["ids"]),
               "full_logits_sha256":tensor_hash(logits),"physical":ph,"use":use}
        require(key not in saved,"duplicate physical read")
        saved[key]=value
        return logits

    def save(name, arrays):
        path=root/(name+".pt")
        with path.open("xb") as f:
            torch.save(arrays,f)
        with path.open("rb") as f:
            manifest[name]=hashlib.file_digest(f,"sha256").hexdigest()

    # One actual model loan and a single candidate. Real raw arrays are saved only for the open fit panel.
    with runtime as ctx, torch.no_grad():
        require(ctx.board==parent["binding"]["board"] and ctx.runtime==parent["binding"]["runtime"],
                "different original receiver execution")
        ctx.rights=store
        raw_cold=smoke_panel("B",ctx.adapter,ctx.view,EncodedCache(ctx.cache,store,step,"witness"),batches[1],ctx.device)
        def fingerprint(value):
            if isinstance(value,torch.Tensor):
                return {"shape":list(value.shape),"dtype":str(value.dtype),"sha256":tensor_hash(value)}
            if isinstance(value,dict):
                return {key:fingerprint(item) for key,item in value.items()}
            if isinstance(value,(list,tuple)):
                return [fingerprint(item) for item in value]
            return value
        measured_cold=fingerprint(raw_cold)
        save("public-original-step2-witness",raw_cold)
        actual_orig=measured_cold==cold["observed"]
        exchange=SlotExchange(base.width)
        grant=Grant(a.run,frozenset({"public_synthetic"}),base.plan["revision"],parent["sender_sha256"])
        for key in keys:
            q=base.fit.pair(key)
            wires=encode_pair(step,store,q)
            observations[key]={"events":q["events"],"wires":[tensor_hash(wire) for wire in wires],"choices":[]}
            arrays={}
            for member in (0,1):
                observed={}
                for condition,which in (("matched",member),("swapped",1-member)):
                    z=capture(q,"pair",member,q["events"][which],wires[which:which+1],condition)
                    observed[condition]=z.double().log_softmax(-1)[list(CHOICES)].tolist()
                    arrays[(member,condition)]=z
                observations[key]["choices"].append(observed)
            save("pair-"+key,arrays)
        anchor_rows={}
        for i,key in enumerate(anchors):
            q=base.fit.anchor(key)
            other=base.fit.pair(keys[i%len(keys)])
            wire=encode_pair(step,store,other)[0:1]
            off=capture(q,"anchor",0,None,None,"off")
            opened=capture(q,"anchor",0,other["events"][0],wire,"unrelated")
            anchor_rows[key]={"donor_pair":other["pair"],"event":other["events"][0],"kl_off_to_open":anchor_kl(off,opened)}
            save("anchor-"+key,{"off":off,"unrelated":opened})
    return {"schema":"galatea.public-panel.fit12-o300.v1","status":"COMPLETE","scope":"public-fit12 physical two-step",
        "condition":a.condition,"checkpoint_sha256":parent["checkpoint_sha256"],"o300_sha256":O300,
        "wire_sha256":RIGHTS,"model_updates":0,"pairs":len(keys),"members":2*len(keys),"matched_rows":2*len(keys),
        "swapped_rows":2*len(keys),"anchors":len(anchors),"anchor_reference":"KL(off||unrelated), first member of registered pair",
        "vocab":262144,"measure":"full-vocabulary float64 log-softmax, two original contextual tokens",
        "requested_scores":4*len(keys)+2*len(anchors),"cold_model_reads":9,
        "total_receiver_reads":9+4*len(keys)+2*len(anchors),
        "sender_runtime":{"registered":parent["binding"]["sender_device"],"observed":str(step.base.center.device),
             "torch":str(torch.__version__),"threads":torch.get_num_threads(),"os":platform.system(),
             "architecture":platform.machine(),"board":parent["binding"]["board"]},
        "old_cold_same_here":actual_orig,
        "old_cold":cold["observed"],"this_cold":measured_cold,"public_observations":observations,
        "anchor_rows":anchor_rows,"tensor_file_sha256":manifest,"reads":list(saved.values())}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition",choices=tuple(CHECKPOINTS),required=True)
    for name in ("config","research","sources","physical-results","shadow","rights","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--expected-uuid",required=True)
    parser.add_argument("--device-class",choices=("gb10","rtx-server"),required=True)
    parser.add_argument("--run",required=True)
    parser.add_argument("--reserve-mib",type=int,default=12288)
    parser.add_argument("--expert-cache-mib",type=int,default=43560)
    cl=parser.parse_args()
    cl.out.mkdir(parents=True,exist_ok=False)
    try:
        torch.set_num_threads(1)
        a=config(cl.config.read_bytes(),cl.research,{"uuid":cl.expected_uuid,"class":cl.device_class,
                    "expert_cache_mib":cl.expert_cache_mib,"reserve_mib":cl.reserve_mib})
        a.out,a.run,a.condition=cl.out,cl.run,cl.condition
        shadow=signed_json(cl.shadow.read_bytes(),SHADOW)
        tr_sha=shadow["sources"][a.condition]
        cold_sha=shadow["sources"]["task_cold" if a.condition=="task" else "dense_cold"]
        train_file=cl.physical_results/a.condition/"complete.json"
        tr=signed_json(train_file.read_bytes(),tr_sha)
        cold=signed_json((cl.physical_results/(a.condition+"-cold")/"complete.json").read_bytes(),cold_sha)
        require(tr["checkpoint_sha256"]==CHECKPOINTS[a.condition] and
                tr["panel"]=="twelve" and tr["status"]=="SEGMENT_COMPLETE" and tr["last_step"]==2 and
                cold["step"]==2 and cold["all_bitwise"] and cold["expected"]==cold["observed"] and
                tr["binding"]["reserve_mib"]==cl.reserve_mib and tr["binding"]["expert_cache_mib"]==cl.expert_cache_mib and
                tr["binding"]["sender_device"]=="cpu" and tr["binding"]["torch"]==str(torch.__version__) and
                cold["parent_sha256"]==tr_sha and cold["condition"]==a.condition and cold["run"]==tr["run"],
                "non-public or different original fit endpoint")
        with training_environment(a,json.loads(cl.sources.read_bytes())):
            from campaign_plan import raw_index, TRAIN
            from paired_run import open_base, read_parent, new_sender, receiver, schedule
            from paired_rights import enrollment, load_shards
            base=open_base(a)
            # Original loader verifies the signed run, every parameter and original training configuration.
            actual_run=a.run
            a.run=tr["run"]
            parent,cp=read_parent(a,base,(train_file,tr_sha),tr["prepared_sha256"],True)
            require(cp["witness"]==cold["observed"] and cp["binding"]["sender_threads"]==torch.get_num_threads(),
                    "wrong cold witness or CPU sender threads")
            sender=new_sender(a,base,False)
            sender.load_state_dict(cp["sender"],strict=True)
            a.run=actual_run
            batches,keys,_,_=schedule(a,base,"twelve")
            require(len(keys)==len(set(keys))==12,"public fit12 only")
            # Both original update batches and their signed physical ordinary fit anchors.
            anchors=list(dict.fromkeys(x for batch in batches[:2] for x in batch["anchors"]))
            for i,batch in enumerate(batches[:2],1):
                trace=signed_json((train_file.parent/f"step-{i:06d}.json").read_bytes(),parent["steps"][str(i)])
                require(list(batch["anchors"])==[r["anchor"] for r in trace["anchors"]] and
                        list(batch["pairs"])==[r["pair"] for r in trace["pairs"]],"different public input order")
            require(len(anchors)==8,"different two-step public anchor membership")
            raw,_=raw_index(a.train,TRAIN)
            entries=enrollment(base.plan,base.fit,raw,"fit",keys)
            store=load_shards([(cl.rights/"complete.json",RIGHTS)],entries,"fit",2816,base.reg["index"],False)
            result=rows(a,receiver(a,base,False),base,parent,sender,cold,store,keys,anchors,batches,cl.out)
        write_exclusive(cl.out/"complete.json",result)
    except BaseException as exc:
        write_exclusive(cl.out/"failed.json",{"status":"INCOMPLETE","exception":type(exc).__name__,"detail":str(exc)})
        raise


if __name__=="__main__":
    main()
