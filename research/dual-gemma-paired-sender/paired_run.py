"""Issue, fit, checkpoint and independently reopen a paired-sender trial."""
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import os
import random
from types import SimpleNamespace
from time import perf_counter

import torch
from bridge_fit import cache_identity, load_adapter, load_file, restore_rng, state_rng, train_plan, write_atomic
from bridge_campaign import check_cache_runtime, indexed, receiver_context
from campaign_plan import canonical, read
from fixed_o300 import board, forward_backend
from fixed_o300_records import REGISTRATIONS, arm_return
from oracle_train import native_math
from packed_pilot import runtime
from paired_rights import enrollment, json_read, load_shards
from paired_train import compute_scales, calibration_panel, update, witness
from pilot_inputs import file_sha, require
from pilot_worker import tensor_sha
from sender_module import EventSender, SenderOptions
from shared_receiver import TextView

O_CHECKPOINT = "7c62284724362a2482f07f81ce903d0cd6cfc52939035c0249ffbc3b414e04b3"
FIT12 = "5209aad9663b4836241ea04c545260d05d203289825809cb210dfda9ae647beb"
LOSS = {"ce":1.,"paired_margin":.25,"margin":.25,"anchor_kl":.1,
        "dense":{"task":[0.,0.],"task_dense":[1.,1.]},"clip":1.,"lr":.0003,"weight_decay":0.}


def signed(ref):
    require(ref and len(ref)==2, "supply file and external SHA")
    path = Path(ref[0])
    require(file_sha(path)==ref[1], "file differs from the supplied SHA: "+path.name)
    return path, json_read(path)


def source_id():
    here=Path(__file__).parent
    paths=list(here.glob("paired_*.py"))+[here.parent/"dual-gemma-channels"/"sender_recapture_custody.py"]
    import sender_module, sender_distill, fixed_o300, fixed_o300_records
    paths += [Path(x.__file__) for x in (sender_module,sender_distill,fixed_o300,fixed_o300_records)]
    from hashlib import sha256
    return canonical({p.name:sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for p in paths})


def open_base(a):
    reg=REGISTRATIONS["fixture" if a.cpu_fixture else "physical"]
    p=read(a.plan,reg["plan"])
    fit,cal=(indexed(a.index,reg["index"],p,reg["plan"],s) for s in ("fit","calibration"))
    train_plan(p,fit,cal,a.cpu_fixture)
    original=arm_return(a.o,"O",reg,p["calibration_pairs"],a.cpu_fixture)
    term=original["terminal"]
    cp=term["checkpoint_sha256"]
    require(a.cpu_fixture or cp==O_CHECKPOINT, "different physical O300")
    state=load_file(original["checkpoint"],cp,"B",reg["plan"])
    b=state["binding"]
    require(b==original["training"]["binding"] and state["step"]==reg["step"] and
            state["calibrations"][reg["step"]]["sha256"]==reg["O"][1] and b["plan_content_sha256"]==canonical(p)
            and b["fit_cache"]==cache_identity(fit) and b["cal_cache"]==cache_identity(cal),"O weights/data changed")
    del state
    require(file_sha(a.sender)==p["sender_sha256"], "wrong common initial sender")
    return SimpleNamespace(plan=p,reg=reg,fit=fit,cal=cal,original=original,width=16 if a.cpu_fixture else 2816,
                           fixture=a.cpu_fixture)


def schedule(a,base,panel):
    p=base.plan
    if panel=="full":
        return p["batches"],p["calibration_pairs"],"calibration",p["check_at"]
    require(not a.cpu_fixture and a.fit12 is not None and file_sha(a.fit12)==FIT12,"wrong 12-pair mechanism registration")
    crop=json_read(a.fit12)
    require(crop["plan_sha256"]==base.reg["plan"] and crop["index_sha256"]==base.reg["index"]
            and len(crop["batches"])==200 and len(set(crop["pairs"]))==12,"invalid mechanism panel")
    batches=[{"pairs":batch,"anchors":p["batches"][i]["anchors"]} for i,batch in enumerate(crop["batches"])]
    return batches,crop["pairs"],"fit",[50,200]


def layouts(a,base,panel,stage):
    from campaign_plan import DEV, TRAIN, raw_index
    batches,cal_ids,cal_split,checks=schedule(a,base,panel)
    if stage=="eval":
        split="calibration" if a.cpu_fixture else "dev"
        require(panel=="full","the 12-pair mechanism has no formal development endpoint")
        cache=base.cal if split=="calibration" else indexed(a.index,base.reg["index"],base.plan,base.reg["plan"],split)
        raw,_=raw_index(a.train if split=="calibration" else a.dev,TRAIN if split=="calibration" else DEV)
        return {split:(cache,list(cache.pair_ids),raw)}
    raw,_=raw_index(a.train,TRAIN)
    ids=list(dict.fromkeys(x for b in batches for x in b["pairs"]))
    layouts={"fit":(base.fit,ids,raw)}
    if cal_split=="calibration":
        layouts["calibration"]=(base.cal,cal_ids,raw)
    return layouts


def prepare(a,base):
    stage=a.purpose
    layout=layouts(a,base,a.panel,stage)
    grouped={s:[] for s in layout}
    for split,p,h in a.shard:
        require(split in grouped,"foreign split in input shard registration")
        grouped[split].append([str(Path(p).resolve()),h])
    result={"format":"galatea.paired-sender.prepared.v1","purpose":stage,"panel":a.panel,"run":a.run,
            "fixture":a.cpu_fixture,"o_sha256":base.original["terminal"]["checkpoint_sha256"],
            "index_sha256":base.reg["index"],"plan_sha256":base.reg["plan"],"initial_sha256":base.plan["sender_sha256"],
            "source_id":source_id(),"loss":LOSS,"splits":{}}
    uids,events=set(),set()
    for split,(cache,keys,raw) in layout.items():
        requests=enrollment(base.plan,cache,raw,split,keys)
        store=load_shards(grouped[split],requests,split,base.width,base.reg["index"],a.cpu_fixture)
        for event in requests:
            data=store.right(event)
            require(data.uid not in uids and event not in events, "event or physical UID reused across registered data")
            uids.add(data.uid); events.add(event)
        result["splits"][split]={"shards":[[os.path.relpath(p,a.out),h] for p,h in grouped[split]],"identity":store.sources_sha,"count":len(requests),
                                 "requests":requests,"keys":keys,"cache":cache_identity(cache)}
        if split=="fit":
            result["scales"]=compute_scales(cache, keys, base.width, not a.cpu_fixture)
            result["scale_pair_order_sha256"]=canonical(keys)
    batches,cal_ids,cal_split,checks=schedule(a,base,a.panel)
    result.update(batch_sha256=canonical(batches),max_steps=len(batches),look_steps=checks,look_split=cal_split,
                  look_ids_sha256=canonical(cal_ids),status="PREPARED")
    return result


def inputs(a,base,ref,purpose):
    path,doc=signed(ref)
    require(doc["status"]=="PREPARED" and doc["purpose"]==purpose and doc["run"]==a.run and doc["fixture"] is a.cpu_fixture
            and doc["loss"]==LOSS and doc["source_id"]==source_id() and doc["plan_sha256"]==base.reg["plan"]
            and doc["index_sha256"]==base.reg["index"] and doc["initial_sha256"]==base.plan["sender_sha256"]
            and doc["o_sha256"]==base.original["terminal"]["checkpoint_sha256"],"incompatible preparation")
    layout=layouts(a,base,doc["panel"],purpose)
    stores={}
    require(set(doc["splits"])==set(layout),"prepared split set differs from experiment")
    for split,(cache,keys,raw) in layout.items():
        item=doc["splits"][split]
        require(item["keys"]==keys and item["cache"]==cache_identity(cache) and item["count"]==len(keys)*2,
                "different panel or role cache")
        store=load_shards([(path.parent/p,h) for p,h in item["shards"]],item["requests"],split,base.width,base.reg["index"],a.cpu_fixture)
        require(store.sources_sha==item["identity"],"different consuming data")
        stores[split]=store
    return doc,stores


@contextmanager
def receiver(a,base,training):
    record=board(a)
    with ExitStack() as stack:
        evidence={}
        net,_,device=stack.enter_context(runtime(a,evidence))
        identity=stack.enter_context(receiver_context(a,base.plan,net,device,evidence))
        orig=base.original["training"]["binding"]["runtime_identity"]
        extra={"oracle_condition","oracle_sources","oracle_map_sha256","oracle_fast_operators","original_unrelated_anchor_sender"}
        require(set(orig)-extra==set(identity) and all(orig[k]==v for k,v in identity.items()
                if k not in ("worker","compute_capability")),"different original receiver arithmetic or base")
        check_cache_runtime(base.fit,identity); check_cache_runtime(base.cal,identity)
        view=TextView(net.eval())
        cp=base.original["terminal"]["checkpoint_sha256"]
        adapter=load_adapter("B",view,device,base.original["checkpoint"],cp,base.reg["plan"]).requires_grad_(False).eval()
        frozen=[(p,p._version) for group in (net,adapter) for p in group.parameters()]
        require(all(not p.requires_grad and p.grad is None for p,_ in frozen),"receiver parameters are not frozen")
        op=native_math(net,device,a.cpu_fixture) if training else forward_backend(net,a.cpu_fixture)
        audit=stack.enter_context(op)
        yield SimpleNamespace(view=view,adapter=adapter,device=device,cache=base.fit,cal=base.cal,fixture=a.cpu_fixture,
                              frozen=frozen,board=record,runtime=identity,audit=audit)


def new_sender(a,base,trainable):
    model=EventSender.from_original(a.sender,base.plan["sender_sha256"],SenderOptions(),trainable=trainable)
    require(not model.options.question_selector and not model.options.expanded_values
            and not model.options.diversity_weight,"unexpected sender access or capacity")
    return model


def state_model(sender):
    return {k:tensor_sha(p.detach()) for k,p in sender.state_dict().items()}


def read_parent(a,base,ref,prepared_sha,allow_terminal):
    root,doc=signed(ref)
    require(doc["format"]=="galatea.paired-sender.training.v1" and doc["run"]==a.run and doc["condition"]==a.condition
            and doc["prepared_sha256"]==prepared_sha and doc["source_id"]==source_id() and doc["fixture"] is a.cpu_fixture
            and doc["o_sha256"]==base.original["terminal"]["checkpoint_sha256"], "wrong sender training receipt")
    require(doc["status"] in (("SEGMENT_COMPLETE","TRAINING_COMPLETE","EARLY_STOP") if allow_terminal else ("SEGMENT_COMPLETE",)),
            "parent is not a settled continuation point")
    path=root.parent/doc["checkpoint"]
    require(doc["checkpoint"]==f"step-{doc['last_step']:06d}.pt" and file_sha(path)==doc["checkpoint_sha256"], "wrong sender checkpoint")
    saved=torch.load(path,map_location="cpu",weights_only=True)
    require(saved["binding"]==doc["binding"] and saved["step"]==doc["last_step"] and saved["status"]==doc["status"]
            and saved["looks"]==doc["looks"] and saved["step_receipts"]==doc["steps"],"checkpoint/terminal disagreement")
    b=saved["binding"]
    require(b["source_id"] == doc["source_id"] and b["condition"] == a.condition and b["run"] == a.run
            and b["prepared_sha256"] == prepared_sha and b["o_sha256"] == doc["o_sha256"] and b["loss"] == LOSS
            and set(saved["step_receipts"]) == {str(i) for i in range(1,saved["step"]+1)}
            and set(saved["calibration_rows"]) == set(saved["looks"])
            and doc["actual_updates"] == doc["last_step"]-doc["start_after"]
            and doc["receiver_updates"] == doc["backbone_updates"] == 0,
            "training source, objective or update history mismatch")
    actual={name:tensor_sha(value) for name,value in saved["sender"].items()}
    require(actual == saved["parameter_sha256"] and canonical(actual) == doc["sender_sha256"],
            "checkpoint does not contain reported sender weights")
    for step, cal in saved["calibration_rows"].items():
        look=saved["looks"][step]
        from statistics import median
        raw=cal["rows"]
        require(all(cal[k] == v for k,v in look.items() if k not in ("sha256","split"))
                and len(raw) == cal["pairs"] and len({r["pair"] for r in raw}) == len(raw)
                and cal["median_advantage"] == median(r["matched_minus_swapped_half_margin"] for r in raw)
                and cal["strict_flips"] == sum(bool(r["strict_flip"]) for r in raw),
                "calibration stats differ from the checkpoint")
    return doc,saved


@contextmanager
def directory_lock(root, create):
    """The deployed Linux host uses flock. Windows uses the same one-byte file in the CPU controls."""
    path=root/"segment-owner.lock"
    if create:
        with path.open("xb") as h:
            h.write(b"1")
            h.flush()
            os.fsync(h.fileno())
    with path.open("rb") as h:
        if os.name=="nt":
            import msvcrt
            lock=lambda: msvcrt.locking(h.fileno(),msvcrt.LK_NBLCK,1)
            unlock=lambda: msvcrt.locking(h.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            lock=lambda: fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
            unlock=lambda: fcntl.flock(h,fcntl.LOCK_UN)
        try:
            lock()
        except OSError as exc:
            raise ValueError("training directory still owned by an active process") from exc
        try:
            yield
        finally:
            unlock()


def reserve_continuation(root, parent, out=None):
    """An issued successor remains bound to one destination and the exact numerical parent."""
    first=parent["last_step"]
    with directory_lock(root,False):
        # Intent is durable before any computation and persists even when the next update failed.
        require(not any(int(p.name[7:13])>first for p in root.glob("intent-??????.json*")
                        if p.name[7:13].isdigit()),"later step started or unknown; cannot replay from this boundary")
        claim=root/f"continuation-{first:06d}.json"
        if claim.exists() or claim.with_name(claim.name+".partial").exists():
            existing=json_read(claim) if claim.exists() else None
            require(existing and existing["checkpoint_sha256"]==parent["checkpoint_sha256"],
                    "unsettled or different continuation claim")
            dest=Path(existing["destination"])
            require(dest.is_dir() and (dest/"segment-owner.lock").is_file(),
                    "previous continuation destination unavailable; owner accounting required")
            with directory_lock(dest,False):
                require(not any(dest.glob("intent-*.json*")),"successor already started or unknown")
        if out is None:
            return
        write_atomic(claim,{"checkpoint_sha256":parent["checkpoint_sha256"],"step":first,
                           "run":parent["run"],"condition":parent["condition"],"destination":str(out.resolve())},
                     replace=claim.exists())

def fit(a,base,prepared,stores):
    from bridge_fit import cuda_memory
    begin=perf_counter()
    batches,cal_ids,cal_split,checks=schedule(a,base,prepared["panel"])
    require(canonical(batches)==prepared["batch_sha256"],"changed original training schedule")
    previous=saved=None
    if a.resume:
        previous,saved=read_parent(a,base,a.resume,a.prepared[1],False)
        reserve_continuation(Path(a.resume[0]).parent,previous)
    with directory_lock(a.out,True), receiver(a,base,True) as ctx:
        ctx.rights=stores["fit"]
        ctx.cal=base.cal if cal_split=="calibration" else base.fit
        model=new_sender(a,base,True)
        opt=torch.optim.AdamW(model.parameter_groups(),lr=LOSS["lr"],weight_decay=0.)
        binding={"source_id":source_id(),"run":a.run,"condition":a.condition,"prepared_sha256":a.prepared[1],
                 "o_sha256":prepared["o_sha256"],"initialized":state_model(model),"runtime":ctx.runtime,"board":ctx.board,
                 "sender_device":"cpu","sender_threads":torch.get_num_threads(),"torch":str(torch.__version__),
                 "expert_cache_mib":a.expert_cache_mib,"reserve_mib":a.reserve_mib,"loss":LOSS}
        first=0; looks={}; steps={}; calibrations={}
        torch.manual_seed(base.plan["seed"]); random.seed(base.plan["seed"])
        if a.resume:
            require(saved["binding"]==binding,"different runtime, objective or initialization on resume")
            model.load_state_dict(saved["sender"],strict=True)
            opt.load_state_dict(saved["optimizer"])
            first=saved["step"]
            require(all(int(opt.state[p]["step"])==first for p in model.parameters() if p.requires_grad),"Adam clock changed")
            restore_rng(saved["rng"],ctx.device)
            steps,looks=saved["step_receipts"],saved["looks"]
            calibrations=saved["calibration_rows"]
        stop=len(batches) if a.stop_after is None else a.stop_after
        require(first<stop<=len(batches),"invalid or already consumed segment")
        if a.resume:
            reserve_continuation(Path(a.resume[0]).parent,previous,a.out)
        def receipt(i, status, path):
            return {"format":"galatea.paired-sender.training.v1","fixture":a.cpu_fixture,"status":status,"condition":a.condition,
                    "run":a.run,"panel":prepared["panel"],"prepared_sha256":a.prepared[1],"o_sha256":prepared["o_sha256"],
                    "source_id":binding["source_id"],"binding":binding,"start_after":first,"last_step":i,"actual_updates":i-first,
                    "parent_sha256":a.resume[1] if a.resume else None,"steps":steps,"looks":looks,
                    "checkpoint":path.name,"checkpoint_sha256":file_sha(path),"sender_sha256":canonical(state_model(model)),
                    "receiver_updates":0,"backbone_updates":0,"operators":dict(ctx.audit),"seconds":perf_counter()-begin}
        for i in range(first+1,stop+1):
            write_atomic(a.out/f"intent-{i:06d}.json", {"step":i,"run":a.run,"condition":a.condition,
                         "prepared":a.prepared[1],"previous_step":first if i==first+1 else i-1})
            started=perf_counter()
            packet,proof=update(ctx,model,opt,a.condition,batches[i-1],prepared["scales"],i in (1,2,51))
            packet.update(step=i,seconds=perf_counter()-started,memory=cuda_memory(ctx.device))
            if proof:
                path=a.out/f"proof-{i:06d}.pt"; write_atomic(path,proof,tensor=True)
                packet["proof_sha256"]=file_sha(path)
            path=a.out/f"step-{i:06d}.json"; write_atomic(path,packet)
            steps[str(i)]=file_sha(path)
            status="TRAINING_COMPLETE" if i==len(batches) else "SEGMENT_COMPLETE"
            if i in checks:
                cal=calibration_panel(ctx,model,stores[cal_split],a.prepared[1],cal_ids)
                require(cal["pairs"]==len(cal_ids),"missing calibration rows")
                path=a.out/f"calibration-{i:06d}.json"; write_atomic(path,cal)
                looks[str(i)]={k:v for k,v in cal.items() if k!="rows"} | {"sha256":file_sha(path),"split":cal_split}
                calibrations[str(i)]=cal
                if i==300 and all(looks[str(n)]["median_advantage"]<=0 and looks[str(n)]["strict_flips"]==0 for n in (50,300)):
                    status="EARLY_STOP"
            if i==stop or i in (1,2) or i%50==0 or status=="EARLY_STOP":
                cpath=a.out/f"step-{i:06d}.pt"
                cold=witness(ctx,model,batches[i-1]) if i in (2,stop) or status=="EARLY_STOP" else None
                write_atomic(cpath,{"binding":binding,"status":status,"step":i,"sender":model.state_dict(),"optimizer":opt.state_dict(),
                                  "rng":state_rng(ctx.device),"looks":looks,"calibration_rows":calibrations,"step_receipts":steps,
                                  "witness":cold,"parameter_sha256":state_model(model)},tensor=True)
                boundary=receipt(i,status,cpath)
                write_atomic(a.out/f"boundary-{i:06d}.json",boundary)
            if status=="EARLY_STOP": break
        return boundary
