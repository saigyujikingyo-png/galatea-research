"""Independently read the unscored full vocabulary, selected physical events and paired targets."""
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from campaign_cache import raw_index
from campaign_eval import CONDITIONS, controls, event_input
from campaign_plan import DEV, TRAIN
from pilot_inputs import CHOICES, file_sha, require
from pilot_worker import same, tensor_sha


def chosen(scores):
    require(scores.shape==(2,) and torch.isfinite(scores).all().item(),"wrong or nonfinite candidate scores")
    a,b=scores.tolist()
    return 0 if a>b else 1 if b>a else None


def interval(values, *, draws=10000):
    """Two-stage paired bootstrap: resample families, then whole items in that family."""
    if not values:
        return None
    rng=np.random.default_rng(20261129)
    group=defaultdict(list)
    for family,val in values:
        group[family].append(val)
    groups=[np.asarray(group[k],dtype=np.float64) for k in sorted(group)]
    total=np.zeros(draws)
    count=np.zeros(draws)
    fs=rng.integers(len(groups),size=(draws,len(groups)))
    for i,vs in enumerate(groups):
        rep, _ = np.where(fs==i)
        if len(rep):
            sample=vs[rng.integers(len(vs),size=(len(rep),len(vs)))]
            np.add.at(total,rep,sample.sum(axis=1))
            np.add.at(count,rep,len(vs))
    return np.quantile(total/count,[.025,.975]).tolist()


def read_execution(args, cache, expected):
    manifest=args.eval_root/"complete.json"
    require(file_sha(manifest)==args.eval_sha256,"wrong evaluation receipt")
    m=json.loads(manifest.read_bytes())
    require(m["status"]=="COMPLETE" and m["arm"]==args.arm and m["plan_sha256"]==args.plan_sha256
            and m["cache_sha256"]==cache.manifest_sha256 and m["checkpoint_sha256"]==args.checkpoint_sha256
            and m["split"]==args.split and set(m["files"])==expected,"evaluation belongs to a different case set")
    def load(ident):
        rec=m["files"][ident]
        f=args.eval_root/(ident+".pt")
        require(rec["file"]==f.name and file_sha(f)==rec["sha256"],"evaluation record changed")
        obj=torch.load(f,map_location="cpu",weights_only=True)
        require(all(obj[k]==m[k] for k in ("arm","run","plan_sha256","scope","cache_sha256","checkpoint_sha256","split")),
                "different execution in member file")
        return obj
    return m,load


def check_use(trace, wire, event, uid, arm, condition, q, session, source_sha):
    ph,use=trace["physical"],trace["use"]
    require(trace["uid"]==uid and ph["condition"]==condition and ph["caps"]==[1.0]*5,"wrong request or policy")
    stock=condition=="off"
    last=q["ids"].shape[1]-1 + (8 if arm=="A" and not stock else 0)
    require(ph["read_position"]==last and ph["stock"]==stock and ph["external_rope_positions"]==
            ([max(0,q["boundary"]-1)]*8 if arm=="B" and not stock else []),"different physical output or external rotary position")
    if stock:
        require(use is None and ph["wire_sha256"] is None and ph["observed_maps"]==[] and ph["first_affected"] is None,
                "bare row consumed an event")
        return
    digest=tensor_sha(wire)
    sites=[6,12,18,24,30] if arm=="B" else []
    maps=sites or [0]
    require(ph["sites"]==sites and ph["observed_maps"]==[(i,digest) for i in maps]
            and ph["wire_sha256"]==digest and ph["first_affected"]==q["boundary"],"wrong physical map inputs")
    require(use["commit"] and use["uid"]==uid and use["session"]==session and use["event"]==event and use["sha256"]==digest
            and use["sender"]==source_sha and use["source"]=="public_synthetic" and use["version"]>0
            and use["first_affected"]==q["boundary"] and use["last_read"]==last and use["sites"]==sites
            and use["caps"]==ph["caps"],"wrong consumed event version")


def summarize(rows):
    sel=[x for x in rows if x["donor_solvable"]]
    def agg(items):
        n=len(items)
        return {"pairs":n,"strict_flips":sum(x["strict_flip"] for x in items),
                "both_matched":sum(x["both"]["matched"] for x in items),"both_swapped":sum(x["both"]["swapped"] for x in items),
                "both_swapped_other":sum(x["swapped_both_other"] for x in items),
                "strict_rate":sum(x["strict_flip"] for x in items)/n if n else None,
                "strict_rate_ci95":interval([(x["family"],int(x["strict_flip"])) for x in items]),
                "matched_minus_swapped_both_ci95":interval([(x["family"],int(x["both"]["matched"])-int(x["both"]["swapped"])) for x in items]),
                "ties_by_condition":{c:sum(v is None for x in items for v in x["predictions"][c]) for c in CONDITIONS}}
    kinds=sorted({r["kind"] for r in rows})
    return {"all":agg(rows),"donor_solvable":agg(sel),"by_kind":{k:{"all":agg([r for r in rows if r["kind"]==k]),
            "donor_solvable":agg([r for r in sel if r["kind"]==k])} for k in kinds}}


def score(args, plan, cache):
    pairs,_=raw_index(args.data, DEV if args.split=="dev" else TRAIN)
    groups={k:pairs[k]["family"] for k in cache.pair_ids}
    wrong=controls(cache,groups)
    meta,load=read_execution(args,cache,set(cache.pair_ids)|set(cache.anchor_ids))
    require(meta["scope"]==plan["scope"],"wrong model scope")
    train = meta["training"]
    require(train["checkpoint_sha256"]==args.checkpoint_sha256 and
            ((train["state"]=="TRAINING_COMPLETE" and train["step"]==plan["max_steps"]) or
             (train["state"]=="EARLY_STOP" and train["step"]==300 and plan["scope"]=="full_26b_research")),
            "unregistered evaluation endpoint")
    rows=[]
    used_versions=set()
    for pid in cache.pair_ids:
        case,other=cache.pair(pid),cache.pair(wrong[pid])
        obj=load(pid)
        base=pairs[pid]
        targets=[x["target"] for x in base["members"]]
        events=[x["event"] for x in base["members"]]
        require(obj["pair"]==pid and obj["events"]==case["events"]==events and obj["targets"]==case["targets"]==targets and
                obj["family"]==case["family"]==base["family"] and obj["kind"]==case["kind"]==base["kind"]
                and obj["unrelated_pair"]==wrong[pid] and obj["question_ids_sha256"]==tensor_sha(case["ids"])
                and set(obj["conditions"])==set(CONDITIONS),"different evaluation item")
        donor=[]
        for j,v in enumerate(case["donor_logits"]):
            require(v.shape==(262144,) and torch.isfinite(v).all().item() and tensor_sha(v[None])==case["donor_trace"][j]["logits_sha256"]
                    and case["donor_trace"][j]["event"]==events[j] and same(v[list(CHOICES)],case["donor_scores"][j]),"unbound donor")
            donor.append(chosen(v[list(CHOICES)]))
        pre=cache.preregistered_donors[pid]
        require(len(donor)==2 and donor==pre["donor"] and targets==pre["targets"] and events==pre["events"] and
                [t["logits_sha256"] for t in case["donor_trace"]]==pre["logits_sha256"],"different preregistered donor")
        predictions, margins = {},{}
        for cond in CONDITIONS:
            blob=obj["conditions"][cond]
            logits=blob["logits"]
            require(logits.shape==(2,262144) and torch.isfinite(logits).all().item() and len(blob["traces"])==2,
                    "missing or nonfinite vocabulary")
            scores=logits[:,list(CHOICES)]
            predictions[cond]=[chosen(v) for v in scores]
            margins[cond]=(scores[:,0].double()-scores[:,1].double()).tolist()
            for k,tr in enumerate(blob["traces"]):
                wire,eid=event_input(case,other,cond,k)
                uid=f"{meta['run']}/{args.arm}/{pid}/{cond}/{k}"
                check_use(tr,wire,eid,uid,args.arm,cond,case,meta["run"],plan["sender_sha256"])
                if tr["use"] is not None:
                    version=tr["use"]["version"]
                    require(version not in used_versions,"reused published version in this trial")
                    used_versions.add(version)
        both={c:predictions[c]==targets for c in CONDITIONS}
        swapped_other=predictions["swapped"]==[1-t for t in targets]
        rows.append({"pair":pid,"kind":base["kind"],"family":base["family"],"targets":targets,"donor":donor,
                     "donor_solvable":donor==targets,"predictions":predictions,"margin_a_minus_b":margins,"both":both,
                     "swapped_both_other":swapped_other,"strict_flip":both["matched"] and swapped_other})
    anchors=[]
    for i,aid in enumerate(cache.anchor_ids):
        item=load(aid)
        q=cache.anchor(aid)
        other=cache.pair(cache.pair_ids[i%len(cache.pair_ids)])
        require(item["anchor"]==aid and item["donor_pair"]==other["pair"] and item["event"]==other["events"][0],"wrong anchor history")
        trace={"physical":item["physical"],"use":item["use"],"uid":f"{meta['run']}/{args.arm}/anchor/{aid}"}
        check_use(trace,other["wires"][0:1],item["event"],trace["uid"],args.arm,"unrelated",q,meta["run"],plan["sender_sha256"])
        require(item["use"]["version"] not in used_versions,"reused anchor version")
        used_versions.add(item["use"]["version"])
        a,b=item["off"],item["open"]
        require(a.shape==b.shape==(262144,) and torch.isfinite(a).all().item() and torch.isfinite(b).all().item(),"bad anchor raw rows")
        t,s = a.double().log_softmax(-1),b.double().log_softmax(-1)
        teacher=q["logits"][0].double().log_softmax(-1)
        anchors.append({"anchor":aid,"kl":float((t.exp()*(t-s)).sum()),"top1_same":bool(a.argmax()==b.argmax()),
                        "teacher_to_open_kl":float((teacher.exp()*(teacher-s)).sum()),
                        "teacher_to_off_kl":float((teacher.exp()*(teacher-t)).sum()),
                        "cache_off_byte_equal":same(a[None],q["logits"])})
    return {"status":"COMPLETE","scope":plan["scope"],"split":args.split,"arm":args.arm,"eval_sha256":args.eval_sha256,
            "plan_sha256":args.plan_sha256,"cache_sha256":cache.manifest_sha256,"training":train,"summary":summarize(rows),"rows":rows,
            "anchors":anchors,"anchor_mean_kl":sum(x["kl"] for x in anchors)/len(anchors),
            "teacher_to_open_mean_kl":sum(x["teacher_to_open_kl"] for x in anchors)/len(anchors),
            "teacher_to_off_mean_kl":sum(x["teacher_to_off_kl"] for x in anchors)/len(anchors),"work_units":len(rows)}
