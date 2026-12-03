"""Read the learned sender through the original five conditions, then use the original full-vocabulary scorer."""
from pathlib import Path
from types import SimpleNamespace
from time import monotonic_ns

import torch
from campaign_cache import donor_panel
from campaign_eval import CONDITIONS, controls, event_input, run_read
from campaign_plan import canonical
from campaign_score import score
from campaign_slots import Grant, SlotExchange
from paired_run import inputs, layouts, read_parent, new_sender, receiver, schedule, state_model, signed
from paired_train import EncodedCache, witness
from pilot_inputs import file_sha, require
from pilot_worker import tensor_sha


def restored(a,base):
    parent,saved=read_parent(a,base,a.parent,a.prepared[1],True)
    sender=new_sender(a,base,False)
    sender.load_state_dict(saved["sender"],strict=True)
    require(state_model(sender)==saved["parameter_sha256"] and canonical(state_model(sender))==parent["sender_sha256"],
            "restored sender parameters differ")
    return parent,saved,sender


def reopen(a,base,train_input,stores):
    parent,saved,model=restored(a,base)
    require(saved["witness"] is not None,"checkpoint has no original intervention panel")
    with receiver(a,base,False) as ctx:
        require(ctx.runtime==parent["binding"]["runtime"] and ctx.board==parent["binding"]["board"],"wrong reopen environment")
        ctx.rights=stores["fit"]
        batches,*_=schedule(a,base,train_input["panel"])
        seen=witness(ctx,model,batches[saved["step"]-1])
        good=seen==saved["witness"]
        return {"status":"EXACT_REOPEN" if good else "DIFFERENT_REOPEN","all_bitwise":good,
                "expected":saved["witness"],"observed":seen,"step":saved["step"],"run":a.run,
                "condition":a.condition,"actual_updates":0,"parent_sha256":a.parent[1]}


def panel_data(a,base,parent,model):
    doc,stores=inputs(a,base,a.eval_prepared,"eval")
    split=next(iter(stores))
    cache,keys,raw=layouts(a,base,doc["panel"],"eval")[split]
    if a.cpu_fixture and cache.preregistered_donors is None:
        cache.preregistered_donors=donor_panel(cache)
    require(set(cache.preregistered_donors)==set(keys),"missing original reference donor panel")
    data=EncodedCache(cache,stores[split],model,canonical([cache.manifest_sha256,stores[split].sources_sha,parent["sender_sha256"]]))
    return split,raw,data


def eval_or_score(a,base):
    parent,saved,model=restored(a,base)
    last=parent["last_step"]
    require(parent["panel"]=="full" and (parent["status"]=="TRAINING_COMPLETE" and last==base.plan["max_steps"] or
            parent["status"]=="EARLY_STOP" and last==300 and all(saved["looks"][str(i)]["median_advantage"]<=0
            and saved["looks"][str(i)]["strict_flips"]==0 for i in (50,300))),"unsettled training endpoint")
    split,raw,cache=panel_data(a,base,parent,model)
    original_plan=base.plan | {"sender_sha256":parent["sender_sha256"]}
    proof={"state":parent["status"],"step":last,"run":a.run,"condition":a.condition,"training_sha256":a.parent[1],
           "checkpoint_sha256":parent["checkpoint_sha256"],"receiver_o_sha256":parent["o_sha256"],
           "sender_sha256":parent["sender_sha256"],"prepared_sha256":a.prepared[1],"eval_inputs_sha256":a.eval_prepared[1]}
    if a.action=="score":
        path,manifest=signed(a.evaluation)
        require(manifest["run"]==a.run and manifest["training"]==proof and manifest["receiver_o_sha256"]==parent["o_sha256"]
                and manifest["condition"]==a.condition and manifest["actual_forwards"]==10*len(cache.pair_ids)+2*len(cache.anchor_ids),
                "assessment belongs to different weights, case count or condition")
        args=SimpleNamespace(arm="B",eval_root=path.parent,eval_sha256=a.evaluation[1],split=split,
                plan_sha256=base.reg["plan"],checkpoint_sha256=parent["checkpoint_sha256"],data=a.dev if split=="dev" else a.train)
        result=score(args,original_plan,cache)
        return result | {"format":"galatea.paired-sender.score.v1","condition":a.condition,"run":a.run,
                         "parent":proof,"prepared_sha256":a.prepared[1],"eval_inputs_sha256":a.eval_prepared[1],
                         "initial_sha256":base.plan["sender_sha256"],"looks":parent["looks"]}
    groups={key:raw[key]["family"] for key in cache.pair_ids}
    wrong=controls(cache,groups)
    files={}
    binding={"run":a.run,"arm":"B","condition":a.condition,"plan_sha256":base.reg["plan"],"cache_sha256":cache.manifest_sha256,
             "checkpoint_sha256":parent["checkpoint_sha256"],"receiver_o_sha256":parent["o_sha256"],"scope":base.plan["scope"],"split":split}
    def save(name,item):
        path=a.out/(name+".pt")
        with path.open("xb") as f:
            torch.save(binding|item,f)
        files[name]={"file":path.name,"sha256":file_sha(path)}
    proxy=SimpleNamespace(arm="B")
    with receiver(a,base,False) as ctx,torch.no_grad():
        require(ctx.runtime==parent["binding"]["runtime"] and ctx.board==parent["binding"]["board"],"different evaluating board or receiver")
        exchange=SlotExchange(base.width)
        grant=Grant(a.run,frozenset({"public_synthetic"}),base.plan["revision"],parent["sender_sha256"])
        def read(q,uid,event,wire,condition):
            return run_read(proxy,ctx.adapter,ctx.view,ctx.device,exchange,grant,q,uid,event,wire,condition)
        for key in cache.pair_ids:
            case,other=cache.pair(key),cache.pair(wrong[key])
            measured={}
            for condition in CONDITIONS:
                scores,traces=[],[]
                for m in (0,1):
                    wire,event=event_input(case,other,condition,m)
                    uid=f"{a.run}/B/{key}/{condition}/{m}"
                    z,ph,use=read(case,uid,event,wire,condition)
                    scores.append(z); traces.append({"uid":uid,"physical":ph,"use":use})
                measured[condition]={"logits":torch.stack(scores),"traces":traces}
            save(key,{"pair":key,"unrelated_pair":wrong[key],"kind":case["kind"],"family":case["family"],"events":case["events"],
                     "targets":case["targets"],"conditions":measured,"question_ids_sha256":tensor_sha(case["ids"])})
        for i,key in enumerate(cache.anchor_ids):
            anchor,other=cache.anchor(key),cache.pair(cache.pair_ids[i%len(cache.pair_ids)])
            event=other["events"][0]
            uid=f"{a.run}/B/anchor/{key}"
            off,_,_=read(anchor,uid+"/off",None,None,"off")
            opened,ph,use=read(anchor,uid,event,other["wires"][0:1],"unrelated")
            save(key,{"anchor":key,"donor_pair":other["pair"],"event":event,"off":off,"open":opened,"physical":ph,"use":use})
    return binding | {"status":"COMPLETE","training":proof,"files":files,"work_units":len(cache.pair_ids),
                      "anchor_count":len(cache.anchor_ids),"actual_forwards":10*len(cache.pair_ids)+2*len(cache.anchor_ids)}


def compare(refs):
    results=[signed(r)[1] for r in refs]
    require(len(results)==2 and {r["condition"] for r in results}=={"task","task_dense"} and
            all(r["status"]=="COMPLETE" and r["format"]=="galatea.paired-sender.score.v1" for r in results),
            "need two measured, distinct registered arms")
    from campaign_score import summarize
    for r in results:
        rows=r["rows"]
        anchors=r["anchors"]
        require(r["work_units"] == len(rows) == len({o["pair"] for o in rows}) and
                len(anchors) == len({o["anchor"] for o in anchors}) > 0 and r["parent"] == r["training"]
                and r["parent"]["condition"] == r["condition"] and r["run"] == r["parent"]["run"]
                and r["summary"] == summarize(rows)
                and r["anchor_mean_kl"] == sum(o["kl"] for o in anchors)/len(anchors)
                and all(r[name+"_mean_kl"] == sum(o[name+"_kl"] for o in anchors)/len(anchors)
                        for name in ("teacher_to_open","teacher_to_off")), "reported scores differ from physical row scores")
    one,two=results
    for key in ("prepared_sha256","eval_inputs_sha256","run","plan_sha256","scope","split","initial_sha256","work_units"):
        require(one[key]==two[key],"different paired comparison: "+key)
    require(one["parent"]["receiver_o_sha256"]==two["parent"]["receiver_o_sha256"] and
            [(r["pair"],r["targets"]) for r in one["rows"]]==[(r["pair"],r["targets"]) for r in two["rows"]] and
            [r["anchor"] for r in one["anchors"]]==[r["anchor"] for r in two["anchors"]],"different scored physical panel")
    return {"status":"COMPLETE","run":one["run"],"source_scores":[ref[1] for ref in refs],
            "common_look_steps":sorted(set(one["looks"])&set(two["looks"]),key=int),
            "same_final_dose":one["training"]["step"]==two["training"]["step"],
            "arms":{r["condition"]:{"step":r["training"]["step"],"looks":r["looks"],"summary":r["summary"],
                     "anchor_mean_kl":r["anchor_mean_kl"],"teacher_to_open_mean_kl":r["teacher_to_open_mean_kl"],
                     "teacher_to_off_mean_kl":r["teacher_to_off_mean_kl"]} for r in results}}
