"""Cold B oracle-slot diagnostic on the original campaign training and validation data."""
import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
CHANNELS=HERE.parent/"channels"
if not CHANNELS.is_dir():
    CHANNELS=HERE.parent/"dual-gemma-channels"
OPS=HERE.parent/"ops"
FORMAL_PLAN="51c6faefc2e17b25ff2c08409f5505df117069400793e2b761f00101aaa9eccb"
FORMAL_INDEX="64b77580425febdc79f478a17c11e172857a92f4e53511b79682c741248e4298"
FIT_SHA="19fcfba07b0edf39713e2722029ab8d7f8c63d0f86235249fc4ef71e918b74bd"
FAST={"packed_expert_speed.py":"0909e37e276e279f585c3f998990c9f0d0118cb8adaa3f929e0c5675e16923d7",
      "packed_experts_batched.py":"668e8ae6444dc8b863831e8a158d9d8f162a1ef904bc0b9b9d44fc9d59695659",
      "activation_qdq_fast.py":"3ebb40e8aba6136a252038bea86aeab6a9c190abbffbd987774133762c661711",
      "activation_qdq.cu":"99625e6be3f7c4c97d8f1f55c2330db9acfacc4cb345e23a7dda5ad7a5d9270d"}
BASELINE={"source_sha256":"5122a9ea050aff24f4e3183703482056f3e8db0379af9b18386f2e1a3a51d2af",
          "steps":[151,300],"pairs":900,"R":63,"W":42,"split":677,"tie":118,
          "mean_two_member_full_vocabulary_ce":0.8339690859119098}


def check(test,message):
    if not test:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def write(path,doc):
    with path.open("x",encoding="utf8",newline="\n") as out:
        json.dump(doc,out,sort_keys=True,ensure_ascii=False,allow_nan=False)
        out.write("\n")


def read(path):
    return json.loads(Path(path).read_bytes())


def physical_options(call,plan):
    check(call.arm=="B" and call.resume is None and call.resume_sha256 is None,
          "the slot diagnostic starts the B receiver from its original seed")
    if call.cpu_fixture:
        check(plan["scope"]=="tiny_cpu_fixture" and plan["local_steps"]==1 and call.stop_after==2,
              "only the independent two-step CPU control is supported")
    else:
        check(call.plan_sha256==FORMAL_PLAN and call.index_sha256==FORMAL_INDEX and plan["check_at"]==[50,300] and plan["local_steps"]==50
              and plan["max_steps"]==900 and call.stop_after==300 and call.reserve_mib==12288
              and call.expert_cache_mib==43560 and plan["receiver_math"]==
              {"expert":"w4a4-ste","language":"combined","cache":"vllm-modelopt"},
              "wrong original training plan, resource configuration or step span")


@contextmanager
def native_math(network,device,fixture):
    if fixture:
        yield {"mode":"tiny-cpu-fixture"}
        return
    import torch
    check(device.type=="cuda" and torch.cuda.device_count()==1, "select only the actually assigned GPU")
    for name,expected in FAST.items():
        check(sha(OPS/name)==expected,"changed batched/fused operator: "+name)
    sys.path.insert(0,str(OPS))
    try:
        import packed_expert_speed, packed_experts_batched, activation_qdq_fast
        for module in (packed_expert_speed,packed_experts_batched,activation_qdq_fast):
            check(Path(module.__file__).resolve()==OPS/(module.__name__+".py"),"shadowed fast operator")
        import native_expert_math
        with activation_qdq_fast.fused_qdq(), packed_experts_batched.batched_execution(network) as audit:
            check(native_expert_math.block_qdq.__module__==activation_qdq_fast.__name__,"fused path not installed")
            fused=native_expert_math.block_qdq
            audit["nonempty_fused_qdq_calls"]=0
            def counted(value,scale):
                result=fused(value,scale)
                audit["nonempty_fused_qdq_calls"]+=int(value.numel()>0)
                return result
            with patch.object(native_expert_math,"block_qdq",counted):
                yield audit
        check(audit["nonempty_fused_qdq_calls"]>0 and audit["batched_forwards"]==audit["forwards"] and audit["backward_calls"]>0
              and audit["duplicate_fallbacks"]==audit["empty_routes"]==0,
              "the diagnostic did not use batched-fused throughout")
    finally:
        sys.path.remove(str(OPS))


class Diagnostics:
    def __init__(self,root,condition):
        self.root,self.condition=root,condition
        self.phase,self.step,self.first="starting",0,None
        self.checked=set()
        self.slot_count=self.attn_count=0
        self.calibration_reads=set()
        self.files={}

    def __enter__(self):
        with ExitStack() as stack:
            for key in ("slot-sources","attention","calibration-reads"):
                self.files[key]=stack.enter_context((self.root/(key+".jsonl")).open("x",encoding="utf8",buffering=1))
            self.stack=stack.pop_all()
        return self

    def __exit__(self,*exc):
        return self.stack.__exit__(*exc)

    def emit(self,which,row):
        self.files[which].write(json.dumps({"phase":self.phase,"step":self.step,**row},
            ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")

    def slot(self,row):
        self.slot_count+=1
        self.emit("slot-sources",row)

    def install(self,stack):
        import bridge_fit, campaign_model
        from oracle_attention import measure_forward,STEPS,LAYERS
        from pilot_worker import tensor_sha
        ordinary_update=bridge_fit.update
        ordinary_pair=bridge_fit.pair_rows
        original_objective=bridge_fit.paired_objective
        ordinary_calibration=bridge_fit.calibration

        def update(arm,adapter,view,device,cache,batch,scale,masters,opt,stage,observe):
            self.step+=1
            self.phase="fit_pre_update"
            self.first=batch["pairs"][0]
            captured=[]
            def objective(*args,**kwargs):
                value,terms=original_objective(*args,**kwargs)
                if stage=="behavior":
                    check("answer_ce" in terms and tuple(args[4].shape)==(1,2,view.config.vocab_size),"missing original two-member full-vocabulary CE")
                    captured.append(float(terms["answer_ce"].detach()))
                return value,terms
            with patch.object(bridge_fit,"paired_objective",objective):
                packet,proof=ordinary_update(arm,adapter,view,device,cache,batch,scale,masters,opt,stage,observe)
            if stage=="behavior":
                check(len(captured)==len(packet["pairs"])==6,"missing genuine pair losses")
                for row,ce in zip(packet["pairs"],captured,strict=True):
                    row["full_vocabulary_answer_ce"]=ce
                    row["full_vocabulary_width"]=view.config.vocab_size
            if self.step in STEPS:
                check({(m,k) for m in (0,1) for k in LAYERS}=={(m,k) for st,m,k in self.checked if st==self.step},
                      "incomplete five-site readback for the registered first pair")
            return packet,proof

        def calibration(*args,**kwargs):
            self.phase="held_out_post_update"
            return ordinary_calibration(*args,**kwargs)

        def paired(arm,adapter,view,d,wires,condition,device):
            on=(self.phase=="fit_pre_update" and self.step in STEPS and condition=="matched" and d["pair"]==self.first)
            if not on:
                native_rows=ordinary_pair(arm,adapter,view,d,wires,condition,device)
                if self.phase=="held_out_post_update" and condition in ("matched","swapped"):
                    actual=native_rows[2]
                    check(len(actual)==2,"missing member in held-out physical reads")
                    for m,entry in enumerate(actual):
                        source_member=m if condition=="matched" else 1-m
                        record=d["oracle_members"][source_member]
                        coord=self.step,d["pair"],condition,m
                        check(coord not in self.calibration_reads and not entry["stock"] and
                              entry["wire_sha256"]==record["slots_sha256"] and tuple(entry["sites"])==LAYERS and
                              entry["read_position"]==d["ids"].shape[1]-1,
                              "invalid held-out physical read, source member or wire")
                        self.calibration_reads.add(coord)
                        self.emit("calibration-reads",{"pair":d["pair"],"member":m,"kind":d["kind"],
                            "condition":condition,"oracle_condition":self.condition,"source_pair":d["oracle_source_pair"],
                            "source_member":source_member,"teacher_uid":record["teacher_uid"],
                            "target_event":d["events"][m],"teacher_event":record["teacher_event"],
                            "wire_sha256":entry["wire_sha256"],"read_position":entry["read_position"],"sites":entry["sites"]})
                return native_rows
            native=campaign_model.forward
            n=0
            def forward(arm,adapter,view,ids,boundary,wire,cond,**options):
                nonlocal n
                i=n
                n+=1
                member=d["oracle_members"][i]
                check(cond=="matched" and member["member"]==i and tensor_sha(wire[0])==member["slots_sha256"],
                      "wrong measured B physical member or slots")
                def save(row):
                    coord=self.step,i,row["layer"]
                    check(coord not in self.checked and row["last_query_position"]==ids.shape[1]-1,
                          "repeated attention sample or wrong last physical position")
                    self.checked.add(coord)
                    self.attn_count+=1
                    self.emit("attention",{"condition":self.condition,"pair":d["pair"],"member":i,
                        "source_pair":d["oracle_source_pair"],"receiver_event":member["to_event"],
                        "teacher_event":member["teacher_event"],"teacher_uid":member["teacher_uid"],
                        "slots_sha256":member["slots_sha256"],"blind_ids_sha256":tensor_sha(ids),**row})
                with measure_forward(adapter,save):
                    return native(arm,adapter,view,ids,boundary,wire,cond,**options)
            with patch.object(campaign_model,"forward",forward):
                output=ordinary_pair(arm,adapter,view,d,wires,condition,device)
            check(n==2,"expected both physical members")
            return output

        stack.enter_context(patch.object(bridge_fit,"update",update))
        stack.enter_context(patch.object(bridge_fit,"pair_rows",paired))
        stack.enter_context(patch.object(bridge_fit,"calibration",calibration))


def run(args,tail):
    check(tail and tail[0].startswith("--") and not any(t.split("=")[0] in
          ("--out","--resume","--resume-sha256") for t in tail),"pass the original train flags after --, excluding out/resume")
    root=args.out.resolve()
    root.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(CHANNELS))
    import bridge_campaign
    check(Path(bridge_campaign.__file__).resolve()==CHANNELS/"bridge_campaign.py","wrong frozen training entry")
    code={p.name:sha(p) for p in (HERE/"oracle_train.py",HERE/"oracle_slots.py",HERE/"oracle_attention.py",HERE/"oracle_score.py")}
    check(sha(CHANNELS/"bridge_fit.py")==FIT_SHA,"wrong bridge_fit source or paired-slot input selection")
    write(root/"started.json",{"condition":args.condition,"source_sha256":code,"requested_args":tail})
    original_job=bridge_campaign.run_job
    base_action=bridge_campaign.execute_action
    def preflight(call,plan):
        physical_options(call,plan)
        if not call.cpu_fixture:
            check(all(sha(OPS/key)==value for key,value in FAST.items()),"changed physical operator bundle")
        if args.condition=="S":
            check(args.prior_o and args.prior_o_sha256 and sha(args.prior_o)==args.prior_o_sha256,
                  "S must follow a checked, complete O")
            prior=read(args.prior_o)
            old=args.prior_o.parent/"training"
            check(prior["condition"]=="O" and prior["status"]=="COMPLETE" and prior["actual_updates"]==call.stop_after and
                  prior["comparison_identity"]["plan_sha256"]==call.plan_sha256 and
                  prior["comparison_identity"]["index_sha256"]==call.index_sha256 and
                  prior["training_sha256"]==sha(old/"complete.json"),"different or unfinished O")
            train=read(old/"complete.json")
            name=Path(train["last_checkpoint"])
            check(name.as_posix()==f"checkpoints/step-{call.stop_after:06d}.pt" and
                  train["last_step"]==call.stop_after and train["status"] in ("SEGMENT_COMPLETE","TRAINING_COMPLETE","EARLY_STOP") and
                  prior["checkpoint_sha256"]==train["last_checkpoint_sha256"]==sha(old/name), "changed O checkpoint")
        else:
            check(not args.prior_o and not args.prior_o_sha256,"unexpected parent for O")
        return original_job(call,plan)
    details={}
    def action(call,plan,net,processor,device,evidence,identity,started):
        import torch, bridge_fit
        from campaign_plan import TRAIN,raw_index,canonical
        from oracle_slots import OracleCache
        from oracle_score import read_window,read_calibration
        physical_options(call,plan)
        prior=None
        comparison_identity={"plan_sha256":call.plan_sha256,"index_sha256":call.index_sha256,
            "seed":int(plan.get("seed",20261129)),"reserve_mib":call.reserve_mib,
            "expert_cache_mib":call.expert_cache_mib,"model":canonical(identity["verified_model_files"]),
            "source_sha256":code,"fit_source_sha256":FIT_SHA,"operators":{} if call.cpu_fixture else FAST,
            "registered_receiver_runtime_sha256":canonical(identity),
            "ordinary_training_sources":bridge_fit.source_files(),
            "uuid":str(torch.cuda.get_device_properties(device).uuid) if device.type=="cuda" else None}
        if args.condition=="S":
            check(args.prior_o and args.prior_o_sha256 and sha(args.prior_o)==args.prior_o_sha256,"wrong earlier O receipt")
            prior=read(args.prior_o)
            check(prior["status"]=="COMPLETE" and prior["condition"]=="O" and prior["run"]!=call.run
                  and prior["comparison_identity"]==comparison_identity and prior["actual_updates"]==call.stop_after
                  and sha(args.prior_o.parent/"training/complete.json")==prior["training_sha256"],
                  "the earlier O used different inputs, training, device or measurement")
        else:
            check(not args.prior_o and not args.prior_o_sha256,"O has no earlier S/O decision")
        ordinary_fit=bridge_fit.fit
        def fit(fit_args,fit_plan,network,dev,fit_cache,cal_cache):
            # Raw registration is consumed for IDs/classes only. Native Cache.pair still verifies each actual donor and question.
            rows,_=raw_index(call.train,TRAIN)
            ids=set(fit_cache.pair_ids)|set(cal_cache.pair_ids)
            kinds={i:rows[i]["kind"] for i in ids}
            width=network.config.text_config.hidden_size
            with Diagnostics(root,args.condition) as obs, ExitStack() as hooks:
                active_fit=[pid for batch in fit_plan["batches"][:call.stop_after] for pid in batch["pairs"]]
                active_cal=fit_plan["calibration_pairs"]
                caches=[OracleCache(cache,kinds,args.condition,split,comparison_identity["seed"],width,
                            not call.cpu_fixture,obs.slot,active) for split,cache,active in
                        (("fit",fit_cache,active_fit),("calibration",cal_cache,active_cal))]
                maps={cache.split:cache.mapping for cache in caches}
                write(root/"mapping.json",maps)
                mapping_sha=sha(root/"mapping.json")
                call.runtime_identity=dict(identity,oracle_condition=args.condition,oracle_sources=code,
                    oracle_map_sha256=mapping_sha,oracle_fast_operators=comparison_identity["operators"],
                    original_unrelated_anchor_sender=True)
                obs.install(hooks)
                with native_math(network,dev,call.cpu_fixture) as audit:
                    result=ordinary_fit(fit_args,fit_plan,network,dev,*caches)
                check(result["actual_updates"]==call.stop_after and result["start_after"]==0
                      and result["seed"]==comparison_identity["seed"],"incomplete or resumed optimizer")
                check(len(obs.calibration_reads)==len(active_cal)*4*len(fit_plan["check_at"]), "incomplete physical calibration reads")
                details.update(slot_pair_reads=obs.slot_count,attention_site_reads=obs.attn_count,
                               calibration_member_condition_reads=len(obs.calibration_reads),
                               mapping_sha256=mapping_sha,operators_observed=dict(audit))
                return result
        with patch.object(bridge_fit,"fit",fit):
            result=base_action(call,plan,net,processor,device,evidence,identity,started)
        fixture=call.cpu_fixture
        outcome=read_window(call.out,plan,start=2 if fixture else 151,end=2 if fixture else 300)
        if fixture:
            outcome["fixture_application_of_rule"]=outcome["verdict"]
            outcome["verdict"]="CPU_CONTROL_ONLY"
        calibration={str(step):read_calibration(call.out,plan,step) for step in plan["check_at"]}
        check(not outcome["missing_steps"] and (fixture or all(v["held_out_pairs"]==72 for v in calibration.values())),
              "missing signed scoring window or held-out calibration")
        details.update(run=call.run,actual_updates=result["actual_updates"],comparison_identity=comparison_identity,
            scope="cpu_fixture" if fixture else "physical_B_diagnostic",window=outcome,calibration=calibration,
            condition=args.condition,prior_o_sha256=args.prior_o_sha256,original_window=BASELINE if not fixture else None,
            paired_oracle_outcome=(None if prior is None else {"O":prior["window"]["verdict"],"S":outcome["verdict"]}),
            max_steps=call.stop_after,training_sha256=sha(call.out/"complete.json"),
            checkpoint_sha256=result["last_checkpoint_sha256"],
            interpretation=("CPU_MECHANICS" if fixture else "ORACLE_ONLY_SHUFFLE_UNMEASURED" if prior is None else
              "SHUFFLED_CONTROL_POSITIVE" if outcome["verdict"]=="POSITIVE" else "BOTH_CONDITIONS_REPORTED"))
        return result
    try:
        with patch.object(bridge_campaign,"execute_action",action), patch.object(bridge_campaign,"run_job",preflight), patch.object(sys,"argv",
                [str(CHANNELS/"bridge_campaign.py"),"train",*tail,"--out",str(root/"training")]):
            bridge_campaign.main()
        check(details.get("training_sha256") and (root/"training/device-summary.json").exists(),
              "ordinary worker did not return")
        result=dict(details,status="COMPLETE",attention_sha256=sha(root/"attention.jsonl"),
                    slots_sha256=sha(root/"slot-sources.jsonl"),calibration_reads_sha256=sha(root/"calibration-reads.jsonl"),device_summary_sha256=sha(root/"training/device-summary.json"))
        write(root/"complete.json",result)
        print("ORACLE_COMPLETE",args.condition,sha(root/"complete.json"),flush=True)
    except BaseException as exc:
        if not (root/"failed.json").exists():
            write(root/"failed.json",{"condition":args.condition,"status":"INCOMPLETE","error":repr(exc)})
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition",choices=("O","S"),required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--prior-o",type=Path)
    parser.add_argument("--prior-o-sha256")
    parser.add_argument("training_args",nargs=argparse.REMAINDER)
    args=parser.parse_args()
    check(args.training_args[:1]==["--"],"a literal -- must precede the original train flags")
    run(args,args.training_args[1:])


if __name__=="__main__":
    main()
