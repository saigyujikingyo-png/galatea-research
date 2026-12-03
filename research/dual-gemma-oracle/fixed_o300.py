"""Audit or replay the original calibration on one frozen O receiver. No evaluation split or optimizer."""
import argparse
from contextlib import ExitStack, contextmanager
from pathlib import Path
from statistics import median
from unittest.mock import patch

from fixed_o300_records import KIT_SHA, prepare, require, sha, source_kit, wire_data, write


def options():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("verify","run"))
    for name in ("source-kit","plan","index","train","o","s","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--panel",choices=("first-per-kind","remaining","all"),default="first-per-kind")
    p.add_argument("--cpu-fixture",action="store_true")
    p.add_argument("--transformers-wheel",type=Path)
    for name in ("model","decoder","pilot"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--run")
    p.add_argument("--device-class",choices=("rtx-server","gb10"))
    p.add_argument("--expected-uuid")
    p.add_argument("--reserve-mib",type=int,default=12288)
    p.add_argument("--expert-cache-mib",type=int,default=43560)
    p.add_argument("--probe-heads",choices=("first-pair","off"),default="first-pair")
    return p.parse_args()


def board(args):
    import torch
    if args.cpu_fixture:
        require(not args.expected_uuid and not args.device_class,"CPU fixture has no assigned GPU")
        torch.set_num_threads(2)
        return {"device":"cpu"}
    require(torch.cuda.is_available() and torch.cuda.device_count()==1 and args.expected_uuid
            and args.device_class and args.reserve_mib>=12288 and args.expert_cache_mib>0, "assign one supported GPU")
    b=torch.cuda.get_device_properties(0)
    name=b.name.lower()
    cc=[b.major,b.minor]
    require(str(b.uuid).lower().removeprefix("gpu-")==args.expected_uuid.lower().removeprefix("gpu-"),
            "GPU differs from assignment")
    if args.device_class=="rtx-server":
        require("rtx pro 6000" in name and "server" in name and cc==[12,0],"expected RTX PRO 6000 Blackwell Server")
    else:
        require("gb10" in name and cc==[12,1],"expected GB10")
    return {"device":args.device_class,"name":b.name,"uuid":str(b.uuid),"sm":cc}


@contextmanager
def forward_backend(network, fixture):
    if fixture:
        yield {"mode":"tiny CPU fixture"}
        return
    import activation_qdq_fast, native_expert_math, packed_experts_batched
    with activation_qdq_fast.fused_qdq(), packed_experts_batched.batched_execution(network) as audit:
        fused=native_expert_math.block_qdq
        require(fused.__module__==activation_qdq_fast.__name__,"wrong activation QDQ implementation")
        audit["nonempty_fused_qdq_calls"]=0
        def counted(value, scale):
            result=fused(value,scale)
            audit["nonempty_fused_qdq_calls"]+=int(value.numel()>0)
            return result
        with patch.object(native_expert_math,"block_qdq",counted):
            yield audit
    require(audit["forwards"]==audit["batched_forwards"]>0 and audit["nonempty_fused_qdq_calls"]>0
            and audit["backward_calls"]==audit["empty_routes"]==audit["duplicate_fallbacks"]==0,
            "incorrect zero-update backend")


@contextmanager
def loaded_receiver(args, plan, reg, roots, fit, cal, evidence):
    """Restore the original O weights and verify the actual executing math and both role caches."""
    import bridge_fit
    from bridge_campaign import receiver_context, check_cache_runtime
    from packed_pilot import runtime
    from shared_receiver import TextView
    from campaign_plan import canonical

    device_record=board(args)
    origin=roots["O"]
    original_identity=origin["training"]["binding"]["runtime_identity"]
    with ExitStack() as stack:
        net,processor,dev=stack.enter_context(runtime(args,evidence))
        identity=stack.enter_context(receiver_context(args,plan,net,dev,evidence))
        extra={"oracle_condition","oracle_sources","oracle_map_sha256","oracle_fast_operators","original_unrelated_anchor_sender"}
        require(set(original_identity)-extra==set(identity),"runtime identity fields differ from the original receipt")
        for k,v in identity.items():
            if k not in ("worker","compute_capability"):
                require(original_identity.get(k)==v, f"runtime differs in frozen {k}")
        same_runtime=canonical(identity)==origin["terminal"]["comparison_identity"]["registered_receiver_runtime_sha256"]
        require(args.cpu_fixture or identity["compute_capability"]==device_record["sm"], "inconsistent runtime board")
        for cache in (fit,cal):
            check_cache_runtime(cache,identity)
        view=TextView(net.eval())
        adapter=bridge_fit.load_adapter("B",view,dev,origin["checkpoint"],origin["terminal"]["checkpoint_sha256"],reg["plan"])
        adapter.requires_grad_(False)
        require(not any(p.requires_grad for p in net.parameters()), "unfrozen receiver")
        yield net,processor,dev,view,adapter,device_record,identity,same_runtime


def execute(args, plan, reg, roots, fit, cal, keys):
    import json, torch, bridge_fit, campaign_model
    from oracle_attention import measure_forward
    from pilot_inputs import CHOICES
    from pilot_worker import tensor_sha
    from campaign_plan import canonical
    from time import perf_counter
    require(args.run and args.model and args.pilot and (args.cpu_fixture or args.decoder), "missing issued model inputs")
    start=perf_counter()
    origin=roots["O"]
    evidence={}
    scores={name:[] for name in ("O","S","real")}
    exact=0
    max_error=0.
    with ExitStack() as stack:
        log=stack.enter_context((args.out/"rows.jsonl").open("x",encoding="utf-8",buffering=1))
        observations=stack.enter_context((args.out/"sites.jsonl").open("x",encoding="utf-8",buffering=1))
        net,_,dev,view,adapter,device_record,identity,same_runtime=stack.enter_context(
            loaded_receiver(args,plan,reg,roots,fit,cal,evidence))
        def weights():
            return {name:tensor_sha(p.detach().reshape(-1)) for name,p in adapter.named_parameters()}
        before=weights()
        counters={"rows":0,"sites":0}
        stack.enter_context(torch.no_grad())
        audit=stack.enter_context(forward_backend(net,args.cpu_fixture))
        for number,pair in enumerate(keys):
            d, wires, donors=wire_data(cal,roots,pair,view.config.hidden_size,not args.cpu_fixture)
            for name in ("O","S","real"):
                outcomes={}
                used=wires[name].to(dev)
                for cond in ("matched","swapped"):
                    physical_members=[]
                    ordinary=campaign_model.forward
                    def traced(arm,adapt,v,ids,boundary,wire,actual_condition):
                        m=len(physical_members)
                        require(m<2 and arm=="B" and adapt is adapter and v is view and actual_condition==cond,
                                "unexpected real calibration call")
                        j=m if cond=="matched" else 1-m
                        require(tensor_sha(wire[0])==tensor_sha(wires[name][j]),"wrong submitted physical slot")
                        def observe(entry):
                            counters["sites"]+=1
                            observations.write(json.dumps({"pair":pair,"wire":name,"condition":cond,"member":m,
                                "source_member":j,"receiver_checkpoint_sha256":origin["terminal"]["checkpoint_sha256"],
                                **entry},allow_nan=False)+"\n")
                        with ExitStack() as hooks:
                            if args.probe_heads=="first-pair" and number==0:
                                hooks.enter_context(measure_forward(adapter,observe))
                            row,state,e=ordinary(arm,adapt,v,ids,boundary,wire,cond,observe=True)
                        require(e["read_position"]==d["ids"].shape[1]-1 and e["first_affected"]==d["boundary"]
                                and e["sites"]==[6,12,18,24,30] and not e["stock"]
                                and e["observed_maps"]==[(l,e["wire_sha256"]) for l in e["sites"]], "wrong physical reads")
                        physical_members.append(e)
                        return row,state,e
                    with patch.object(campaign_model,"forward",traced):
                        full,_,reads=bridge_fit.pair_rows("B",adapter,view,d,used,cond,dev)
                    require(len(physical_members)==2 and reads==physical_members and torch.isfinite(full).all().item(),
                            "incomplete or nonfinite actual outputs")
                    cand=full[:,list(CHOICES)].float().cpu()
                    outcomes[cond]=bridge_fit.directions(cand,d["targets"])
                    old=origin["cal_rows"][pair]["logits"][cond] if name=="O" else None
                    for m,e in enumerate(reads):
                        j=m if cond=="matched" else 1-m
                        historical=None
                        if old is not None:
                            expected=torch.tensor(old[m],dtype=torch.float32)
                            difference=(expected-cand[m]).abs().max().item()
                            equal=tensor_sha(expected)==tensor_sha(cand[m])
                            exact+=int(equal)
                            max_error=max(max_error,difference)
                            historical={"candidate_equal":equal,"candidate_maxabs":difference,"signed_candidate":old[m]}
                        if name=="real":
                            source=d["source_trace"][j]
                            source_pair,source_event,source_uid=pair,d["events"][j],source["uid"]
                        else:
                            source=donors[name][j]
                            source_pair,source_event,source_uid=roots[name]["map"][pair],source["teacher_event"],source["teacher_uid"]
                        rec={"pair":pair,"kind":d["kind"],"wire":name,"condition":cond,"member":m,"target":d["targets"][m],
                             "event":d["events"][m],"source_member":j,"source_pair":source_pair,"source_event":source_event,
                             "source_uid":source_uid,"question_uid":d["question_trace"]["uid"],
                             "blind_ids_sha256":tensor_sha(d["ids"]),"logits_sha256":tensor_sha(full[m]),
                             "logits_dtype":str(full.dtype),"candidate_ids":list(CHOICES),"candidate":cand[m].tolist(),
                             "receiver_checkpoint_sha256":origin["terminal"]["checkpoint_sha256"],"physical":e,
                             "archived_o_comparison":historical}
                        log.write(json.dumps(rec,allow_nan=False)+"\n")
                        counters["rows"]+=1
                m,s=outcomes["matched"],outcomes["swapped"]
                scores[name].append({"pair":pair,"matched_both":all(x>0 for x in m),
                                     "swapped_both_wrong":all(x<0 for x in s),"strict_flip":all(x>0 for x in m) and all(x<0 for x in s),
                                     "reverse":all(x<0 for x in m) and all(x>0 for x in s),"margin_delta":(sum(m)-sum(s))/4})
        after=weights()
        require(before==after and counters["rows"]==len(keys)*12 and
                counters["sites"]==(60 if args.probe_heads=="first-pair" else 0), "weight mutation or incomplete denominator")
    return {"status":"COMPLETE","elapsed_seconds":perf_counter()-start,"actual_device":device_record,
            "runtime_identity":identity, "same_original_runtime":same_runtime,
            "original_uuid":origin["terminal"]["comparison_identity"]["uuid"],"expert_cache_mib":args.expert_cache_mib,
            "reserve_mib":args.reserve_mib,"adapter_sha256":canonical(before),"actual_updates":0,
            "actual_forwards":counters["rows"],"original_O_candidate_matches":exact,"original_O_candidates_compared":4*len(keys),
            "original_O_candidate_maxabs":max_error,"original_O_candidate_status":("BITWISE_EQUAL" if exact==4*len(keys) else "DIFFERENT"),
            "original_O_full_vocab_comparison":"NOT_REGISTERED_IN_ORIGINAL","archive_rows_substituted":0,
            "site_rows":counters["sites"],"rows_sha256":sha(args.out/"rows.jsonl"),"sites_sha256":sha(args.out/"sites.jsonl"),
            "arithmetic":dict(audit),"pairs":scores,"statistics":{k:{**{field:sum(r[field] for r in vs) for field in
                          ("matched_both","swapped_both_wrong","strict_flip","reverse")},
                          "median_half_margin_delta":median(r["margin_delta"] for r in vs)} for k,vs in scores.items()}}


def main():
    args=options()
    args.out.mkdir(parents=True,exist_ok=False)
    try:
        source_kit(args.source_kit)
        with ExitStack() as stack:
            if args.transformers_wheel:
                from campaign_overlay import training_transformers
                stack.enter_context(training_transformers(args.transformers_wheel))
            plan,reg,roots,fit,cal,kinds,keys=prepare(args)
            base={"scope":"fixture" if args.cpu_fixture else "registered-training-calibration","panel":args.panel,
                  "selected":keys,"original_denominator":len(plan["calibration_pairs"]),"source_manifest_sha256":KIT_SHA,
                  "replay_source_sha256":sha(__file__),"custody_source_sha256":sha(Path(__file__).with_name("fixed_o300_records.py")),
                  "plan_sha256":reg["plan"],"index_sha256":reg["index"],"run":args.run,
                  "originals":{k:{"receipt_sha256":reg[k][0],"calibration_sha256":reg[k][1],
                                  "checkpoint_sha256":v["terminal"]["checkpoint_sha256"]} for k,v in roots.items()}}
            if args.action=="verify":
                width=16 if args.cpu_fixture else 2816
                import json
                from pilot_inputs import CHOICES
                with (args.out/"archive-o.jsonl").open("x",encoding="utf-8") as log:
                    for key in keys:
                        d,_,_=wire_data(cal,roots,key,width,not args.cpu_fixture)
                        orig=roots["O"]
                        for cond in ("matched","swapped"):
                            for member in (0,1):
                                record={**orig["reads"][key,cond,member],"candidate_ids":list(CHOICES),
                                      "candidate":orig["cal_rows"][key]["logits"][cond][member],
                                      "question_uid":d["question_trace"]["uid"],
                                      "observation":"original_post_update_calibration",
                                      "checkpoint_sha256":orig["terminal"]["checkpoint_sha256"]}
                                log.write(json.dumps(record,allow_nan=False)+"\n")
                result={"status":"VERIFIED_INPUTS","actual_forwards":0,"actual_updates":0,
                        "archive_o_sha256":sha(args.out/"archive-o.jsonl"),
                        "archived_O_member_condition_rows_verified":len(keys)*4}
            else:
                result=execute(args,plan,reg,roots,fit,cal,keys)
            write(args.out/"complete.json",{**base,**result})
    except BaseException as error:
        write(args.out/"failed.json",{"status":"INCOMPLETE","error":repr(error)})
        raise


if __name__=="__main__":
    main()
