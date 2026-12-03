"""Issue, run, or compare a read-only shadow of the ordinary Gemma train CLI."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns

from shadow_contract import (check, issue, load_contract, material, now_process, paths,
                             put, read, sha, verify_sources)


def execute(args):
    from shadow_measure import Meter, register_module, replace
    cfg=load_contract(args.contract,args.contract_sha256)
    key={k:getattr(args,k) for k in ("arm","variant","trial","mode")}
    check(key in cfg["matrix"],"run is not in the preregistered matrix")
    proc=now_process()
    p=paths(args.paths)
    material(p,cfg["inputs"])
    baseline=args.variant=="original"
    channels=p["reference"] if baseline else p.get("candidate",p["reference"])
    enrolled=cfg["reference"] if baseline else cfg["candidate"]
    verify_sources(channels,enrolled)
    for role,v in cfg["overlays"].items():
        origin=p["qdq"].with_name("activation_qdq.cu") if role=="qdq_cuda" else p[role]
        check(sha(origin)==v, "operator differs from preregistration: "+role)
    variant=next(v for v in cfg["variants"] if v["id"]==args.variant)
    args.out.mkdir(parents=True,exist_ok=False)
    put(args.out/"started.json",{"key":key,"run":cfg["run"],"contract_sha256":args.contract_sha256,"process":proc})
    try:
        sys.path.insert(0,str(channels))
        os.environ["TOKENIZERS_PARALLELISM"]="false"
        if cfg["threads"]!="inherit":
            os.environ["OMP_NUM_THREADS"]=os.environ["MKL_NUM_THREADS"]=str(cfg["threads"])
        import torch
        if cfg["threads"]!="inherit":
            torch.set_num_threads(cfg["threads"])
            torch.set_num_interop_threads(1)
        if "expected_boards" in cfg:
            from uuid import UUID
            check(torch.cuda.is_available() and torch.cuda.device_count()==1,"select exactly one issued CUDA GPU")
            observed=str(torch.cuda.get_device_properties(0).uuid)
            check(UUID(observed.removeprefix("GPU-"))==UUID(cfg["expected_boards"][args.arm].removeprefix("GPU-")),
                  "selected GPU differs from this arm's enrolled physical board before model load")
        import bridge_campaign
        check(Path(bridge_campaign.__file__).resolve()==(channels/"bridge_campaign.py").resolve(),"shadowed train CLI")
        original=bridge_campaign.execute_action
        meter=Meter(cfg,key,args.out)
        operators={}
        evidence={}
        def action(call,plan,net,processor,device,runtime,identity,started):
            import bridge_fit
            check(Path(bridge_fit.__file__).resolve()==(channels/"bridge_fit.py").resolve(), "unregistered update module")
            if variant["route"]!="stock" or variant["qdq"]:
                check(identity.get("receiver_math",{}).get("expert")=="w4a4-ste" and device.type=="cuda",
                      "correction must be installed before selecting a candidate")
            with contextlib.ExitStack() as stack:
                parent=cfg["initial"][args.arm]
                if parent["mode"]=="checkpoint":
                    native_load=bridge_fit.load_file
                    def load_registered(checkpoint,digest,arm,plan_sha):
                        saved=native_load(checkpoint,digest,arm,plan_sha)
                        check(saved["step"]==parent["step"] and saved["terminal"]=="SEGMENT_COMPLETE"
                              and digest==parent["sha256"],"shadow checkpoint step, SHA or status differs")
                        return saved
                    stack.enter_context(replace(bridge_fit,"load_file",load_registered))
                if variant["route"]!="stock":
                    m=register_module("packed_expert_speed",p["route"],cfg["overlays"]["route"])
                    if variant["route"]=="batched-exact":
                        batched=register_module("packed_experts_batched",p["batched"],cfg["overlays"]["batched"])
                        route=stack.enter_context(batched.batched_execution(net))
                    else:
                        route=stack.enter_context(m.expert_execution(net,variant["route"]))
                    operators["route"]=route
                if variant["qdq"]:
                    import native_expert_math
                    old=native_expert_math.block_qdq
                    m=register_module("activation_qdq_fast",p["qdq"],cfg["overlays"]["qdq"])
                    proof=stack.enter_context(m.fused_qdq())
                    check(native_expert_math.block_qdq is not old and native_expert_math.block_qdq.__module__==m.__name__,
                          "fused_qdq did not install the registered operation")
                    operators["qdq"]={"module_sha256":cfg["overlays"]["qdq"],"symbol":native_expert_math.block_qdq.__qualname__}
                    if isinstance(proof,dict):
                        operators["qdq"]["context"]=proof
                def counts():
                    value={}
                    if variant["route"]!="stock":
                        for name in ("forwards","active_expert_groups","route_table_reads","route_host_reads","joint_builds",
                                     "joint_cache_hits","weight_reloads"):
                            value["route."+name]=int(route[name])
                        if variant["route"]=="batched-exact":
                            for name in ("batched_forwards","backward_calls","duplicate_fallbacks","empty_routes"):
                                value["route."+name]=int(route[name])
                    if variant["qdq"]:
                        kernels=m._load.cache_info()
                        value["qdq.nonempty_dispatches"]=kernels.hits+kernels.misses
                        value["qdq.nvrtc_compiles"]=m._ptx.cache_info().misses
                    return value
                meter.operator_counts=counts
                stack.enter_context(replace(bridge_fit,"update",meter.wrap(bridge_fit.update)))
                result=original(call,plan,net,processor,device,runtime,identity,started)
            if variant["route"]!="stock":
                route_state=operators["route"]
                check(route_state.get("mode")==variant["route"] and route_state.get("forwards",0)>0,
                      "candidate routing did not execute")
            if variant["qdq"]:
                operators["qdq"]["cuda_toolchain"]=m.cuda_toolchain()
                operators["qdq"]["cuda_source_sha256"]=cfg["overlays"]["qdq_cuda"]
            evidence.update(runtime_identity=identity)
            return result
        dest=args.out/"training"
        cli=["train","--out",str(dest),"--arm",args.arm,"--run",cfg["run"],
             "--plan-sha256",cfg["inputs"]["plan"],"--index-sha256",cfg["inputs"]["index"],
             "--stop-after",str(cfg["stop_after"]),"--reserve-mib",str(cfg["reserve_mib"]),
             "--expert-cache-mib",str(cfg["expert_cache_mib"])]
        for name in ("model","plan","index","train","pilot","decoder","sender"):
            cli+=["--"+name,str(p[name])]
        if "wheel" in cfg["inputs"]:
            cli+=["--transformers-wheel",str(p["wheel"])]
        start=cfg["initial"][args.arm]
        if start["mode"]=="checkpoint":
            cli+=["--resume",str(p["checkpoint_"+args.arm]),"--resume-sha256",start["sha256"]]
        if cfg["cpu_fixture"]:
            cli.append("--cpu-fixture")
        before=perf_counter_ns()
        with replace(sys,"argv",[str(channels/"bridge_campaign.py"),*cli]), replace(bridge_campaign,"execute_action",action):
            bridge_campaign.main()
        total=perf_counter_ns()-before
        complete=read(dest/"complete.json")
        planned=list(range(start.get("step",0)+1,cfg["stop_after"]+1))
        check(complete["actual_updates"]==len(meter.steps) and [s["step"] for s in meter.steps]==planned
              and complete["last_step"]==cfg["stop_after"], "registered full update window incomplete")
        check(complete["start_after"]==start.get("step",0) and complete["resume_sha256"]==start.get("sha256")
              and complete["binding"]["arm"]==args.arm and complete["binding"]["run"]==cfg["run"]
              and complete["binding"]["plan_sha256"]==cfg["inputs"]["plan"]
              and complete["binding"]["plan_content_sha256"]==cfg["plan_content_sha256"], "wrong actual training parent")
        check(all(s["signed_batch"]==cfg["schedule"][s["step"]-1] for s in meter.steps),"wrong executed batches")
        check(bool(meter.env) and bool(meter.initial),"initial snapshot unavailable")
        from shadow_contract import canonical
        check(sha(dest/complete["last_checkpoint"])==complete["last_checkpoint_sha256"]
              and sha(dest/"model.pt")==complete["last_checkpoint_sha256"],"ordinary checkpoint alias differs")
        training={"complete":sha(dest/"complete.json"), "device_summary":sha(dest/"device-summary.json"),
                  "checkpoint":complete["last_checkpoint_sha256"], "status":complete["status"],
                  "steps":{str(s):sha(dest/"steps"/f"{s:06d}.json") for s in planned},
                  "proofs":{str(s["step"]):sha(dest/"proofs"/f"{s['step']:06d}.pt") for s in meter.steps if s["proof_enabled"]}}
        put(args.out/"complete.json",{"schema":cfg["schema"]+".run","status":"COMPLETE","key":key,"run":cfg["run"],
            "contract_sha256":args.contract_sha256,"source_commit":enrolled["commit"],"source_tree":enrolled["tree"],
            "source_manifest_sha256":canonical(enrolled["files"]),"harness_sha256":canonical(cfg["harness"]),
            "actual_argv":cli,"process":proc,"environment":meter.env,"runtime":evidence,"candidate":operators,
            "initial":meter.initial,"initial_file":meter.initial_file,"steps":meter.steps,"training":training,
            "cli_wall_ns":total,"cli_scope":("observed train command including observer work" if args.mode=="numeric"
                                            else "train command including per-step state-hash reads outside update timers")})
        print("SHADOW_COMPLETE",sha(args.out/"complete.json"),flush=True)
    except BaseException as exc:
        if not (args.out/"failure.json").exists():
            put(args.out/"failure.json",{"status":"INCOMPLETE","contract_sha256":args.contract_sha256,"key":key,"error":repr(exc)})
        raise


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="action",required=True)
    for name in ("issue","run","compare"):
        p=sub.add_parser(name)
        p.add_argument("--out",type=Path,required=True)
        if name!="compare":
            p.add_argument("--paths",type=Path,required=True)
        if name=="issue":
            p.add_argument("--config",type=Path,required=True)
        else:
            p.add_argument("--contract",type=Path,required=True)
            p.add_argument("--contract-sha256",required=True)
        if name=="run":
            p.add_argument("--arm",choices=("A","B"),required=True)
            p.add_argument("--variant",required=True)
            p.add_argument("--trial",type=int,required=True)
            p.add_argument("--mode",choices=("timing","numeric"),required=True)
        if name=="compare":
            p.add_argument("--receipt",nargs=2,action="append",metavar=("COMPLETE","SHA256"),required=True)
            p.add_argument("--prior-contract",nargs=2,metavar=("CONTRACT","SHA256"))
            p.add_argument("--prior-ready",nargs=2,metavar=("ORIGINAL_PREPARED","SHA256"))
            p.add_argument("--prior-proofs",nargs=2,metavar=("AFTER_RETURN_PROOFS","SHA256"))
            p.add_argument("--only-arm",choices=("A","B"),help="Named partial result for one completed arm")
            p.add_argument("--only-variant",action="append",help="Named candidates for partial return, in addition to original")
    args=ap.parse_args()
    if args.action=="issue":
        issue(args)
    elif args.action=="run":
        execute(args)
    else:
        from shadow_compare import compare
        compare(args)


if __name__=="__main__":
    main()
