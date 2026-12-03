"""Run the event-only sender through an actual, frozen O receiver and its registered cache."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("import","prepare","run","reopen","eval","score","compare"))
    p.add_argument("--config",type=Path,required=True,help="paths only; registered identities are checked independently")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--run",required=True)
    p.add_argument("--condition",choices=("task","task_dense"))
    p.add_argument("--purpose",choices=("train","eval"),default="train")
    p.add_argument("--panel",choices=("full","twelve"),default="full")
    p.add_argument("--split",choices=("fit","calibration","dev"))
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--count",type=int)
    p.add_argument("--selection",nargs=2,metavar=("JSON","SHA"),help="explicit ordered list of whole pair IDs for one imported shard")
    group=p.add_mutually_exclusive_group()
    group.add_argument("--import-native",type=Path)
    group.add_argument("--import-common",nargs=2,metavar=("COMPLETE","SHA"))
    p.add_argument("--import-sha256")
    p.add_argument("--shard",nargs=3,action="append",default=[],metavar=("SPLIT","RECEIPT","SHA"))
    for name in ("prepared","eval-prepared","resume","parent","evaluation"):
        p.add_argument("--"+name,nargs=2,metavar=("JSON","SHA"))
    p.add_argument("--score",nargs=2,action="append",default=[],metavar=("JSON","SHA"))
    p.add_argument("--stop-after",type=int)
    p.add_argument("--cpu-fixture",action="store_true")
    p.add_argument("--expected-uuid")
    p.add_argument("--device-class",choices=("gb10","rtx-server"))
    p.add_argument("--reserve-mib",type=int,default=12288)
    p.add_argument("--expert-cache-mib",type=int,default=43560)
    a=p.parse_args()
    config=json.loads(a.config.read_bytes())
    for name in ("source_kit","plan","index","o","sender","train","dev","model","pilot","decoder","transformers_wheel","fit12","original_materials"):
        v=config.get(name)
        setattr(a,name,None if v is None else Path(v))
    if not a.run.strip():
        raise ValueError("empty trial identity")
    tree=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(tree/"dual-gemma-oracle"))
    from fixed_o300_records import source_kit,write
    source_kit(a.source_kit)
    # Use two original M1 source modules. All production physics/mathematics still come from the verified O source kit.
    m1=tree/"dual-gemma-channels"
    import importlib.util
    def install(name):
        spec=importlib.util.spec_from_file_location(name,m1/(name+".py"))
        mod=importlib.util.module_from_spec(spec)
        sys.modules[name]=mod
        spec.loader.exec_module(mod)
    a.out.mkdir(parents=True,exist_ok=False)
    try:
        with ExitStack() as scope:
            if a.transformers_wheel:
                from campaign_overlay import training_transformers
                scope.enter_context(training_transformers(a.transformers_wheel))
            for module_name in ("sender_module","sender_distill"):
                install(module_name)
            if a.import_common:
                install("sender_recapture_custody")
            import torch
            torch.set_num_threads(1)
            from paired_run import fit, inputs, layouts, open_base, prepare, signed
            from paired_eval import compare, eval_or_score, reopen
            from paired_rights import capture_shard
            from campaign_plan import DEV, TRAIN, raw_index
            from pilot_inputs import require
            if a.action=="compare":
                result=compare(a.score)
            else:
                if a.action=="import":
                    from types import SimpleNamespace
                    from fixed_o300_records import REGISTRATIONS
                    from campaign_plan import read
                    reg=REGISTRATIONS["fixture" if a.cpu_fixture else "physical"]
                    base=SimpleNamespace(reg=reg,plan=read(a.plan,reg["plan"]))

                    require(a.split is not None and (a.import_common or a.import_native is not None or a.cpu_fixture),"missing native return")
                    split=a.split
                    from bridge_campaign import indexed
                    if a.original_materials and split == "fit" and not a.cpu_fixture:
                        from campaign_cache import Cache
                        from sender_distill import FULL_PLAN
                        cache=Cache(a.original_materials/"source",a.original_materials/"receiver",
                                   "3ea5698f14233923fa8381af639e0f1bf3ecc532d5af7768f8db306903f76e12",
                                   "e58f20ac0e5c2cc6d12c929d997082b6c57490d73bf016a944a960e7a9b91a12",base.plan,FULL_PLAN,"fit")
                    else:
                        cache=indexed(a.index,reg["index"],base.plan,reg["plan"],split)
                    raw,_=raw_index(a.dev if split=="dev" else a.train, DEV if split=="dev" else TRAIN)
                    keys=base.plan["splits"][split]["pairs"]
                    if a.selection:
                        _,keys_selected=signed(a.selection)
                        require(isinstance(keys_selected,list) and set(keys_selected)<=set(keys) and
                                len(keys_selected)==len(set(keys_selected)),"unknown or duplicate selected pair")
                        keys=keys_selected
                    count=len(keys)-a.start if a.count is None else a.count
                    require(0<=a.start<len(keys) and count>0 and a.start+count<=len(keys),"invalid capture shard")
                    result=capture_shard(a,base.plan,cache,raw,keys[a.start:a.start+count],base.reg["index"])
                elif a.action=="prepare":
                    result=prepare(a,open_base(a))
                else:
                    base=open_base(a)
                    require(a.condition in ("task","task_dense"),"missing experiment condition")
                    prepared,stores=inputs(a,base,a.prepared,"train")
                    if a.action=="run":
                        result=fit(a,base,prepared,stores)
                    elif a.action=="reopen":
                        result=reopen(a,base,prepared,stores)
                    else:
                        result=eval_or_score(a,base)
            write(a.out/"complete.json",result)
            if result["status"]=="DIFFERENT_REOPEN":
                return 2
    except BaseException as exc:
        write(a.out/"failed.json",{"status":"INCOMPLETE","action":a.action,"run":a.run,"error":repr(exc)})
        raise
    return 0


if __name__=="__main__":
    raise SystemExit(main())
