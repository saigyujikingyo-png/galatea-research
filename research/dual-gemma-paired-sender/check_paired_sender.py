"""Run the ordinary CLI on the registered 30-layer CPU O fixture, including a fresh-process continuation."""
import argparse, hashlib, json, os, subprocess, sys
from pathlib import Path


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--fixture-root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--interrupt-after",choices=("prepare","training","complete"),default="complete")
    p=parser.parse_args()
    out=p.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    old=p.fixture_root.resolve()
    flags=json.loads((old/"cpu-o-packed-01"/"started.json").read_bytes())["requested_args"]
    get=lambda k: flags[flags.index("--"+k)+1]
    config={k:get(k) for k in ("model","pilot","train","plan","index","sender")}
    bundled=Path(__file__).resolve().parents[2]/"oracle-kit"
    config.update(source_kit=str(bundled if bundled.is_dir() else old/"release-01"/"unpacked"),o=str(old/"cpu-o-packed-01"))
    cf=out/"locations.json"
    if not cf.exists(): cf.write_text(json.dumps(config),encoding="utf-8")
    sc=Path(__file__).with_name("paired_sender.py")
    verified={}
    def ref(path):
        item=out/path/"complete.json"
        return [str(item),sha(item)]
    def call(action,name,extra=(),reject=None):
        folder=out/name
        if not folder.exists():
            cmd=[sys.executable,"-B",str(sc),action,"--out",str(folder),"--config",str(cf),"--run","paired-cpu-01",
                 "--cpu-fixture",*map(str,extra)]
            with (out/(name+".log")).open("xb") as log:
                r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            if bool(r.returncode)!=bool(reject):
                raise RuntimeError(name+" "+(out/(name+".log")).read_text(encoding="utf8",errors="replace")[-2200:])
        path=folder/("failed.json" if reject else "complete.json")
        obj=json.loads(path.read_bytes())
        if reject and reject not in obj["error"]: raise RuntimeError(name+": "+repr(obj))
        verified[name]=sha(path)
        return obj
    for s in ("fit","calibration"):
        call("import",s+"-events",["--split",s])
    train=[]; test=[]
    for s in ("fit","calibration"):
        train+=["--shard",s,*ref(s+"-events")]
    test+=["--shard","calibration",*ref("calibration-events")]
    prepared=call("prepare","fit-prepared",train)
    call("prepare","eval-prepared",["--purpose","eval",*test])
    call("prepare","missing-fit",["--shard","fit",*ref("calibration-events")],reject="different cache parent")
    if p.interrupt_after=="prepare": return
    pref=["--prepared",*ref("fit-prepared")]
    ep=["--eval-prepared",*ref("eval-prepared")]
    for condition in ("task","task_dense"):
        arm=["--condition",condition,*pref]
        first=call("run",condition+"-1",[*arm,"--stop-after","1"])
        last=call("run",condition+"-2",[*arm,"--resume",*ref(condition+"-1")])
        cold=call("reopen",condition+"-cold",[*arm,"--parent",*ref(condition+"-2")])
        assert cold["all_bitwise"] and last["actual_updates"]==1 and len(last["steps"])==2 and first["start_after"]==0
        assert sum(v["nonzero"] for v in json.loads((out/(condition+"-1")/"step-000001.json").read_bytes())["task_gradient_witness"].values())>0
        if p.interrupt_after=="training": continue
        call("eval",condition+"-eval",[*arm,*ep,"--parent",*ref(condition+"-2")])
        score=call("score",condition+"-score",[*arm,*ep,"--parent",*ref(condition+"-2"),"--evaluation",*ref(condition+"-eval")])
        assert score["work_units"]==12 and len(score["anchors"])==4
    if p.interrupt_after=="training": return
    alternate=call("run","dense-uninterrupted",["--condition","task_dense",*pref])
    import torch
    def load(name):
        return torch.load(out/name/"step-000002.pt",weights_only=True,map_location="cpu")
    resumed, straight=load("task_dense-2"),load("dense-uninterrupted")
    def ident(x,y):
        if type(x)!=type(y): return False
        if isinstance(x,torch.Tensor):
            return x.shape==y.shape and x.dtype==y.dtype and torch.equal(x.contiguous().reshape(-1).view(torch.uint8),y.contiguous().reshape(-1).view(torch.uint8))
        if isinstance(x,dict): return x.keys()==y.keys() and all(ident(x[k],y[k]) for k in x)
        if isinstance(x,(list,tuple)): return len(x)==len(y) and all(ident(v,w) for v,w in zip(x,y))
        return x==y
    assert ident(resumed["sender"],straight["sender"]) and ident(resumed["optimizer"],straight["optimizer"])
    assert ident(resumed["rng"],straight["rng"]) and resumed["witness"]==straight["witness"]
    call("run","foreign-parent",["--condition","task_dense",*pref,"--resume",*ref("task-1")],reject="wrong sender training")
    call("score","mixed-eval",["--condition","task_dense",*pref,*ep,"--parent",*ref("task_dense-2"),"--evaluation",*ref("task-eval")],reject="different weights")
    result=call("compare","comparison",["--score",*ref("task-score"),"--score",*ref("task_dense-score")])
    assert result["same_final_dose"] and set(result["common_look_steps"])=={"1","2"}
    crash_driver=out/"interrupt_own_fixture.py"
    crash_driver.write_text("""import os,runpy,sys
from pathlib import Path
marker,entry=sys.argv[1:3]
sys.argv=[entry,*sys.argv[3:]]
assert '--cpu-fixture' in sys.argv
def intercept(frame,event,arg):
    if event=='return' and frame.f_code.co_name=='write_atomic' and Path(frame.f_code.co_filename).name=='bridge_fit.py':
        path=frame.f_locals['path']
        if path.name==marker and path.is_file(): os._exit(89)
sys.path.insert(0,str(Path(entry).parent))
sys.setprofile(intercept)
runpy.run_path(entry,run_name='__main__')
""",encoding="utf8")
    def interrupt(name,marker):
        dest=out/name
        with (out/(name+".log")).open("xb") as log:
            cmd=[sys.executable,"-B",str(crash_driver),marker,str(sc),"run","--out",str(dest),"--config",str(cf),
                 "--run","paired-cpu-01","--condition","task_dense","--cpu-fixture",*pref]
            ret=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        assert ret.returncode==89 and not (dest/"complete.json").exists()
        b=dest/"boundary-000001.json"
        return [str(b),sha(b)]
    safe_parent=interrupt("crash-safe","boundary-000001.json")
    arm=["--condition","task_dense",*pref]
    call("run","recovered",[*arm,"--resume",*safe_parent])
    applied=load("recovered")
    assert all(ident(applied[k],straight[k]) for k in ("sender","optimizer","rng","witness"))
    call("run","duplicate-successor",[*arm,"--resume",*safe_parent],reject="successor already started")
    unknown=interrupt("crash-after-next-start","intent-000002.json")
    call("run","later-intent-refused",[*arm,"--resume",*unknown],reject="later step started")
    for condition,whole in (("task","task-uninterrupted"),("task_dense","dense-uninterrupted")):
        if condition=="task":
            call("run",whole,["--condition",condition,*pref])
        call("reopen",whole+"-cold",["--condition",condition,*pref,"--parent",*ref(whole)])
    cmd=[sys.executable,"-B",str(Path(__file__).with_name("shadow_readback.py")),"--cpu-fixture",
         "--task-run",*ref("task-uninterrupted"),"--task-cold",*ref("task-uninterrupted-cold"),
         "--task-dense-run",*ref("dense-uninterrupted"),"--task-dense-cold",*ref("dense-uninterrupted-cold"),
         "--out",str(out/"two-step-shadow.json")]
    subprocess.run(cmd,check=True,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    end={"two_step_shadow":sha(out/"two-step-shadow.json"),"boundary_recovery_matched_uninterrupted":True,"reused_successor_refused":True,"later_issued_step_refused":True,"scope":"synthetic_CPU_two_step_only","registered_inputs":prepared["splits"]["fit"]["count"],
         "independent_processes":verified,"resume_uninterrupted_state_adam_rng_equal":True,"interventions_reopened":True,
         "model_backbone_updates":0,"formal_gpu_calls":0}
    (out/"verification.json").write_text(json.dumps(end,indent=2,sort_keys=True),encoding="utf8")


if __name__=="__main__":
    main()
