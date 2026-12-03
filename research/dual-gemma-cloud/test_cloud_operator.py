"""Exercise the real operator, offline pip, model staging, process limits and return transport on CPU."""
import argparse
import base64
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch
import zipfile

import cloud_operator as op
from cloud_stage import MODEL, REVISION, sha

HERE=Path(__file__).resolve().parent


def write(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    if isinstance(data,dict):
        data=json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)
    path.write_bytes(data if isinstance(data,bytes) else data.encode("utf-8"))


def wheel(where):
    members={"operator_fixture/__init__.py":b"VALUE = 7\n",
        "operator_fixture-1.0.dist-info/METADATA":b"Metadata-Version: 2.1\nName: operator-fixture\nVersion: 1.0\n",
        "operator_fixture-1.0.dist-info/WHEEL":b"Wheel-Version: 1.0\nGenerator: local-fixture\nRoot-Is-Purelib: true\nTag: py3-none-any\n"}
    lines=io.StringIO()
    writer=csv.writer(lines,lineterminator="\n")
    for name,body in members.items():
        enc=base64.urlsafe_b64encode(hashlib.sha256(body).digest()).decode().rstrip("=")
        writer.writerow([name,"sha256="+enc,len(body)])
    record="operator_fixture-1.0.dist-info/RECORD"
    writer.writerow([record,"",""])
    members[record]=lines.getvalue().encode()
    where.mkdir(parents=True)
    with zipfile.ZipFile(where/"operator_fixture-1.0-py3-none-any.whl","x") as z:
        for name,data in members.items(): z.writestr(name,data)


def run_cli(root, label, argv, expect=0, executable=None):
    env=os.environ.copy()
    tmp=root/"tmp"
    tmp.mkdir(exist_ok=True)
    env.update(TEMP=str(tmp),TMP=str(tmp),TMPDIR=str(tmp),PYTHONDONTWRITEBYTECODE="1",CUDA_VISIBLE_DEVICES="-1")
    p=subprocess.run([sys.executable,"-B",str(executable or HERE/"cloud_operator.py"),*map(str,argv)],
                     cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                     timeout=160,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    write(root/"logs"/(label+".log"),p.stdout)
    if p.returncode!=expect:
        raise AssertionError((label,p.returncode,expect,p.stdout[-1200:]))
    return p.stdout.decode("utf-8",errors="replace").strip()


def prepare(root, bootstrap_wheel=None):
    bundle=root/"bundle"; bundle.mkdir()
    for f in op.OPERATOR_FILES:
        write(bundle/"operator"/f,(HERE/f).read_bytes())
    source=root/"fixture-official"; source.mkdir()
    wheel(source/"wheels")
    files={"config.json":b"{}", "model-00001-of-00002.safetensors":b"registered-shard-one",
           "model-00002-of-00002.safetensors":b"registered-shard-two","model.safetensors.index.json":b"fixture index"}
    for n,data in files.items(): write(source/n,data)
    h={k:hashlib.sha256(v).hexdigest() for k,v in files.items()}
    fake="import hashlib\nfrom pathlib import Path\nREV="+repr(REVISION)+"\nASSETS="+repr({"config.json":h["config.json"]})+"\nSHARDS="+repr({k:v for k,v in h.items() if k.endswith(".safetensors")})+"\n"
    fake+="expected="+repr(h)+"\n"
    fake+="def inputs_identity(p,*,weights):\n    found={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in Path(p).iterdir()}\n    if found!=expected: raise ValueError('invalid fixture weight identity')\n    return found\n"
    write(bundle/"registry.py",fake)
    write(bundle/"requirements.txt","operator-fixture==1.0\n")
    worker="""import argparse,hashlib,json,os,time
from pathlib import Path
from operator_fixture import VALUE
p=argparse.ArgumentParser()
for name in ('out','model'): p.add_argument('--'+name,type=Path,required=True)
p.add_argument('--units',type=int,required=True)
p.add_argument('--read',type=Path)
p.add_argument('--read-sha')
p.add_argument('--mode',default='normal')
a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False)
if a.mode=='sleep': time.sleep(5)
if a.mode=='fail': raise ValueError('deliberate failure')
if a.read is not None: assert json.loads(a.read.read_bytes())['status']=='COMPLETE' and hashlib.sha256(a.read.read_bytes()).hexdigest()==a.read_sha
assert VALUE==7 and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
weight=(a.model/'model-00001-of-00002.safetensors').read_bytes()
body=b''.join(hashlib.sha256(weight+str(i).encode()).digest() for i in range(a.units))
(a.out/'values.bin').write_bytes(body)
actual=a.units-1 if a.mode=='short' else a.units
(a.out/'complete.json').write_text(json.dumps({'status':'COMPLETE','counts':{'units':actual}}))
"""
    write(bundle/"worker.py",worker)
    def task(name,device,units,measuring):
        return dict(id=name,env="cpu-test",device=device,argv=["{python}","-B","{bundle}/worker.py","--out","{task}/result",
                       "--model","{model}","--units",str(units)],receipt="result/complete.json",equals={"status":"COMPLETE"},
                    artifacts=["result/values.bin"],timeout_seconds=25,
                    work={"class":"fixture-right" if device=="source" else "fixture-left","units":units,
                          "count_path":"counts.units","measure":measuring})
    ts=[task("right-probe","source",2,True),task("left-probe","receiver",2,True)]
    full=[task("right-full","source",4,False),task("left-full","receiver",4,False)]
    for i,t in enumerate(full):
        t["argv"]+=["--read","{out}/tasks/"+ts[i]["id"]+"/result/complete.json","--read-sha","{sha:"+ts[i]["id"]+":result/complete.json}"]
    recipe=dict(schema=op.SCHEMA,scope="cpu_fixture",topology="single-host-two-independent-gpus",
        model=MODEL+"@"+REVISION,model_registry="registry.py",model_environment="cpu-test",stack_id="cpu-test",
        rate_contract="independent-positional-workload-v1",devices={"source":0,"receiver":1},python_paths=[],
        files=sorted(str(f.relative_to(bundle).as_posix()) for f in bundle.rglob("*") if f.is_file()),
        operator_files={n:"operator/"+n for n in op.OPERATOR_FILES},
        environments={"cpu-test":{"requirements":"requirements.txt","versions":{"operator-fixture":"1.0"}}},
        budget={"max_wall_seconds":180,"return_reserve_seconds":5,"pip_total_seconds":90,"pip_command_seconds":60,
                "download_total_seconds":30,"instance_hourly_price":1,"max_cost":1,"currency":"fixture-unit"},
        waves=[ts,full])
    if bootstrap_wheel:
        name="bootstrap/"+bootstrap_wheel.name
        write(bundle/name,bootstrap_wheel.read_bytes())
        recipe["files"].append(name)
        recipe["bootstrap_pip"]=name
    (root/"persist").mkdir()
    return bundle,source,recipe


def case(root,bundle,source,name,spec,expected,rates=()):
    write(root/(name+"-recipe.json"),spec)
    p=root/(name+"-plan.json")
    sd=run_cli(root,name+"-plan",["plan","--recipe",root/(name+"-recipe.json"),"--bundle",bundle,"--out",p])
    assert sha(p)==sd
    args=["run","--bundle",bundle,"--plan",p,"--plan-sha256",sd,"--run",name,"--persist",root/"persist",
          "--elapsed-before-start","0","--fixture-source",source]
    for folder,signature in rates: args+=["--rates-from",folder,signature]
    run_cli(root,name,args,expected)
    job=root/"persist/fixture-runs"/name
    r=op.read(job/"return.json")
    assert r["files"]["signed-plan.json"]["sha256"]==sd
    return sd,args,job,op.read(job/"terminal.json")


def testing(root, bootstrap_wheel=None):
    b,source,original=prepare(root,bootstrap_wheel)
    results={}
    sid,args,job,term=case(root,b,source,"good",original,0)
    assert term["status"]=="COMPLETE" and len(term["tasks"])==4
    assert all(x["actual_units"]==v for x,v in zip(term["tasks"].values(),[2,2,4,4]))
    assert op.read(job/"setup/cpu-test-environment.json")["kind"]=="fresh_install"
    assert op.read(job/"setup/model.json")["cache"]=="validated_download"
    assert op.read(job/"budget-001.json")["status"]=="WITHIN_LIMIT"
    results["offline_real_pip_model_wave_and_budget"]={"return_sha":sha(job/"return.json"),"units":[2,2,4,4]}
    run_cli(root,"duplicate-run",args,1)
    restore=sha(job/"return.json")
    run_cli(root,"seal-repeat",["seal","--job",job,"--plan-sha256",sid])
    assert sha(job/"return.json")==restore
    good_job=job
    archive=root/"return.tar"
    run_cli(root,"export",["export","--job",job,"--return-sha256",restore,"--out",archive])
    run_cli(root,"receiver",["verify-return","--archive",archive,"--return-sha256",restore])
    run_cli(root,"wrong-archive-ticket",["verify-return","--archive",archive,"--return-sha256","0"*64],1)
    results["duplicate_and_return"]={"archive_sha":sha(archive),"return_sha":restore}
    import copy
    bad=copy.deepcopy(original)
    bad["waves"][0][0]["argv"]+=["--mode","short"]
    _,_,job,term=case(root,b,source,"short-receipt",bad,3)
    assert op.read(job/"setup/cpu-test-environment.json")["kind"]=="validated_existing"
    assert op.read(job/"setup/model.json")["cache"]=="verified_existing"
    assert term["tasks"]["right-probe"]["status"]=="FAILED" and term["tasks"]["left-full"]["status"]=="NOT_RUN"
    results["cache_reopen_and_wrong_count"]={"return_sha":sha(job/"return.json")}
    bad=copy.deepcopy(original); bad["waves"]=bad["waves"][1:]
    for t in bad["waves"][0]: t["argv"]=t["argv"][:t["argv"].index("--read")]
    _,_,job,term=case(root,b,source,"no-rate",bad,3)
    assert term["status"]=="STOPPED_BUDGET" and not (job/"tasks").exists()
    results["long_without_rate_rejected"]=sha(job/"return.json")
    prior=copy.deepcopy(bad)
    psha,_,subsequent,real=case(root,b,source,"imported-rate",prior,0,[(good_job,restore)])
    assert real["status"]=="COMPLETE" and len(op.read(subsequent/"imported-rates.json"))==2
    run_cli(root,"offline-bound-budget",["budget","--plan",root/"imported-rate-plan.json","--plan-sha256",psha,
                          "--rates-from",good_job,restore,"--setup-seconds","10","--out",root/"offline-budget.json"])
    assert op.read(root/"offline-budget.json")["status"]=="WITHIN_LIMIT"
    run_cli(root,"offline-no-rate",["budget","--plan",root/"imported-rate-plan.json","--plan-sha256",psha,"--setup-seconds","10"],3)
    run_cli(root,"invalid-outer-rate",["budget","--plan",root/"imported-rate-plan.json","--plan-sha256",psha,"--rates-from",
                                       good_job,"0"*64,"--setup-seconds","10"],1)
    results["signed_prior_and_independent_offline_budget"]=sha(subsequent/"return.json")
    for source_name in ("left-full:result/complete.json","left-probe:../out","left-probe:result/missing"):
        malformed=copy.deepcopy(original)
        malformed["waves"][0][0]["argv"].append("{sha:"+source_name+"}")
        try: op.validate(malformed|{"files":{n:sha(b/n) for n in malformed["files"]}})
        except ValueError: pass
        else: raise AssertionError("unregistered dynamic SHA accepted")
    root_copy=root/"negative-shadow"
    shutil.copytree(good_job/"tasks/right-probe",root_copy/"tasks/right-probe")
    (root_copy/"tasks/right-probe/result/complete.json").write_text('{"status":"COMPLETE","counts":{"units":20}}')
    try: op.render("{sha:right-probe:result/complete.json}",{},root_copy,original)
    except ValueError: pass
    else: raise AssertionError("mutated returned business admitted")
    results["dynamic_sha_real_and_four_negative"]=True
    bad=copy.deepcopy(original); bad["budget"]["max_cost"]=0.0016
    _,_,job,term=case(root,b,source,"cost",bad,3)
    assert term["status"]!="COMPLETE" and term["tasks"]["right-full"]["status"]=="NOT_RUN"
    results["exhausted_cost_rejected"]=sha(job/"return.json")
    bad=copy.deepcopy(original)
    bad["waves"]=bad["waves"][:1]; t=bad["waves"][0][0]; t["timeout_seconds"]=.25
    t["argv"]+=["--mode","sleep"]
    _,_,job,term=case(root,b,source,"timed-out",bad,3)
    g=op.read(job/"tasks/right-probe/program-guard.json")
    assert g["status"]=="TIMEOUT" and g["settled"] is True and g["wall_seconds"]<4
    results["bounded_command"]={"status":g["status"],"settled":g["settled"],"wall_seconds":g["wall_seconds"]}
    source_log=root/"progress.log"
    guard=root/"idle.json"
    run_cli(root,"no-observed-progress",["--seconds","4","--idle-seconds",".4","--progress",source_log,"--receipt",guard,"--fixture","--",
                sys.executable,"-c","import time; time.sleep(2)"],3,HERE/"cloud_guard.py")
    quiet=op.read(guard)
    assert quiet["status"]=="NO_OBSERVED_PROGRESS" and quiet["settled"]
    active=root/"progressing.json"
    c="from pathlib import Path; import sys,time; p=Path(sys.argv[1]); [(p.open('a').write(str(i)),time.sleep(.15)) for i in range(6)]"
    run_cli(root,"observed-progress",["--seconds","4","--idle-seconds",".55","--progress",source_log,"--receipt",active,"--fixture","--",
                sys.executable,"-c",c,source_log],0,HERE/"cloud_guard.py")
    assert op.read(active)["status"]=="EXIT" and source_log.read_text()=="012345"
    results["idle_and_active_progress"]={"silent":quiet["status"],"writing":op.read(active)["status"]}
    bad=copy.deepcopy(original); bad["devices"]={"source":0,"receiver":0}
    try: op.validate(bad | {"files":{n:sha(b/n) for n in bad["files"]}})
    except ValueError: results["same_gpu_refused"]=True
    else: raise AssertionError("duplicate GPU enabled")
    broken=copy.deepcopy(original); broken["waves"]=broken["waves"][:1]
    (b/"requirements.txt").write_text("no-such-distribution-registered==1.0\n")
    _,_,job,term=case(root,b,source,"pip-failure",broken,3)
    assert not (job/"tasks").exists() and op.read(job/"setup/cpu-test-pip-guard.json")["exit_code"]!=0
    results["real_nonzero_pip_failure"]=sha(job/"return.json")
    limited=copy.deepcopy(broken)
    limited["budget"]["pip_command_seconds"]=0.001
    _,_,job,term=case(root,b,source,"pip-wall-cap",limited,3)
    guards=[f for f in (job/"setup").glob("*pip-guard.json")]
    assert not (job/"tasks").exists() and guards and any(op.read(p)["status"]=="TIMEOUT" for p in guards)
    results["real_pip_process_timeout"]=sha(job/"return.json")
    if sys.platform=="linux":
        code="import subprocess,sys; subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],start_new_session=True)"
        probe=root/"detached.json"
        run_cli(root,"detached",["--seconds","4","--receipt",probe,"--",sys.executable,"-c",code],3, HERE/"cloud_guard.py")
        raw=op.read(probe); assert raw["settled"] and raw["status"]=="LEFT_DESCENDANTS"
        results["ended_parent_detached_descendant"]=raw
    results["device_scope"]="CPU fixture only. Paid target and acquired instance count zero."
    op.publish(root/"result.json",results)
    print(json.dumps({"status":"PASS","cases":len(results)-1,"result_sha256":sha(root/"result.json")}))


if __name__=="__main__":
    pa=argparse.ArgumentParser(); pa.add_argument("--evidence",type=Path); pa.add_argument("--bootstrap-wheel",type=Path); opt=pa.parse_args()
    if opt.evidence:
        opt.evidence.mkdir(parents=True,exist_ok=False)
        testing(opt.evidence.resolve(),opt.bootstrap_wheel)
    else:
        with tempfile.TemporaryDirectory() as folder: testing(Path(folder),opt.bootstrap_wheel)
