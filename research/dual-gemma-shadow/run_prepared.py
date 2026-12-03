"""Run exactly one preregistered shadow cell using the original role's packed interpreter and UUID."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from shadow_contract import check, read, sha


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ready",type=Path,required=True)
    parser.add_argument("--ready-sha256",required=True)
    parser.add_argument("--arm",choices=("A","B"),required=True)
    parser.add_argument("--variant",required=True)
    parser.add_argument("--trial",type=int,required=True)
    parser.add_argument("--mode",choices=("numeric","timing"),required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    ready=args.ready.resolve()
    check(sha(ready)==args.ready_sha256,"wrong prepared return")
    r=read(ready)
    check(r["status"]=="PREPARED_READ_ONLY","invalid prepared return")
    root=ready.parent
    contract=root/"contract.json"
    paths=root/"paths.json"
    check(sha(contract)==r["contract_sha256"] and sha(paths)==r["paths_sha256"],"prepared inputs changed")
    cfg=read(contract)
    key={k:getattr(args,k) for k in ("arm","variant","trial","mode")}
    check(key in cfg["matrix"],"unregistered cell")
    out=args.out.resolve()
    check(not out.exists() and not out.is_relative_to(Path(r["original_run_root"]))
          and not out.is_relative_to(Path(r["bundle"])) and not out.is_relative_to(root), "fresh independent run root required")
    job=Path(r["job"])
    base=Path(r["bundle"])
    check(sha(job)==r["job_sha256"],"original job differs")
    plan=read(job)
    for member in plan["operator_files"].values():
        check(sha(base/member)==plan["files"][member],"original environment constructor differs")
    sys.path.insert(0,str(base/"operator"))
    import cloud_operator
    check(Path(cloud_operator.__file__).resolve()==(base/"operator/cloud_operator.py").resolve(),"wrong environment constructor")
    # This fresh directory is exclusive to the cell. Old paid-run caches and sockets are never written.
    scratch=out.parent/(out.name+"-scratch")
    scratch.mkdir(parents=True,exist_ok=False)
    env=cloud_operator.run_environment([base/p for p in plan["python_paths"]],scratch)
    worker=r["workers"][args.arm]
    env.update(CUDA_VISIBLE_DEVICES=worker["cuda_visible_devices"],HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
               PYTHONUNBUFFERED="1",TEMP=str(scratch),TMP=str(scratch),TMPDIR=str(scratch))
    command=[worker["python"],"-B",str(Path(__file__).with_name("shadow_step.py")),"run","--contract",str(contract),
             "--contract-sha256",r["contract_sha256"],"--paths",str(paths),"--arm",args.arm,"--variant",args.variant,
             "--trial",str(args.trial),"--mode",args.mode,"--out",str(out)]
    return subprocess.call(command,env=env,cwd=base,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))


if __name__=="__main__":
    raise SystemExit(main())
