"""CPU acceptance of a two-step paired training return and its two cold reopens."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def load(path, sha, tensor=False):
    check(digest(path)==sha,"wrong return bytes: "+path.name)
    if tensor:
        return torch.load(path,map_location="cpu",weights_only=True)
    return json.loads(path.read_bytes())


def tensor_id(t):
    x=t.detach().cpu().contiguous().reshape(-1)
    return hashlib.sha256(x.view(torch.uint8).numpy().tobytes()).hexdigest()


def measured(values):
    check(values and all(isinstance(v,torch.Tensor) and v.is_floating_point() and torch.isfinite(v).all().item()
                         for v in values),"missing or nonfinite gradient")
    return sum(int(v.count_nonzero()) for v in values)


TRAIN_CODE = "544c9ebbf4c23bc9a4ef0e073ea508fcece601a8ee2c9d4c52d50438248ac7ec"
O300 = "7c62284724362a2482f07f81ce903d0cd6cfc52939035c0249ffbc3b414e04b3"
O2 = "cce9857397b13f79a5908c68c30940a13ffd8604f4996c427b61f04c9f0e8cfd"


def canonical(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def physical_scope(train,saved,fixture,assigned):
    b=saved["binding"]
    check(train["binding"]==b and all(train[k]==b[k] for k in ("o_sha256","source_id","run","condition","prepared_sha256"))
          and b["source_id"]==TRAIN_CODE and b["o_sha256"]==(O2 if fixture else O300)
          and train["format"]=="galatea.paired-sender.training.v1","different training checkpoint, code, O receiver or condition")
    board=b["board"]; runtime=b["runtime"]
    width=16 if fixture else 2816
    check(tuple(saved["sender"]["base.center"].shape)==(width,) and
          saved["witness"]["matched"]["hidden"]["shape"]==[2,2,width] and
          all(saved["witness"][c]["logits"]["shape"]==[2,262144] for c in ("off","zero","matched","swapped")),
          "wrong model dimensions or cold witness")
    needed={"base.queries","base.keys.weight","base.value_down.weight","base.value_up.weight"}
    check(set(saved["sender"])==needed|{"base.center"} and all(t.is_floating_point() and torch.isfinite(t).all().item()
          for t in saved["sender"].values()),"wrong or nonfinite sender parameters")
    if fixture:
        check(board=={"device":"cpu"} and runtime["scope"]=="tiny_cpu_fixture","wrong CPU fixture provenance")
        return width
    check(board["device"] in ("gb10","rtx-server") and isinstance(assigned,str) and
          board["uuid"].lower().removeprefix("gpu-")==assigned.lower().removeprefix("gpu-"),
          "different assigned physical board")
    sm=[12,1] if board["device"]=="gb10" else [12,0]
    worker=runtime["worker"]
    name=board["name"].lower()
    check((("gb10" in name) if sm==[12,1] else ("rtx pro 6000" in name and "server" in name))
          and worker["gpu"]==board["name"] and worker["torch"]==b["torch"]=="2.13.0+cu130"
          and worker["transformers"]=="5.22.2" and worker["cuda"]=="13.0"
          and runtime["scope"]=="full_26b_research" and runtime["compute_capability"]==board["sm"]==sm
          and runtime["vllm"]=="0.32.0" and runtime["receiver_math"]=={"cache":"vllm-modelopt","expert":"w4a4-ste","language":"combined"}
          and runtime["decoder_sha256"]=="691d7ec32ff4c09c3ec40244778e9abdf4b4d018957bf0681e6b0e05425ad376"
          and canonical(runtime["math_sources"])=="b8202261598312094e7b6ad0a9b418d6d2af9ba25f435994163cd36f1ad0882e"
          and canonical(runtime["native_sources"])=="cf518145fd6cb17c17392880856404f62128f1a8898fac2a1281cba44ea06710"
          and canonical(runtime["verified_model_files"])=="b2099a4ebc145ba508a125c9eea2b58cf71c358d27f49ffea4a2dab83a772be5",
          "different physical receiver, software or checkpoint assets")
    return width


def inspect(condition, train_ref, cold_ref, allow_fixture, assigned):
    path,external=train_ref
    path=Path(path)
    train=load(path,external)
    fixture=train["fixture"]
    check(fixture is allow_fixture and train["condition"]==condition and train["start_after"]==0
          and train["last_step"]==train["actual_updates"]==2 and set(train["steps"])=={"1","2"}
          and train["receiver_updates"]==train["backbone_updates"]==0
          and train["status"] in ("SEGMENT_COMPLETE","TRAINING_COMPLETE"),"wrong shadow scope or dose")
    check(fixture or (train["panel"]=="twelve" and
          train["o_sha256"]=="7c62284724362a2482f07f81ce903d0cd6cfc52939035c0249ffbc3b414e04b3"),"wrong physical receiver")
    saved=load(path.parent/train["checkpoint"],train["checkpoint_sha256"],True)
    width=physical_scope(train,saved,fixture,assigned)
    terminal_path=path.parent/"boundary-000002.json"
    check(terminal_path.is_file() and json.loads(terminal_path.read_bytes())==train,"numbered boundary differs from emitted completion")
    cold=load(Path(cold_ref[0]),cold_ref[1])
    check(cold["status"]=="EXACT_REOPEN" and cold["all_bitwise"] and cold["step"]==2 and cold["condition"]==condition
          and cold["parent_sha256"]==external and cold["run"]==train["run"] and cold["actual_updates"]==0
          and cold["expected"]==cold["observed"]==saved["witness"],"cold intervention mismatch")
    b=train["binding"]
    check(saved["binding"]==b and saved["step"]==2 and saved["step_receipts"]==train["steps"]
          and saved["parameter_sha256"]=={n:tensor_id(v) for n,v in saved["sender"].items()}
          and any(b["initialized"][n]!=saved["parameter_sha256"][n] for n in saved["parameter_sha256"]),
          "missing sender update/ancestry")
    check(saved["optimizer"]["state"] and all(int(s["step"])==2 for s in saved["optimizer"]["state"].values()),
          "wrong optimizer clock")
    ids=[]; reports=[]; first_wires=None
    for number in (1,2):
        p=load(path.parent/f"step-{number:06d}.json",train["steps"][str(number)])
        proof=load(path.parent/f"proof-{number:06d}.pt",p["proof_sha256"],True)
        pairs=p["pairs"]; anchors=p["anchors"]
        check(p["step"]==number and p["condition"]==condition and len({r["pair"] for r in pairs})==len(pairs)==len(proof["pairs"])==6
              and len({r["anchor"] for r in anchors})==len(anchors)==len(proof["anchors"])==4,"wrong ordinary macro")
        all_ids=[]
        wires=[]
        params={k for k in saved["sender"] if k!="base.center"}
        for key in ("task_only_first_pair_parameter_grads","all_sender_grad_before_clip"):
            check(set(proof[key])==params and all(proof[key][name].shape==saved["sender"][name].shape
                  and proof[key][name].dtype==saved["sender"][name].dtype for name in params),"wrong sender gradient dimensions")
        for r,e in zip(pairs,proof["pairs"],strict=True):
            check(tuple(e["wire"].shape)==tuple(e["task_wire_grad"].shape)==(2,8,width)
                  and e["wire"].dtype==e["task_wire_grad"].dtype==torch.bfloat16,"wrong task wire/gradient dimensions")
            check(r["pair"]==e["pair"] and len(r["events"])==len(set(r["input_uids"]))==2
                  and all(e["wire"][j].shape[0]==8 and rd["wire_sha256"]==tensor_id(e["wire"][j]) and
                          not rd["stock"] and rd["condition"]=="matched" and rd["sites"]==[6,12,18,24,30] and rd["caps"]==[1.]*5
                          for j,rd in enumerate(r["reads"])) and len(r["reads"])==2,"wrong physical bridge reads")
            check(math.isfinite(r["ce"]) and math.isfinite(r["margin_loss"])
                  and all(math.isfinite(z) for member in r["candidate_logits"] for z in member),"nonfinite task")
            required=("half_difference","common")
            check(all((k in r)==(condition=="task_dense") for k in required) and
                  all(math.isfinite(r[k]) and r[k]>=0 for k in required if k in r),"wrong dense objective")
            all_ids.append((r["pair"],r["events"],r["targets"],r["input_uids"]))
            wires.append(tensor_id(e["wire"]))
        for j,(r,e) in enumerate(zip(anchors,proof["anchors"],strict=True)):
            k,m=(j+1)%6,j%2
            actual=proof["pairs"][k]["wire"][m:m+1]
            check(r["pair"]==pairs[k]["pair"] and (r["event"],r["input_uid"])==(pairs[k]["events"][m],pairs[k]["input_uids"][m])
                  and tuple(e["wire"].shape)==tuple(e["kl_wire_grad"].shape)==(1,8,width)
                  and e["wire"].dtype==e["kl_wire_grad"].dtype==torch.bfloat16 and tensor_id(e["wire"])==tensor_id(actual),
                  "anchor did not consume the registered member wire of this update")
            check((r["anchor"],r["event"])==(e["anchor"],e["event"]) and
                  r["read"]["condition"]=="unrelated" and not r["read"]["stock"] and math.isfinite(r["kl"])
                  and r["read"]["wire_sha256"]==tensor_id(e["wire"]) and r["read"]["sites"]==[6,12,18,24,30]
                  and r["read"]["caps"]==[1.]*5,
                  "wrong open anchor")
        wg=measured([e["task_wire_grad"] for e in proof["pairs"]])
        ag=measured([e["kl_wire_grad"] for e in proof["anchors"]])
        first=proof["task_only_first_pair_parameter_grads"]
        task=measured(list(first.values()))
        full=measured(list(proof["all_sender_grad_before_clip"].values()))
        check(wg==p["task_wire_nonzero"]>0 and task>0 and full>0 and
              all(tensor_id(v)==p["task_gradient_witness"][n]["sha256"] for n,v in first.items()),"insufficient task backprop")
        if number==1: first_wires=wires
        ids.append([all_ids,[(r["anchor"],r["event"],r["input_uid"]) for r in anchors]])
        reports.append({"step":number,"physical_pairs":6,"open_anchors":4,"task_wire_nonzero":wg,"anchor_wire_nonzero":ag,
                        "first_pair_task_parameter_nonzero":task,"all_sender_grad_nonzero":full,"seconds":p["seconds"]})
    if not fixture:
        ops=train["operators"]
        check(ops["forwards"]==ops["batched_forwards"]>0 and ops["backward_calls"]>0 and
              ops["duplicate_fallbacks"]==0 and ops["nonempty_fused_qdq_calls"]>0,"missing registered compute path")
    return train,ids,first_wires,reports


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for tag in ("task","task-dense"):
        for what in ("run","cold"):
            p.add_argument("--"+tag+"-"+what,nargs=2,required=True,metavar=("FILE","SHA"))
    p.add_argument("--cpu-fixture",action="store_true")
    p.add_argument("--expected-boards",nargs=2,metavar=("TASK_UUID","DENSE_UUID"))
    p.add_argument("--prepared",nargs=2,metavar=("FILE","SHA"))
    p.add_argument("--config",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1)
    boards=a.expected_boards or [None,None]
    x=inspect("task",a.task_run,a.task_cold,a.cpu_fixture,boards[0])
    y=inspect("task_dense",a.task_dense_run,a.task_dense_cold,a.cpu_fixture,boards[1])
    if not a.cpu_fixture:
        check(a.config and a.prepared and a.expected_boards,"need registered physical preparation and both assigned UUIDs")
        check(a.prepared[1]==x[0]["prepared_sha256"]==y[0]["prepared_sha256"],"different registered preparation")
        pr=load(Path(a.prepared[0]),a.prepared[1])
        paths=json.loads(a.config.read_bytes())
        plan=load(Path(paths["plan"]),"51c6faefc2e17b25ff2c08409f5505df117069400793e2b761f00101aaa9eccb")
        sub=load(Path(paths["fit12"]),"5209aad9663b4836241ea04c545260d05d203289825809cb210dfda9ae647beb")
        check(pr["panel"]=="twelve" and not pr["fixture"] and pr["purpose"]=="train" and pr["status"]=="PREPARED"
              and pr["run"]==x[0]["run"]==y[0]["run"] and pr["source_id"]==TRAIN_CODE and pr["o_sha256"]==O300
              and pr["index_sha256"]==sub["index_sha256"] and pr["plan_sha256"]==sub["plan_sha256"]
              and pr["initial_sha256"]==plan["sender_sha256"] and pr["loss"]==x[0]["binding"]["loss"],
              "different registered physical shadow plan")
        source=pr["splits"]["fit"]; rights={}
        for path,d in source["shards"]:
            r=load(Path(a.prepared[0]).parent/path,d)
            check(r["index_sha256"]==pr["index_sha256"] and r["split"]=="fit" and not r["fixture"]
                  and r["import_sha256"] in ("bdbef30f54d16465b18605b34852bc8ff99bc9583c95fdbda695ba93a0b16177",
                                             "e02a108cd0dba1bfdc394c875cb619ce9e2823e012a65fc14c37d0e34bdc9ec3")
                  and rights.keys().isdisjoint(r["events"]),"different authorized native capture")
            rights.update(r["events"])
        check(len(rights)==24 and set(rights)==set(source["requests"]),"missing signed physical right inputs")
        for train,ids,_,_ in (x,y):
            for j,(cases,anchors) in enumerate(ids):
                check([c[0] for c in cases]==sub["batches"][j] and [v[0] for v in anchors]==plan["batches"][j]["anchors"],
                      "wrong six source pairs or four original anchors")
                for pair,events,targets,uids in cases:
                    check(all(rights[e]["pair"]==pair and rights[e]["member"]==i and rights[e]["uid"]==uids[i]
                          and source["requests"][e]["target"]==targets[i] for i,e in enumerate(events)),
                          "different issued physical source UID or target")
    else:
        check(not a.expected_boards,"fixture has no physical GPU assignment")
    check(x[1]==y[1] and x[2]==y[2] and all(x[0][k]==y[0][k] for k in
          ("run","panel","fixture","prepared_sha256","source_id","o_sha256")) and
          all(x[0]["binding"][k]==y[0]["binding"][k] for k in
              ("initialized","loss","reserve_mib","expert_cache_mib","sender_device","sender_threads","torch")),
          "unpaired data, first-step slots, initial weights or settings")
    result={"status":"MECHANICS_OBSERVED","fixture":a.cpu_fixture,"scope":"two ordinary paired updates per condition",
            "timing_eligibility":"measure on same assigned card in a separate timed experiment",
            "sources":dict(task=a.task_run[1],task_dense=a.task_dense_run[1],task_cold=a.task_cold[1],dense_cold=a.task_dense_cold[1]),
            "boards":[s[0]["binding"]["board"] for s in (x,y)],"steps":{"task":x[3],"task_dense":y[3]},
            "common_initial_member_wires":12,"training_site_field":"configured sites and actual endpoint wire VJP","strict_family_evaluation_pairs":0}
    with a.out.open("x",encoding="utf8") as f: json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False)


if __name__=="__main__":
    main()
