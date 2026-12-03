"""One bounded structural train-only replacement scan; never selects by model score."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from config_v3 import CONTRACT_SHA,CLASSES
from data_v3 import group,hard_slot
from evaluation_v3 import event_lags
from audit_train_opportunities import REQUIRED,summarize_events

LIMIT=64
RETAINED=(1,5,10,3,15)
MISSING=((0,True),(0,False),(2,False))
PRIOR_SHA="586cc6c8b0973c84186d6ed0436c89275388ec267af51eb68d2e86d3a462e829"

def evaluate_candidate(index):
    # Same frozen nine denominators; the original eight-group audit stays unchanged.
    g=group("train",index);removed,_=g[1];data,meta=g[3];c=meta["target"]
    valid=data["valid"].astype(bool);present=data["presence"][:,c].astype(bool)
    q=data["query"][:,c].astype(bool);passive=data["passive"][:,c].astype(bool)
    known=data["passive_valid"][:,c].astype(bool)
    removed_absent=removed["valid"].astype(bool)&removed["query"][:,c].astype(bool)&~removed["presence"][:,c].astype(bool)
    counts={"retainedQueryPresent":int((valid&q&present).sum()),
      "retainedQueryAbsent":int((valid&q&~present).sum()),"removedQueryAbsent":int(removed_absent.sum()),
      "passivePositive":int((valid&known&passive).sum()),"passiveNegative":int((valid&known&~passive).sum())}
    s=lambda x:x[None]
    active=q&present;focus=active|passive
    events={"activeOnset":event_lags(s(active),s(active),s(valid)),
      "passiveRise":event_lags(s(passive),s(passive),s(valid),truth_known=s(known)),
      "presenceDisappearance":event_lags(s(present),s(present),s(valid),fall=True),
      "focusRelease":event_lags(s(focus),s(present),s(valid),fall=True,context=s(q))}
    counts.update({k:v["opportunities"] for k,v in events.items()})
    missing=[k for k in REQUIRED if not counts[k]]
    return {"group":index,"seed":meta["seed"],"target":c,"class":CLASSES[c],"hard":meta["hard"],
      "physicalEventCount":len(meta["events"][c]),"knownPassiveWindows":int((valid&known).sum()),
      "counts":counts,"eventCoverage":{k:summarize_events(v) for k,v in events.items()},
      "coversAllRequired":not missing,"missing":missing}

def eligible(row):
    return all(row["counts"].get(key,0)>0 for key in REQUIRED)

def select_candidates(prior_rows,evaluator=evaluate_candidate):
    prior={row["group"]:row for row in prior_rows}
    slots={};used=set();checked=[];skipped=[]
    for index in RETAINED:
        row=prior[index]
        if row["target"]!=index%4 or row["hard"]!=hard_slot(index) or not eligible(row):
            raise ValueError("RETAINED_COVERAGE_BINDING")
        key=(row["target"],row["hard"]);slots[key]=index;used.add(index)
    for index in range(LIMIT):
        key=(index%4,hard_slot(index))
        if key not in MISSING or key in slots:
            skipped.append({"group":index,"reason":"not_missing_or_already_filled"});continue
        reused=index in prior
        row=prior[index] if reused else evaluator(index)
        if row["group"]!=index or row["target"]!=key[0] or row["hard"]!=key[1]:
            raise ValueError("CANDIDATE_BINDING")
        checked.append({"evidence":"original_eight_group_receipt" if reused else "new_train_only_evaluation",**row})
        if eligible(row) and index not in used:
            slots[key]=index;used.add(index)
        if all(key in slots for key in MISSING):break
    missing=[{"target":c,"class":CLASSES[c],"hard":hard} for c,hard in MISSING if (c,hard) not in slots]
    selection=[{"target":c,"class":CLASSES[c],"hard":hard,"group":slots.get((c,hard))}
               for c in range(4) for hard in (True,False)]
    return {"status":"READY_FOR_TRAIN_SMALL_REVIEW" if not missing else "NOT_READY",
      "scanRange":[0,LIMIT-1],"retained":list(RETAINED),"selection":selection,"missingCells":missing,
      "checked":checked,"skipped":skipped,"required":list(REQUIRED),
      "selectionRule":"ascending first eligible per missing class/hard cell, no duplicates, no range expansion",
      "allCheckedDenominatorsRetained":True}

def scan():
    here=Path(__file__).resolve().parent;prior_path=here/"RESULT.opportunities.json";raw=prior_path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=PRIOR_SHA:raise ValueError("PRIOR_RECEIPT_CHANGED")
    prior=json.loads(raw)
    if prior["contractSha256"]!=CONTRACT_SHA:raise ValueError("CONTRACT_BINDING")
    # Reuse only the exactly matching source closure, never unverified old opportunity counts.
    for name,digest in prior["source"].items():
        if hashlib.sha256((here/name).read_bytes()).hexdigest()!=digest:raise ValueError("PRIOR_SOURCE_CHANGED:"+name)
    t=time.perf_counter();result=select_candidates(prior["rows"])
    result.update(scope="train-only structural coverage, not learning or quality acceptance",
      contractSha256=CONTRACT_SHA,priorReceiptSha256=PRIOR_SHA,optimizerUpdates=0,modelForwards=0,
      gpuUsed=False,testGeneratedOrOpened=False,formalTrainingDistributionChanged=False,seconds=time.perf_counter()-t,
      source={n:hashlib.sha256((here/n).read_bytes()).hexdigest() for n in
       ("scan_train_opportunities.py","audit_train_opportunities.py","config_v3.py","contract.json","data_v3.py","frontend_v3.py","evaluation_v3.py")})
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);a=p.parse_args();path=Path(a.out)
    if path.exists():raise FileExistsError("NO_OVERWRITE")
    result=scan()
    with path.open("x",encoding="utf8",newline="\n") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({"status":result["status"],"selection":result["selection"],"missingCells":result["missingCells"],
      "checked":[{"group":r["group"],"counts":r["counts"],"missing":r["missing"],"evidence":r["evidence"]} for r in result["checked"]],
      "seconds":result["seconds"]}))
