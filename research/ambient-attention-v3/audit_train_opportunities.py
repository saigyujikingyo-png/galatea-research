"""Train-only structural opportunity audit; no models, fitting or heldout data."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from config_v3 import CONTRACT_SHA,CLASSES
from data_v3 import group
from evaluation_v3 import event_lags

CANDIDATES=(0,4,1,5,2,10,3,15)
REQUIRED=("retainedQueryPresent","retainedQueryAbsent","removedQueryAbsent","passivePositive",
          "passiveNegative","activeOnset","passiveRise","presenceDisappearance","focusRelease")

def summarize_events(result):
    return {k:result[k] for k in ("candidateTransitions","opportunities","excludedEvents",
      "exclusionReasonCounts","rightCensoredEvents","admittedRightCensoredEvents","excludedRightCensoredEvents")}

def audit():
    start=time.perf_counter();rows=[]
    for index in CANDIDATES:
        g=group("train",index)
        removed,rm=g[1];data,meta=g[3];c=meta["target"]
        valid=data["valid"].astype(bool);present=data["presence"][:,c].astype(bool)
        q=data["query"][:,c].astype(bool);passive=data["passive"][:,c].astype(bool)
        known=data["passive_valid"][:,c].astype(bool)
        query_absent_removed=removed["valid"].astype(bool)&removed["query"][:,c].astype(bool)&~removed["presence"][:,c].astype(bool)
        counts={"retainedQueryPresent":int((valid&q&present).sum()),
                "retainedQueryAbsent":int((valid&q&~present).sum()),
                "removedQueryAbsent":int(query_absent_removed.sum()),
                "passivePositive":int((valid&known&passive).sum()),
                "passiveNegative":int((valid&known&~passive).sum())}
        shape=lambda x:x[None]
        active=q&present;focus=active|passive
        events={
          "activeOnset":event_lags(shape(active),shape(active),shape(valid)),
          "passiveRise":event_lags(shape(passive),shape(passive),shape(valid),truth_known=shape(known)),
          "presenceDisappearance":event_lags(shape(present),shape(present),shape(valid),fall=True),
          "focusRelease":event_lags(shape(focus),shape(present),shape(valid),fall=True,context=shape(q))}
        counts.update({k:v["opportunities"] for k,v in events.items()})
        missing=[k for k in REQUIRED if not counts[k]]
        rows.append({"group":index,"seed":meta["seed"],"target":c,"class":CLASSES[c],"hard":meta["hard"],
          "physicalEventCount":len(meta["events"][c]),"knownPassiveWindows":int((valid&known).sum()),
          "counts":counts,"eventCoverage":{k:summarize_events(v) for k,v in events.items()},
          "coversAllRequired":not missing,"missing":missing})
    return {"scope":"train-only original eight candidates; no model/optimizer/GPU/heldout",
      "contractSha256":CONTRACT_SHA,"candidateGroups":list(CANDIDATES),
      "predeclaredCoverageRule":"Each candidate must have a positive denominator for every REQUIRED item; metadata balance alone is insufficient.",
      "required":list(REQUIRED),"rows":rows,"allCandidatesCoverRequired":all(x["coversAllRequired"] for x in rows),
      "optimizerUpdates":0,"gpuUsed":False,"testGeneratedOrOpened":False,"seconds":time.perf_counter()-start,
      "source":{n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest() for n in
       ("audit_train_opportunities.py","config_v3.py","contract.json","data_v3.py","frontend_v3.py","evaluation_v3.py")}}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);a=p.parse_args();path=Path(a.out)
    if path.exists():raise FileExistsError("NO_OVERWRITE")
    result=audit()
    with path.open("x",encoding="utf8",newline="\n") as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({"scope":result["scope"],"seconds":result["seconds"],
      "rows":[{"group":v["group"],"class":v["class"],"hard":v["hard"],"counts":v["counts"],"missing":v["missing"]} for v in result["rows"]]}))
