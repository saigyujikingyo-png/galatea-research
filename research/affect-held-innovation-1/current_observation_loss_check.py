"""Root-supervised H8 check for the current-observation loss. No optimizer or child launcher."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIELDS = ("h", "mu", "tau", "initialized", "elapsed_since_observation_ms")
CAP = {"construct": 2, "step": 14, "backward": 1, "optimizer": 0}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def write(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, sort_keys=True, allow_nan=False, separators=(",", ":"))
        handle.write("\n"); handle.flush(); os.fsync(handle.fileno())


def snapshot_state(state):
    return {name: getattr(state,name).detach().clone() for name in FIELDS}


def reject(function, code):
    try:
        function()
    except ValueError as error:
        require(str(error) == code, "unexpected rejection: "+str(error))
    else:
        raise AssertionError("expected "+code)


def fixture(torch):
    x = torch.zeros(2,3,48)
    def set_values(row,index,values,ages=None):
        for slot,value in values.items():
            x[row,index,slot] = value; x[row,index,16+slot] = 1
        for slot,value in (ages or {}).items():
            x[row,index,32+slot] = value
    for row in (0,1):
        set_values(row,0,{0:.4,1:.6,5:-.2,12:.7})
    set_values(0,1,{0:.8,1:.1,5:.9},{5:.5})
    set_values(1,1,{0:.4,1:.4,5:-.4,12:.2})
    set_values(0,2,{0:.2,1:.8,5:.4,12:.3},{1:.2})
    set_values(1,2,{0:.3,12:.9},{12:.1})
    reset = torch.zeros(2,3,dtype=torch.bool); reset[1,1] = True
    elapsed = torch.tensor([[0.,1000.,2000.],[0.,1000.,2000.]])
    return x,reset,elapsed


def checks(root,deadline,exp,k,torch,calls):
    x,reset,elapsed = fixture(torch)
    models = [calls("construct", "fresh-"+str(c), lambda c=c: exp.fresh_model(8,
              coalesced_checks=c,continuous_innovation=True)) for c in (False,True)]
    initial = k.snapshot(models[0])
    require(all(torch.equal(initial[n],v) for n,v in k.snapshot(models[1]).items()),"same native tensors")
    logit = math.log((20000.-1000.)/(3600000.-20000.))
    with torch.no_grad():
        for model in models:
            for parameter in model.parameters():
                parameter.zero_()
            model.input.bias.fill_(.2); model.target.bias.fill_(.6); model.rate.bias.fill_(logit)
            model.head.weight[:,0] = .25
    parameters = [k.snapshot(model) for model in models]
    def native_step(model,inputs,state,dt,label,**kwargs):
        before = {"inputs":inputs.detach().clone(),"dt":dt.detach().clone(),**snapshot_state(state)}
        rng = torch.get_rng_state().clone()
        result = calls("step",label,lambda:model.step(inputs,state,dt,**kwargs))
        after = {"inputs":inputs,"dt":dt,**snapshot_state(state)}
        require(all(torch.equal(before[name],after[name]) for name in before),"input/state mutation")
        require(torch.equal(rng,torch.get_rng_state()),"step RNG mutation")
        return result
    traces,states,losses,metrics = [],[],[],[]
    # Constant-coefficient scalar reference uses no model/submodule/helper forward.
    encoded,mu = math.tanh(.2),math.tanh(.6)
    def p0(seconds):
        hidden = encoded+(mu-encoded)*(-math.expm1(-seconds/20.))
        return 1/(1+math.exp(-.25*hidden))
    expected_sse = [(p0(1)-.8)**2+(p0(3)-.2)**2+(p0(2)-.3)**2,
                    (p0(1)-.1)**2,(p0(3)-.7)**2,(p0(3)-.3)**2]
    for number,model in enumerate(models):
        state=model.initial(2); trace=[]; current_states=[]
        terms=exp.current_observation_terms(None,x[:,0])
        for index in range(3):
            state=state.reset(reset[:,index])
            prediction,state,current=native_step(model,x[:,index],state,elapsed[:,index],
                                                 "current/%d/%d"%(number,index),return_current=True)
            state.h.retain_grad(); current_states.append(state)
            require(current is not None and current["prediction"].requires_grad,"connected current readout")
            if index == 0:
                require(not bool(current["initialized"].any()),"first preinitialized false")
            if index == 1:
                require(current["initialized"].tolist() == [True,False],"reset preinitialized semantics")
                require(abs(float(current["prediction"][0,0].detach())-p0(1)) < 2e-6,"causal current hMinus")
                require(abs(float(exp.e.normalized(prediction)[0,0].detach())-p0(1)) > .005,"current differs from15s forecast")
                empty=exp.current_observation_terms(current,x[:,index],included=False)
                require(exp.current_observation_metrics(empty)["mse"] is None and
                        float(exp.current_observation_loss_value(empty)) == 0.,"empty denominator null/zero")
            new=exp.current_observation_terms(current,x[:,index],included=index>=1)
            terms=tuple(a+b for a,b in zip(terms,new))
            trace.append({"prediction":prediction.detach().clone(),**snapshot_state(state)})
        require(terms[1].tolist() == [3,1,1,1],"exact eligible scalar counts")
        require(max(abs(a-b) for a,b in zip(terms[0].detach().tolist(),expected_sse)) < 2e-6,"analytic per-slot SSE incl signed5")
        losses.append(exp.current_observation_loss_value(terms)); metrics.append(exp.current_observation_metrics(terms))
        traces.append(trace); states.append(current_states)
    # Ordinary default calls reproduce exactly the same trajectory. No extra reference forward.
    with torch.no_grad():
        for number,model in enumerate(models):
            state=model.initial(2)
            for index in range(3):
                state=state.reset(reset[:,index])
                prediction,state=native_step(model,x[:,index],state,elapsed[:,index],"default/%d/%d"%(number,index))
                actual={"prediction":prediction,**snapshot_state(state)}
                require(all(torch.equal(actual[name],traces[number][index][name]) for name in actual),"default bitwise parity")
            quiet,state,current=native_step(model,torch.zeros_like(x[:,0]),state,torch.full((2,),1000.),
                                             "quiet/"+str(number),event=False,return_current=True)
            require(current is None,"quiet supplies no current target")
            empty=exp.current_observation_metrics(exp.current_observation_terms(current,x[:,0]))
            require(empty["scalarCount"] == 0 and empty["mse"] is None,"quiet denominator")
    for a,b in zip(traces[0],traces[1]):
        require(all(torch.equal(a[name],b[name]) for name in a),"standard/coalesced exact")
    calls("backward","one-current-loss-backward",lambda:(losses[0]+losses[1]).backward())
    for number,model in enumerate(models):
        require(model.head.weight.grad is not None and bool((model.head.weight.grad != 0).any()),"head gradient")
        require(model.innovation_K.grad is not None and bool((model.innovation_K.grad != 0).any()),"historical K gradient")
        require(states[number][-1].h.grad is None,"last correction must not affect same-event L0")
        require(states[number][1].h.grad is not None and bool((states[number][1].h.grad != 0).any()),"earlier state gradient retained")
        require(all(torch.equal(parameters[number][n],v) for n,v in k.snapshot(model).items()),"no parameter updates")
    for (name,a),(_,b) in zip(models[0].named_parameters(),models[1].named_parameters()):
        require((a.grad is None)==(b.grad is None),"gradient None structure "+name)
        if a.grad is not None:
            require(bool(torch.isfinite(a.grad).all()) and torch.equal(a.grad,b.grad),"finite/equal gradients "+name)
    # Pure metadata: no additional model/step call, including invalid flags.
    j=exp.plan("cpu",continuous_innovation=True,coalesced_checks=True)
    kval=exp.plan("cpu",continuous_innovation=True,coalesced_checks=True,current_observation_loss=True)
    require(kval["arms"] == ["K"] and kval["currentObservationWeight"] == .25 and
            kval["currentObservationSlots"] == [0,1,5,12],"K metadata")
    require(j == exp.plan("cpu",continuous_innovation=True,coalesced_checks=True,current_observation_loss=False),"J default unchanged")
    for name in ("epochs","updatesPerArm","selectionEpochs","batchSize","seed","maxSeconds"):
        require(j[name] == kval[name],"unchanged recipe "+name)
    for bad in (0,1,None,"true"):
        reject(lambda bad=bad:exp.plan("cpu",continuous_innovation=True,current_observation_loss=bad),"CURRENT_OBSERVATION_LOSS")
    reject(lambda:exp.plan("cpu",current_observation_loss=True),"CURRENT_LOSS_REQUIRES_J")
    rows=[]
    for row in range(2):
        rows.append({"burnIn":1,"events":[{"mask":x[row,i,16:32].tolist(),"ageMs":x[row,i,32:].tolist(),
                         "reset":bool(reset[row,i])} for i in range(3)]})
    require(exp.expected_current_counts(rows) == [3,1,1,1],"independent metadata count")
    # Unequal denominators expose accidental averaging of batch means without a forward.
    merged=exp.merge_current_metrics([metrics[0],exp.current_observation_metrics(exp.current_observation_terms(None,x[:,0]))])
    require(merged["scalarCount"] == 6 and merged["mse"] == metrics[0]["mse"],"global SSE/count reduction")
    require(time.monotonic()<deadline,"cooperative deadline")
    return {"pass":True,"currentObservation":metrics,"expectedScalarCount":6,"expectedPerSlotCounts":[3,1,1,1],
        "analyticSse":expected_sse,"nativeDefaultMaxAbs":0.,"standardCoalescedMaxAbs":0.,
        "historyKGradientMaxAbs":float(models[0].innovation_K.grad.abs().max()),
        "headGradientMaxAbs":float(models[0].head.weight.grad.abs().max()),"lastCorrectedStateGradient":None,
        "optimizerUpdates":0,"finiteDifferences":0,"modelClasses":[type(m).__name__ for m in models],
        "formalH600":"NOT_RUN","fixedJDiagnostic":"NOT_RUN"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root",required=True);parser.add_argument("--deadline-monotonic",type=float,required=True)
    args=parser.parse_args();root=Path(args.evidence_root).resolve()
    require(root.is_dir() and root != ROOT and ROOT not in root.parents,"external evidence root")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "-1","CPU only")
    for key in ("TEMP","TMP","TMPDIR"):
        require(Path(os.environ[key]).resolve() == root/"temp","temporary binding")
    write(root/"current-loss.once",{"pid":os.getpid(),"retry":"NONE"})
    index=json.loads((root/"INDEX.json").read_text(encoding="utf-8"))
    for path,expected in index["sourceSha256"].items():
        require(hashlib.sha256((ROOT/path).read_bytes()).hexdigest() == expected,"source changed")
    require(time.monotonic()<args.deadline_monotonic,"deadline before import")
    spec=importlib.util.spec_from_file_location("current_loss_check_experiment",HERE/"experiment.py")
    exp=importlib.util.module_from_spec(spec);spec.loader.exec_module(exp)
    import kernel as k
    torch=exp.torch;torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    require(not torch.cuda.is_available(),"CUDA unavailable")
    counts={"attempted":dict.fromkeys(CAP,0),"completed":dict.fromkeys(CAP,0),"inflight":None}
    with (root/"current-loss-calls.jsonl").open("x",encoding="utf-8") as log:
        def record(phase):
            log.write(json.dumps({"phase":phase,"pid":os.getpid(),**counts},sort_keys=True)+"\n")
            log.flush();os.fsync(log.fileno())
        def call(kind,label,function):
            require(time.monotonic()<args.deadline_monotonic and counts["inflight"] is None and
                    counts["attempted"][kind]<CAP[kind],"budget/deadline/unknown")
            counts["attempted"][kind]+=1;counts["inflight"]={"kind":kind,"label":label};record("BEFORE")
            value=function()
            counts["completed"][kind]+=1;counts["inflight"]=None;record("AFTER")
            return value
        try:
            result=checks(root,args.deadline_monotonic,exp,k,torch,call)
            require(counts["attempted"] == counts["completed"] == CAP and counts["inflight"] is None,"exact calls")
            write(root/"current-loss-result.json",{**result,"counts":counts,"pid":os.getpid(),
                "sourceSha256":index["sourceSha256"],"device":"cpu","threads":1})
        except BaseException as error:
            write(root/"current-loss-failure.json",{"type":type(error).__name__,"message":str(error),
                "counts":counts,"pid":os.getpid(),"status":"FAILED_OR_UNKNOWN_NO_RETRY"})
            raise


if __name__ == "__main__":
    main()
