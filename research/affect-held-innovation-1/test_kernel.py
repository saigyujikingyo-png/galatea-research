"""One bounded, synthetic-only author session; no automatic replay or old artifacts."""
from __future__ import annotations

import time
STARTED = time.monotonic()
import argparse
import ast
import json
import math
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import experiment as runner
import kernel as k

torch, e = runner.torch, runner.e
require, write_json, read_json = runner.require, runner.write_json, runner.read_json
COUNTS = dict(modelConstructions=0, loadAttempts=0, successfulLoads=0,
              stepAttempted=0, stepCompleted=0, eventRows=0, quietRows=0, linearForwards=0,
              fdLossEvaluations=0, otherLossEvaluations=0,
              optimizerAttempted=0, optimizerCompleted=0, inflight=None)
DEADLINE = STARTED+115
LOG = None


def remaining():
    runner.remaining(DEADLINE)


def record(phase):
    if LOG is not None:
        LOG.write(runner.canonical({"phase":phase,"counts":COUNTS,"elapsedSeconds":time.monotonic()-STARTED})+b"\n")
        LOG.flush(); os.fsync(LOG.fileno())


class Measured:
    def __init__(self, model):
        self.model = model
        for module in (model.input, model.context, model.target, model.rate, model.head):
            module.register_forward_hook(self.linear)

    @staticmethod
    def linear(module, inputs, output):
        COUNTS["linearForwards"] += 1

    def __getattr__(self, name):
        return getattr(self.model, name)

    def step(self, inputs, state, dt, **options):
        remaining()
        COUNTS["stepAttempted"] += 1
        result = self.model.step(inputs, state, dt, **options)
        COUNTS["stepCompleted"] += 1
        COUNTS["eventRows" if options.get("event",True) else "quietRows"] += len(inputs)
        return result


def fresh(history=False, dtype=torch.float32):
    remaining()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2026110601)
        model = (k.HeldHistoryObservationFlow if history else k.HeldInnovationObservationFlow)(8).to(dtype=dtype)
    COUNTS["modelConstructions"] += 1
    return Measured(model)


def load(directory, expected):
    remaining(); COUNTS["loadAttempts"] += 1
    require(read_json(directory / "manifest.json")["hiddenSize"] == 8, "AUTHOR_TINY_ONLY_BEFORE_CONSTRUCTION")
    model, manifest = k.load_model(directory, expected)
    COUNTS["successfulLoads"] += 1; COUNTS["modelConstructions"] += 1
    require(model.hidden_size == 8, "AUTHOR_TINY_ONLY")
    return Measured(model), manifest


def fixtures():
    times = [0,1,5,15,30,60,90,119,135,180,240,300]
    rows = []
    for r in range(2):
        events, targets = [], []
        for i,t in enumerate(times):
            mask = [True]*16
            if i == 8+r:
                mask = [j == 6 for j in range(16)]
            if i == 11 and r == 1:
                mask = [j in (0,1,6) for j in range(16)]
            values = [.2+.6*((i*3+j*2+r)%13)/12 for j in range(16)]
            values = [2*v-1 if j in (5,11) else v for j,v in enumerate(values)]
            events.append({"values":[v if mask[j] else 0. for j,v in enumerate(values)], "mask":mask,
                "ageMs":[0. if m else 10000. for m in mask], "elapsedMs":(t-(times[i-1] if i else 0))*1000.,
                "reset":i == 6 and r == 1})
            targets.append([.25+.5*((i+j+r*3)%11)/10 for j in range(16)])
        anchors = [3+r,8+r,11]
        quiet = [[[.3+.4*((a+h+j+r)%9)/8 for j in range(16)] for h in range(5)] for a in anchors]
        rows.append({"family":-1-r,"replicate":r,"events":events,"targets":targets,"quietTargets":quiet,
            "quietIndices":anchors,"burnIn":2,"timesSeconds":times,"fixture":"SYNTHETIC_HANDWRITTEN_NOT_FORMAL"})
    return rows


def assert_state(a,b,tolerance=2e-6):
    require(a._fields == b._fields and len(a) == 5, "FIVE_FIELD_STATE")
    errors = []
    for x,y in zip(a,b):
        if x.dtype == torch.bool:
            require(torch.equal(x,y), "BOOL_STATE")
        else:
            error = float((x-y).detach().abs().max()); errors.append(error)
            require(error <= tolerance, "STATE_PARITY")
    return max(errors,default=0.)


def loss(model,batch,fd=False):
    remaining()
    key = "fdLossEvaluations" if fd else "otherLossEvaluations"
    require(not fd or COUNTS[key] < 32, "FD_CAP")
    COUNTS[key] += 1
    COUNTS["inflight"] = {"operation":key,"evaluation":COUNTS[key]}; record("BEFORE_LOSS")
    value = e.level_loss(*e.forward(model,batch),batch)["level"]
    require(bool(torch.isfinite(value)), "FINITE_LOSS")
    COUNTS["inflight"] = None; record("AFTER_LOSS")
    return value


def mechanisms(run,rows,batch):
    old,new = fresh(True),fresh()
    require(all(torch.equal(v,new.export_tensors()[n]) for n,v in old.export_tensors().items()), "SAME_FRESH_H14")
    require(int(torch.count_nonzero(new.innovation_K)) == 0, "ZERO_K")
    old_state,new_state = old.initial(2),new.initial(2)
    parity = 0.
    with torch.no_grad():
        for i in range(len(rows[0]["events"])):
            old_state,new_state = old_state.reset(batch["reset"][:,i]),new_state.reset(batch["reset"][:,i])
            a,old_state = old.step(batch["x"][:,i],old_state,batch["dt"][:,i])
            b,new_state = new.step(batch["x"][:,i],new_state,batch["dt"][:,i])
            parity = max(parity,float((a-b).abs().max()),assert_state(old_state,new_state))
        zero = torch.zeros_like(batch["x"][:,0])
        for seconds in (1,15,60,300,600):
            a,sa = old.step(zero,old_state.clone(),torch.full((2,),seconds*1000.),event=False)
            b,sb = new.step(zero,new_state.clone(),torch.full((2,),seconds*1000.),event=False)
            parity = max(parity,float((a-b).abs().max()),assert_state(sa,sb))
    require(parity <= 2e-6,"ZERO_K_NATURAL_PARITY")
    model = fresh()
    with torch.no_grad():
        model.innovation_K.zero_()
        model.innovation_K[0,0]=.7; model.innovation_K[1,5]=-.8
        model.innovation_K[2,11]=.6; model.innovation_K[3,6]=.9
        x = batch["x"][:,0].clone(); x[:,5]=-.4; x[:,11]=.6
        initial = model.initial(2)
        p,first = model.step(x,initial,torch.zeros(2))
        require(torch.equal(first.h,torch.tanh(model.input(x))),"FIRST_IS_ENCODED_ONLY")
        state = k.HeldHistoryFlowState(torch.linspace(-.4,.4,16).reshape(2,8),
            torch.linspace(.5,-.5,16).reshape(2,8),torch.full((2,8),1000.),
            torch.ones(2,dtype=torch.bool),torch.zeros(2,dtype=torch.float64))
        before = state.clone()
        current = k.normalized(k.decoded(model.head(state.h)))
        innovation = x[:,16:32]*(k.normalized(x[:,:16])-current)
        require(torch.allclose(k.normalized(x[:,:16])[:,5],torch.full((2,),.3),atol=2e-7,rtol=0),"SIGNED5")
        require(torch.allclose(k.normalized(x[:,:16])[:,11],torch.full((2,),.8),atol=2e-7,rtol=0),"SIGNED11")
        expected = state.h+(1-state.h.abs())*torch.tanh(torch.nn.functional.linear(innovation,model.innovation_K))
        _,actual = model.step(x,state,torch.zeros(2))
        require(torch.allclose(actual.h,expected,atol=2e-6,rtol=0),"CURRENT_TIME_INNOVATION")
        future_prior = k.normalized(k.decoded(model.head(k._held_flow(state.h,state.mu,state.tau,torch.full((2,),15000.)))))
        wrong = state.h+(1-state.h.abs())*torch.tanh(torch.nn.functional.linear(x[:,16:32]*(k.normalized(x[:,:16])-future_prior),model.innovation_K))
        current_vs_future = float((wrong-actual.h).abs().max())
        require(current_vs_future > 1e-5,"NOT_FIFTEEN_SECOND_INNOVATION")
        masked = x.clone(); masked[:,5]=0; masked[:,21]=0
        _,masked_state = model.step(masked,state,torch.zeros(2))
        require(torch.equal(masked_state.h[:,1],state.h[:,1]),"MISSING_SIGNED_HAS_ZERO_INNOVATION")
        confidence = torch.zeros_like(x); confidence[:,6]=.8; confidence[:,22]=1
        _,conf = model.step(confidence,state,torch.zeros(2))
        require(torch.equal(conf.h[:,:3],state.h[:,:3]) and not torch.equal(conf.h[:,3],state.h[:,3]),"CONFIDENCE_COLUMN_ONLY")
        _,repeated = model.step(confidence,conf,torch.zeros(2))
        repeated_delta = float((repeated.h-conf.h).abs().max())
        require(repeated_delta > 1e-5,"REPEATED_OBSERVATION_IS_NOT_IDEMPOTENT")
        zero = torch.zeros_like(x)
        _,whole = model.step(zero,state,torch.full((2,),3000.),event=False)
        _,part = model.step(zero,state,torch.full((2,),1000.),event=False)
        _,part = model.step(zero,part,torch.full((2,),2000.),event=False)
        insertion = assert_state(whole,part)
        p,a = model.step(x,whole,torch.full((2,),4000.))
        q,b = model.step(x,part,torch.full((2,),4000.))
        insertion = max(insertion,assert_state(a,b),float((p-q).abs().max()))
        _,missing = model.step(zero,state,torch.full((2,),3000.),event=True)
        assert_state(missing,whole)
        require(torch.equal(missing.elapsed_since_observation_ms,torch.full((2,),3000.,dtype=torch.float64)),"ALL_MISSING_CLOCK")
        assert_state(state,before,0.)
        clone = actual.clone(); clone.h.add_(.01); require(not torch.equal(clone.h,actual.h),"CLONE_STORAGE")
        reset = actual.reset(torch.tensor([True,False]))
        require(torch.equal(reset.h[0],torch.zeros(8)) and not bool(reset.initialized[0]),"ROW_RESET")
        require(torch.equal(reset.h[1],actual.h[1]) and float(reset.elapsed_since_observation_ms[0]) == 0.,"RESET_UNSELECTED")
        boundary = state._replace(h=torch.tensor([[-1.,1.,-.9,.9,-.5,.5,0.,.1]]).repeat(2,1))
        model.innovation_K.fill_(10.)
        _,bounded = model.step(x,boundary,torch.zeros(2))
        require(bool((bounded.h.abs() <= 1+2e-6).all()),"BOUNDED_CORRECTION")
    double = fresh(dtype=torch.float64)
    db = {**batch,**{key:batch[key].double() for key in ("x","dt","y","qy")}}
    value = loss(double,db); value.backward()
    analytic = double.innovation_K.grad.detach().clone()
    require(bool(torch.isfinite(analytic).all()) and float(analytic.abs().max()) > 0,"ACTUAL_K_GRADIENT")
    fd = []
    for row,column in ((0,0),(1,1),(2,5),(3,11)):
        epsilon = 1e-5
        with torch.no_grad(): double.innovation_K[row,column] = epsilon
        plus = float(loss(double,db,True).detach())
        with torch.no_grad(): double.innovation_K[row,column] = -epsilon
        minus = float(loss(double,db,True).detach())
        with torch.no_grad(): double.innovation_K[row,column] = 0.
        estimated = (plus-minus)/(2*epsilon); exact = float(analytic[row,column])
        error = abs(estimated-exact)
        require(error <= 2e-7+5e-4*abs(exact),"K_FINITE_DIFFERENCE")
        fd.append({"index":[row,column],"autograd":exact,"centralDifference":estimated,"absoluteError":error})
    # New evaluation strata consume existing predictions; they add no supervision.
    with torch.no_grad(): predictions = e.forward(new,batch)
    strata = runner.horizon_visibility(*predictions,batch)
    require(strata["eventPostPrefix"]["ALL"]["slow"]["scalarCount"] == 20,"EVENT_STRATUM_COUNT")
    require(all(v["ALL"]["slow"]["scalarCount"] == 6 for v in strata["quietByHorizonSeconds"].values()),"QUIET_STRATUM_COUNT")
    require(all([v[g]["slow"]["scalarCount"] for g in ("driverVisible","confidenceOnly","OTHER")] == [3,2,1]
                for v in strata["quietByHorizonSeconds"].values()),"VISIBILITY_PARTITION")
    report = {"zeroKMaxAbs":parity,"currentVersusFutureWitness":current_vs_future,
        "zeroElapsedRepeatedEffectiveObservationMaxDelta":repeated_delta,"measurementIdempotence":False,
        "quietInsertionMaxAbs":insertion,"finiteDifferences":fd,"finiteDifferenceDtype":"float64",
        "strata":strata,"formalInputsRead":0,"formalModelsConstructed":0}
    write_json(run / "mechanisms.json",report)


def partial_position_fixtures(position):
    # 421 completed steps is epoch 71 batch 1, not the last appended curve (70).
    cases = ((0, 0, 0, 0, "EPOCH_BOUNDARY"), (144, 24, 24, 0, "EPOCH_BOUNDARY"),
             (420, 70, 70, 0, "EPOCH_BOUNDARY"), (421, 71, 70, 1, "BATCH_BOUNDARY"),
             (432, 72, 72, 0, "EPOCH_BOUNDARY"))
    for updates, epoch, complete_epochs, batches, kind in cases:
        assert position(updates, 6, None) == {"epoch": epoch, "dataPosition": kind,
            "completedOptimizerUpdates": updates, "completedEpochs": complete_epochs,
            "completedBatchesInEpoch": batches}
    assert position(421, 6, {"nextArmUpdate": 422}) == {"epoch": None,
        "dataPosition": "OPTIMIZER_INFLIGHT_UNKNOWN", "completedOptimizerUpdates": 421}
    for updates, width in ((-1, 6), (421, 0)):
        try:
            position(updates, width, None)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid partial position was accepted")
    return len(cases) + 3


def decision_fixtures(run):
    import copy
    records = [{"family":f,"direction":d,"scale":s,"amplitudeRatio":1.,"integralAbsoluteError":1.,
        "t50SampleBracket":{"lowerSeconds":0.,"upperSeconds":0.},
        "oracleT50SampleBracket":{"lowerSeconds":0.,"upperSeconds":0.},"latencyUpperBoundSeconds":0.}
        for f in e.data.DEV_FAMILIES for d in (1,-1) for s in ("fast","slow")]
    history = {"probabilityMean":copy.deepcopy(records),"dev":{c:{"objective":{"level":1.,"quiet":1.},"raw7NoiseTwinMse":1.} for c in ("A","B")}}
    for r in history["probabilityMean"][27:]: r["amplitudeRatio"] = .7
    candidate = {"probabilityMean":copy.deepcopy(records),"dev":copy.deepcopy(history["dev"])}
    for r in candidate["probabilityMean"]: r["integralAbsoluteError"] = .8
    good = runner.minimum_effect(candidate,history)
    require(good["effectMet"],"MINIMUM_EFFECT_POSITIVE_FIXTURE")
    missing = copy.deepcopy(candidate); missing["probabilityMean"][0]["t50SampleBracket"] = None
    require(not runner.minimum_effect(missing,history)["effectMet"],"NO_NULL_DROPPING")
    regressed = copy.deepcopy(candidate); regressed["probabilityMean"][0]["amplitudeRatio"] = .7
    require(not runner.minimum_effect(regressed,history)["effectMet"],"NO_H_IDENTITY_REGRESSION")
    worse = copy.deepcopy(candidate); worse["dev"]["B"]["raw7NoiseTwinMse"] = 1.051
    require(not runner.minimum_effect(worse,history)["effectMet"],"PER_SPLIT_NOISE_NONINFERIORITY")
    write_json(run / "decision-fixtures.json",{"scope":"SYNTHETIC_METRIC_FIXTURES_NOT_FORMAL_RESULTS",
        "positive":good,"nullRejected":True,"identityRegressionRejected":True,"noiseRegressionRejected":True})


def train_tiny(run,batch):
    model = fresh(); first = k.snapshot(model)
    initial_manifest = k.export_model(run / "I-initial",model.model,first)
    optimizer = e.optimizer_for(model.model,"F",{"lr":1e-4,"tauLr":.005})
    plan_hash = runner.digest(runner.canonical({"fixture":"SYNTHETIC_HANDWRITTEN","updates":4,"selection":[2,4]}))
    best,curve,gradients = None,[],{n:0. for n,_ in model.named_parameters()}
    for update in range(1,5):
        optimizer.zero_grad(set_to_none=True)
        objective = loss(model,batch); objective.backward()
        for name,parameter in model.named_parameters():
            require(parameter.grad is not None and bool(torch.isfinite(parameter.grad).all()),"TINY_GRADIENT")
            gradients[name] = max(gradients[name],float(parameter.grad.detach().abs().max()))
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        require(COUNTS["optimizerAttempted"] < 4 and COUNTS["inflight"] is None,"AUTHOR_OPTIMIZER_CAP")
        COUNTS["optimizerAttempted"] += 1; COUNTS["inflight"] = {"optimizerUpdate":update}; record("BEFORE_ADAM")
        optimizer.step()
        COUNTS["optimizerCompleted"] += 1; COUNTS["inflight"] = None; record("AFTER_ADAM")
        entry = {"update":update,"trainingLoss":float(objective.detach())}
        if update in (2,4):
            with torch.no_grad(): dev = float(loss(model,batch))
            entry["syntheticSelectionLoss"] = dev
            if best is None or dev < best["loss"]:
                with torch.no_grad(): predictions = tuple(v.detach().clone() for v in e.forward(model,batch))
                best = {"loss":dev,"update":update,"weights":k.snapshot(model),"predictions":predictions,
                    "checkpoint":k.save_checkpoint(run,model.model,optimizer,update,plan_hash)}
        curve.append(entry)
    require(all(v > 0 for v in gradients.values()),"ALL_TINY_GROUPS_ACTUALLY_LEARN")
    final = k.snapshot(model)
    selected_manifest = k.export_model(run / "I",model.model,best["weights"])
    final_manifest = k.export_model(run / "I-final",model.model,final)
    k.write_checkpoint(run / "I",best["checkpoint"],selected_manifest["weightsSha256"])
    k.write_checkpoint(run / "I-final",k.save_checkpoint(run,model.model,optimizer,4,plan_hash),final_manifest["weightsSha256"])
    info = {"weightsSha256":selected_manifest["weightsSha256"],"initialWeightsSha256":initial_manifest["weightsSha256"],
        "finalWeightsSha256":final_manifest["weightsSha256"],"selectedUpdate":best["update"],"updates":4,
        "planSha256":plan_hash,"gradientMaxAbs":gradients,"delta":k.delta_report(first,best["weights"]),
        "finalDelta":k.delta_report(first,final),"curve":curve,"scope":"SYNTHETIC_HANDWRITTEN_NOT_FORMAL"}
    require(info["delta"]["innovation_K"]["changedElements"] > 0 and info["finalDelta"]["innovation_K"]["changedElements"] > 0,"ACTUAL_K_DELTAS")
    write_json(run / "tiny-training.json",info)
    write_json(run / "tiny-reference.json",{"weightsSha256":info["weightsSha256"],
        "eventPredictions":best["predictions"][0].tolist(),"quietPredictions":best["predictions"][1].tolist()})
    for name,mutate,expected in (("wrong-format",lambda m:{**m,"format":"affect-held-history-observation-flow-v1"},"INNOVATION_MANIFEST"),
                                 ("short",lambda m:m,"INNOVATION_LENGTH")):
        directory = run / name; directory.mkdir()
        write_json(directory / "manifest.json",mutate(selected_manifest))
        (directory / "weights.f32le").write_bytes(b"short")
        try: load(directory,selected_manifest["weightsSha256"])
        except ValueError as error: require(str(error)==expected,"STRICT_LOADER_FAILURE")
        else: raise AssertionError("STRICT_LOADER_ACCEPTED_BAD_FIXTURE")
    wrong_hash = run / "wrong-hash"; wrong_hash.mkdir()
    raw = bytearray((run / "I/weights.f32le").read_bytes()); raw[0] ^= 1
    (wrong_hash / "weights.f32le").write_bytes(raw); write_json(wrong_hash / "manifest.json",selected_manifest)
    try: load(wrong_hash,selected_manifest["weightsSha256"])
    except ValueError as error: require(str(error)=="INNOVATION_HASH","STRICT_HASH_FAILURE")
    else: raise AssertionError("STRICT_HASH_ACCEPTED_BAD_FIXTURE")
    return info


def cold(run,parent):
    require(os.getpid()!=parent,"ACTUAL_FRESH_CHILD")
    rows,info = read_json(run / "fixture.json"),read_json(run / "tiny-training.json")
    selected,_ = load(run / "I",info["weightsSha256"])
    initial,_ = load(run / "I-initial",info["initialWeightsSha256"])
    final,_ = load(run / "I-final",info["finalWeightsSha256"])
    with torch.no_grad(): predictions = e.forward(selected,e.pack(rows,torch.device("cpu")))
    reference = read_json(run / "tiny-reference.json")
    require(reference["weightsSha256"]==info["weightsSha256"],"TINY_REFERENCE_BINDING")
    error = max(float((a-torch.tensor(reference[key])).abs().max()) for a,key in zip(predictions,("eventPredictions","quietPredictions")))
    require(error <= 2e-6,"COLD_PARITY")
    require(k.delta_report(k.snapshot(initial),k.snapshot(selected))==info["delta"] and
            k.delta_report(k.snapshot(initial),k.snapshot(final))==info["finalDelta"],"COLD_ACTUAL_DELTAS")
    require(e.prior.checkpoint_binding(run / "I",info["weightsSha256"],info["planSha256"],info["selectedUpdate"],info["selectedUpdate"]),"SELECTED_CHECKPOINT")
    require(e.prior.checkpoint_binding(run / "I-final",info["finalWeightsSha256"],info["planSha256"],4,4),"FINAL_CHECKPOINT")
    write_json(run / "cold-report.json",{"pass":True,"pid":os.getpid(),"parentPid":parent,"freshProcess":True,
        "maxAbs":error,"scalarCount":sum(v.numel() for v in predictions),"checkpointBinding":True,
        "actualDeltasMatch":True,"counts":COUNTS,"onlyNewSyntheticArtifact":True})


def main():
    global LOG,DEADLINE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("author","cold")); parser.add_argument("--run-dir",required=True)
    parser.add_argument("--deadline",type=float); parser.add_argument("--parent-pid",type=int)
    args = parser.parse_args(); runner.check_temp_binding()
    run = runner.external_path(args.run_dir)
    if args.deadline is not None: DEADLINE = args.deadline
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="-1","CPU_ONLY")
    torch.set_num_threads(2); torch.set_num_interop_threads(2); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    remaining(); require(not torch.cuda.is_initialized(),"NO_CUDA")
    with (run / (args.mode+".once")).open("xb") as marker: marker.write(runner.canonical({"pid":os.getpid(),"noRetry":True}))
    with (run / (args.mode+"-progress.jsonl")).open("xb") as stream:
        LOG = stream
        try:
            if args.mode == "cold":
                return cold(run,args.parent_pid)
            index = read_json(run / "INDEX.json")
            require(index["sourceSha256"]==runner.source_hashes(),"AUTHOR_FROZEN_SOURCE")
            for name in ("kernel.py","experiment.py","test_kernel.py"):
                ast.parse((HERE / name).read_text(encoding="utf-8"))
            partial_position_fixtures(runner._partial_position)
            rows = fixtures(); write_json(run / "fixture.json",rows)
            batch = e.pack(rows,torch.device("cpu"))
            decision_fixtures(run)
            mechanisms(run,rows,batch)
            info = train_tiny(run,batch)
            remaining()
            with (run / "cold.stdout.log").open("xb") as out,(run / "cold.stderr.log").open("xb") as err:
                child = subprocess.run([sys.executable,"-I","-B",str(Path(__file__)),"cold","--run-dir",str(run),
                    "--deadline",str(DEADLINE),"--parent-pid",str(os.getpid())],stdin=subprocess.DEVNULL,
                    stdout=out,stderr=err,timeout=DEADLINE-time.monotonic(),check=False)
            require(child.returncode==0,"COLD_CHILD_FAILED")
            cold_result = read_json(run / "cold-report.json")
            total = {key:COUNTS[key]+cold_result["counts"][key] for key in COUNTS if key != "inflight"}
            total["inflight"] = COUNTS["inflight"] or cold_result["counts"]["inflight"]
            require(total["optimizerAttempted"]==total["optimizerCompleted"]==4 and total["fdLossEvaluations"]==8 and total["inflight"] is None,"ACTUAL_AUTHOR_CAPS")
            require(total["stepAttempted"]==total["stepCompleted"] and runner.source_hashes()==index["sourceSha256"],"CALL_OR_SOURCE_BINDING")
            remaining()
            write_json(run / "author-result.json",{"status":"PASS","scope":"TINY_AUTHOR_MECHANISMS_ONLY",
                "counts":total,"parentCounts":COUNTS,"coldCounts":cold_result["counts"],"pid":os.getpid(),
                "coldPid":cold_result["pid"],"elapsedSeconds":time.monotonic()-STARTED,"threads":2,
                "selectedUpdate":info["selectedUpdate"],"coldMaxAbs":cold_result["maxAbs"],"cudaInitialized":False,
                "formalModelOrInputExecution":"NOT_RUN","typescriptParity":"NOT_RUN","independentAcceptance":"NOT_CLAIMED"})
        except BaseException as error:
            record("FAILED_NO_RETRY")
            write_json(run / (args.mode+"-failure.json"),{"status":"FAILED_OR_UNKNOWN","counts":COUNTS,
                "type":type(error).__name__,"message":str(error),"elapsedSeconds":time.monotonic()-STARTED,"retry":"NONE"})
            raise


if __name__ == "__main__":
    main()
