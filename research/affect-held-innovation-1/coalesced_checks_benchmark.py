"""Root-only once benchmark of explicit coalesced validation; never a training entrypoint."""
from __future__ import annotations

import time
STARTED = time.monotonic()
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEED, TOTAL_SECONDS, COOPERATIVE_SECONDS = 2026110604, 60, 55
CAPS = dict(constructions=4, steps=484, mechanismSteps=64, backwards=24, mechanismBackwards=4)
COUNTS = dict(constructionAttempts=0, constructions=0, initialCalls=0,
              stepAttempts=0, stepCompleted=0, stepRejected=0, timingSteps=0, mechanismSteps=0,
              backwardAttempts=0, backwards=0, mechanismBackwards=0, optimizer=0, finiteDifference=0)
INFLIGHT = None
PROGRESS = None
torch = None


def require(ok, code):
    if not ok:
        raise ValueError(code)


def remaining():
    require(time.monotonic()-STARTED < COOPERATIVE_SECONDS, "COOPERATIVE_DEADLINE")


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode("ascii")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def write_json(path,value):
    with Path(path).open("xb") as handle:
        handle.write(canonical(value)+b"\n"); handle.flush(); os.fsync(handle.fileno())


def log(value):
    if PROGRESS is not None:
        PROGRESS.write(canonical({**value,"counts":dict(COUNTS),"inflight":INFLIGHT,
            "elapsedSeconds":time.monotonic()-STARTED})+b"\n")
        PROGRESS.flush(); os.fsync(PROGRESS.fileno())


def external(value):
    path = Path(value)
    require(path.is_absolute(),"EXTERNAL_ABSOLUTE_PATH")
    resolved = path.resolve()
    require(all(p.drive.casefold() != "c:" and not any("onedrive" in x.casefold() for x in p.parts)
                for p in (path,resolved)) and ROOT not in resolved.parents,"EXTERNAL_PATH")
    return resolved


def pins():
    names = ("kernel.py","COALESCED-CHECKS-PROTOCOL.md","coalesced_checks_benchmark.py")
    paths = [HERE/n for n in names]+[ROOT/"research/affect-core/model.py",ROOT/"research/affect-core/protocol.py"]
    return {p.relative_to(ROOT).as_posix():digest(p.read_bytes()) for p in paths}


def construct(cls,size,device,dtype,label):
    global INFLIGHT
    remaining(); require(COUNTS["constructionAttempts"] < CAPS["constructions"],"CONSTRUCTION_CAP")
    COUNTS["constructionAttempts"] += 1; INFLIGHT = {"construction":label,"hiddenSize":size}
    log({"phase":"BEFORE_CONSTRUCTION"})
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        model = cls(size).to(device=device,dtype=dtype)
    COUNTS["constructions"] += 1; INFLIGHT = None
    log({"phase":"AFTER_CONSTRUCTION","model":label})
    return model


def initial(model,batch):
    COUNTS["initialCalls"] += 1
    return model.initial(batch)


def step(model,x,state,dt,phase,arm,**options):
    global INFLIGHT
    remaining(); mechanism = phase != "timing"
    require(COUNTS["stepAttempts"] < CAPS["steps"] and
            (not mechanism or COUNTS["mechanismSteps"] < CAPS["mechanismSteps"]),"STEP_CAP")
    COUNTS["stepAttempts"] += 1
    COUNTS["mechanismSteps" if mechanism else "timingSteps"] += 1
    INFLIGHT = {"operation":"step","phase":phase,"arm":arm,"attempt":COUNTS["stepAttempts"]}
    try:
        result = model.step(x,state,dt,**options)
    except BaseException:
        COUNTS["stepRejected"] += 1
        raise
    COUNTS["stepCompleted"] += 1; INFLIGHT = None
    return result


def backward(loss,phase,arm):
    global INFLIGHT
    remaining(); mechanism = phase != "timing"
    require(COUNTS["backwardAttempts"] < CAPS["backwards"] and
            (not mechanism or COUNTS["mechanismBackwards"] < CAPS["mechanismBackwards"]),"BACKWARD_CAP")
    COUNTS["backwardAttempts"] += 1
    if mechanism: COUNTS["mechanismBackwards"] += 1
    INFLIGHT = {"operation":"backward","phase":phase,"arm":arm,"attempt":COUNTS["backwardAttempts"]}
    loss.backward()
    COUNTS["backwards"] += 1; INFLIGHT = None


def set_k(model,nonzero):
    with torch.no_grad():
        pattern = torch.arange(model.innovation_K.numel(),device=model.innovation_K.device,dtype=model.innovation_K.dtype)
        model.innovation_K.copy_(((pattern.remainder(7)-3)*.001).reshape_as(model.innovation_K) if nonzero else torch.zeros_like(model.innovation_K))


def fixtures(batch,length,device,dtype):
    values = []
    for row in range(batch):
        events = []
        for i in range(length):
            v = [.2+.6*((row*3+i+j)%13)/12 for j in range(16)]
            v = [2*a-1 if j in (5,11) else a for j,a in enumerate(v)]
            m = [1.]*16
            if i in (1,5): m[5]=0.; v[5]=0.
            if i in (9,10):
                m = [float(j==6) for j in range(16)]
                v = [.8 if j==6 else 0. for j in range(16)]
            age = [0. if a else .2 for a in m]
            events.append(v+m+age)
        values.append(events)
    times = [0,1,5,15,30,60,90,119,135,150,150,180,210,240,270,300][:length]
    dt = [0. if i==0 else (times[i]-times[i-1])*1000. for i in range(length)]
    return (torch.tensor(values,device=device,dtype=dtype),
            torch.tensor([dt]*batch,device=device,dtype=dtype))


def byte_equal(a,b):
    return a.shape==b.shape and a.dtype==b.dtype and torch.equal(
        a.detach().contiguous().view(torch.uint8),b.detach().contiguous().view(torch.uint8))


def snapshot_values(model,x,state,dt):
    return {"parameters":{n:p.detach().clone() for n,p in model.named_parameters()},
        "x":x.detach().clone(),"dt":dt.detach().clone(),"state":[v.detach().clone() for v in state],
        "cpuRng":torch.get_rng_state().clone()}


def unchanged(snapshot,model,x,state,dt):
    require(all(byte_equal(p,snapshot["parameters"][n]) for n,p in model.named_parameters()),"PARAMETER_MUTATION")
    require(byte_equal(x,snapshot["x"]) and byte_equal(dt,snapshot["dt"]) and
            all(byte_equal(a,b) for a,b in zip(state,snapshot["state"])),"INPUT_STATE_MUTATION")
    require(torch.equal(torch.get_rng_state(),snapshot["cpuRng"]),"CPU_RNG_MUTATION")


def captured(predictions,states,model,leaves):
    return {"predictions":[p.detach().clone() for p in predictions],
        "states":[tuple(v.detach().clone() for v in s) for s in states],
        "parameterGradients":{n:None if p.grad is None else p.grad.detach().clone() for n,p in model.named_parameters()},
        "inputGradients":{n:None if v.grad is None else v.grad.detach().clone() for n,v in leaves.items()}}


def exact_pair(a,b):
    compared,none_count = 0,0
    require(len(a["predictions"])==len(b["predictions"]) and len(a["states"])==len(b["states"]),"PAIR_LENGTH")
    for x,y in zip(a["predictions"],b["predictions"]):
        require(bool(torch.isfinite(x).all()) and bool(torch.isfinite(y).all()),"PREDICTION_NONFINITE")
        require(torch.equal(x,y),"PREDICTION_NOT_EQUAL"); compared += x.numel()
    for sa,sb in zip(a["states"],b["states"]):
        require(len(sa)==len(sb)==5,"STATE_FIELDS")
        for x,y in zip(sa,sb):
            require(bool(torch.isfinite(x).all()) and bool(torch.isfinite(y).all()),"STATE_NONFINITE")
            require(torch.equal(x,y),"STATE_NOT_EQUAL"); compared += x.numel()
    for key in ("parameterGradients","inputGradients"):
        require(set(a[key])==set(b[key]),"GRADIENT_KEYS")
        for name,x in a[key].items():
            y = b[key][name]
            require((x is None)==(y is None),"GRADIENT_NONE_STRUCTURE")
            if x is None: none_count += 1
            else:
                require(bool(torch.isfinite(x).all()) and bool(torch.isfinite(y).all()),"GRADIENT_NONFINITE")
                require(torch.equal(x,y),"GRADIENT_NOT_EQUAL"); compared += x.numel()
    return {"torchEqual":True,"allFinite":True,"comparedElements":compared,"matchingNonePairs":none_count}


def quiet_close(a,b):
    maximum = 0.
    for x,y in zip(a,b):
        if x.dtype==torch.bool or x.dtype==torch.float64 and x.ndim==1:
            require(torch.equal(x,y),"QUIET_BOOL_CLOCK_EXACT")
        else:
            maximum = max(maximum,float((x-y).abs().max()))
    require(maximum <= 2e-6,"QUIET_SEMIGROUP")
    return maximum


def cpu_valid(model,arm,nonzero):
    model.zero_grad(set_to_none=True)
    set_k(model,nonzero)
    source,elapsed = fixtures(2,2,torch.device("cpu"),torch.float64)
    x = source.clone().requires_grad_(True); dt = elapsed.clone().requires_grad_(True)
    confidence = torch.zeros_like(x[:,0]); confidence[:,6]=.8; confidence[:,22]=1
    confidence.requires_grad_(True)
    zero = torch.zeros_like(confidence,requires_grad=True)
    leaves = {"x":x,"dt":dt,"confidence":confidence,"quietInput":zero}
    state0 = initial(model,2); before = snapshot_values(model,x,state0,dt)
    confidence_before=confidence.detach().clone(); quiet_before=zero.detach().clone()
    predictions,states = [],[]
    def call(inputs,state,delta,**options):
        p,s = step(model,inputs,state,delta,"mechanism",arm,**options)
        predictions.append(p); states.append(s)
        return p,s
    _,s0 = call(x[:,0],state0,dt[:,0])
    quiet_error,repeat_delta = 0.,None
    if not nonzero:
        _,s1 = call(x[:,1],s0,dt[:,1])
        call(zero,s1.clone(),dt.new_full((2,),1000.),event=False)
    else:
        _,s1 = call(confidence,s0,dt[:,1])
        _,s2 = call(confidence,s1,dt.new_zeros(2))
        repeat_delta = float((s2.h-s1.h).detach().abs().max())
        require(repeat_delta > 0,"REPEATED_OBSERVATION_WITNESS")
        _,direct = call(zero,s2.clone(),dt.new_full((2,),3000.),event=False)
        _,part = call(zero,s2.clone(),dt.new_full((2,),1000.),event=False)
        _,part = call(zero,part,dt.new_full((2,),2000.))
        quiet_error = quiet_close(direct,part)
        pd,sd = call(x[:,1],direct,dt.new_full((2,),4000.))
        ps,ss = call(x[:,1],part,dt.new_full((2,),4000.))
        quiet_error = max(quiet_error,quiet_close(sd,ss),float((pd-ps).detach().abs().max()))
        require(quiet_error <= 2e-6,"QUIET_FOLLOWED_BY_EVENT")
        pr,sr = call(x[:,0],s2,dt.new_zeros(2),reset=True)
        require(torch.equal(pr,predictions[0]) and all(torch.equal(a,b) for a,b in zip(sr,s0)),"RESET_FIRST_EVENT")
    require(all(bool((s.h.detach().abs() <= 1+2e-6).all()) for s in states),"BOUNDED_STATE")
    backward(torch.stack(predictions).square().mean(),"mechanism",arm)
    unchanged(before,model,x,state0,dt)
    require(byte_equal(confidence,confidence_before) and byte_equal(zero,quiet_before),"AUXILIARY_INPUT_MUTATION")
    return captured(predictions,states,model,leaves),{"quietMaxAbs":quiet_error,"repeatMaxDelta":repeat_delta}


INVALID = (
    ("input_nan","HELD_NONFINITE_F32"),("h_inf","HELD_NONFINITE_F32"),
    ("input_f64_cast_overflow","HELD_NONFINITE_F32"),("elapsed_nan","ELAPSED"),
    ("elapsed_negative","ELAPSED"),("clock_inf","HELD_HISTORY_CLOCK"),
    ("clock_range","HELD_HISTORY_CLOCK"),("tau_and_mask","TAU_RANGE"),
    ("mask_and_value","HELD_ENCODED_INPUT"),("missing_nonzero","HELD_ENCODED_INPUT"),
    ("age_range","HELD_ENCODED_INPUT"),("clock_add_overflow","HELD_HISTORY_CLOCK"),
    ("before_tanh_overflow","HELD_NONFINITE_F32"),("before_sigmoid_overflow","HELD_NONFINITE_F32"),
    ("input_nan_multiple","HELD_NONFINITE_F32"),("elapsed_nan_clock_nan","ELAPSED"),
    ("clock_negative_tau","HELD_HISTORY_CLOCK"),("input_nan_later_mu_shape","HELD_NONFINITE_F32"),
    ("input_shape_h_nan","HELD_TENSOR"),("tau_and_head_inf","TAU_RANGE"))


def invalid_fixture(model,name):
    x,dt = fixtures(2,1,torch.device("cpu"),torch.float64)
    x,dt = x[:,0].clone(),dt[:,0].clone()
    state = initial(model,2)._replace(h=torch.full((2,8),.2,dtype=torch.float64),
        mu=torch.full((2,8),-.1,dtype=torch.float64),initialized=torch.ones(2,dtype=torch.bool))
    with torch.no_grad():
        if name in ("input_nan","input_nan_multiple","input_nan_later_mu_shape"): x[0,0]=float("nan")
        if name in ("h_inf","input_shape_h_nan"): state.h[0,0]=float("inf") if name=="h_inf" else float("nan")
        if name=="input_f64_cast_overflow": x[0,0]=1e40
        if name in ("elapsed_nan","elapsed_nan_clock_nan","input_nan_multiple"): dt[0]=float("nan")
        if name=="elapsed_negative": dt[0]=-1.
        if name=="clock_inf": state.elapsed_since_observation_ms[0]=float("inf")
        if name=="clock_range": state.elapsed_since_observation_ms[0]=9007199254740992.
        if name in ("tau_and_mask","clock_negative_tau","tau_and_head_inf","input_nan_multiple"): state.tau[0,0]=999.
        if name in ("tau_and_mask","mask_and_value","input_nan_multiple"): x[0,16]=2.
        if name=="mask_and_value": x[0,1]=2.
        if name=="missing_nonzero": x[0,16]=0.; x[0,0]=.5
        if name=="age_range": x[0,32]=2.
        if name=="clock_add_overflow": state.elapsed_since_observation_ms[0]=9007199254740991.; dt[0]=1.
        if name=="before_tanh_overflow": model.input.bias.fill_(1e40)
        if name=="before_sigmoid_overflow": model.rate.bias.fill_(1e40)
        if name=="elapsed_nan_clock_nan": state.elapsed_since_observation_ms[0]=float("nan")
        if name in ("clock_negative_tau","input_nan_multiple"): state.elapsed_since_observation_ms[0]=-1.
        if name=="input_nan_later_mu_shape": state=state._replace(mu=torch.zeros((2,9),dtype=torch.float64))
        if name=="input_shape_h_nan": x=x[:,:47]
        if name=="tau_and_head_inf": model.head.bias.fill_(float("inf"))
    return x,state,dt


def cpu_checks(models):
    global INFLIGHT
    valid=[]
    for nonzero in (False,True):
        results={}
        for arm,model in models.items():
            remaining(); log({"phase":"BEFORE_CPU_VALID","arm":arm,"nonzeroK":nonzero})
            results[arm]=cpu_valid(model,arm,nonzero)
            log({"phase":"AFTER_CPU_VALID","arm":arm,"nonzeroK":nonzero})
        valid.append({"nonzeroK":nonzero,**exact_pair(results["A"][0],results["B"][0]),
            "mechanisms":{arm:value[1] for arm,value in results.items()}})
    pristine={arm:{n:p.detach().clone() for n,p in m.named_parameters()} for arm,m in models.items()}
    rejected=[]
    for name,expected in INVALID:
        errors={}
        for arm,model in models.items():
            remaining()
            with torch.no_grad():
                for n,p in model.named_parameters(): p.copy_(pristine[arm][n])
            model.zero_grad(set_to_none=True)
            x,state,dt=invalid_fixture(model,name)
            before=snapshot_values(model,x,state,dt); returned=None
            log({"phase":"BEFORE_INVALID","case":name,"arm":arm})
            try:
                returned=step(model,x,state,dt,"invalid",arm)
            except ValueError as error:
                errors[arm]=str(error)
            unchanged(before,model,x,state,dt)
            entry={"case":name,"arm":arm,"error":errors.get(arm),"expected":expected,"returnedState":returned is not None,
                "inputStateParameterRngUnchanged":True}
            log({"phase":"INVALID_OBSERVED",**entry})
            require(returned is None and errors.get(arm)==expected,"INVALID_ERROR_PRIORITY")
            INFLIGHT=None; rejected.append(entry)
        require(errors["A"]==errors["B"],"INVALID_PAIR_ERROR")
    return {"valid":valid,"invalid":rejected,"allCorrect":True}


def timed_sequence(model,arm,fixture,device):
    source,elapsed=fixture
    model.zero_grad(set_to_none=True)
    x=source.detach().clone().requires_grad_(True); dt=elapsed.detach().clone().requires_grad_(True)
    zero=torch.zeros_like(x[:,0],requires_grad=True)
    qdt=x.new_tensor([1000.,15000.,60000.,300000.,600000.]).repeat(16,1).requires_grad_(True)
    leaves={"x":x,"dt":dt,"quietInput":zero,"quietDt":qdt}
    state0=initial(model,16); before=snapshot_values(model,x,state0,dt)
    quiet_before=zero.detach().clone(); qdt_before=qdt.detach().clone()
    cuda_rng=torch.cuda.get_rng_state(device).clone()
    target=x.new_tensor([-.2 if j in (5,11) else .2+.01*j for j in range(16)])
    start_event=torch.cuda.Event(enable_timing=True); end_event=torch.cuda.Event(enable_timing=True)
    stream=torch.cuda.current_stream(device)
    predictions,states=[],[]; state=state0
    torch.cuda.synchronize(device)
    wall_start=time.perf_counter(); start_event.record(stream)
    for i in range(16):
        p,state=step(model,x[:,i],state,dt[:,i],"timing",arm,reset=i==12)
        predictions.append(p); states.append(state)
    for i in range(5):
        p,s=step(model,zero,state.clone(),qdt[:,i],"timing",arm,event=False)
        predictions.append(p); states.append(s)
    backward((torch.stack(predictions,1)-target).square().mean(),"timing",arm)
    end_event.record(stream); torch.cuda.synchronize(device)
    wall=time.perf_counter()-wall_start
    cuda_ms=start_event.elapsed_time(end_event)
    # All comparisons, copies and logging occur after the measured boundaries.
    unchanged(before,model,x,state0,dt)
    require(byte_equal(zero,quiet_before) and byte_equal(qdt,qdt_before),"QUIET_INPUT_MUTATION")
    require(torch.equal(torch.cuda.get_rng_state(device),cuda_rng),"CUDA_RNG_MUTATION")
    require(math.isfinite(wall) and wall>0 and math.isfinite(cuda_ms) and cuda_ms>=0,"TIMING_VALUE")
    return captured(predictions,states,model,leaves),{"wallSeconds":wall,"cudaEventMilliseconds":cuda_ms}


def benchmark(run,device_text):
    global torch,PROGRESS
    import torch as torch_module
    torch=torch_module
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    require(device_text.startswith("cuda:") and device_text[5:].isdigit() and torch.cuda.is_available(),"EXPLICIT_CUDA_REQUIRED")
    device=torch.device(device_text)
    properties=torch.cuda.get_device_properties(device)
    cap=2*1024**3
    require(properties.total_memory>=cap,"ALLOCATOR_CAP_DEVICE")
    torch.cuda.set_per_process_memory_fraction(cap/properties.total_memory,device)
    torch.cuda.set_device(device)
    sys.path.insert(0,str(HERE))
    import kernel
    classes={"A":kernel.HeldInnovationObservationFlow,"B":kernel.CoalescedHeldInnovationObservationFlow}
    with (run / "progress.jsonl").open("xb") as stream:
        PROGRESS=stream
        tiny={arm:construct(cls,8,torch.device("cpu"),torch.float64,"CPU-"+arm) for arm,cls in classes.items()}
        cpu=cpu_checks(tiny); write_json(run / "cpu-mechanisms.json",cpu)
        models={arm:construct(cls,600,device,torch.float32,"GPU-"+arm) for arm,cls in classes.items()}
        for model in models.values(): set_k(model,True)
        require(all(torch.equal(p,dict(models["B"].named_parameters())[n]) for n,p in models["A"].named_parameters()),"INITIAL_PARAMETER_EQUALITY")
        fixture=fixtures(16,16,device,torch.float32)
        torch.cuda.reset_peak_memory_stats(device)
        pairs=[]
        for pair in range(10):
            results={}; order=("A","B") if pair%2==0 else ("B","A")
            for arm in order:
                remaining(); log({"phase":"BEFORE_SEQUENCE","pair":pair,"warmup":pair<2,"arm":arm})
                results[arm]=timed_sequence(models[arm],arm,fixture,device)
                log({"phase":"AFTER_SEQUENCE","pair":pair,"warmup":pair<2,"arm":arm,**results[arm][1]})
            comparison=exact_pair(results["A"][0],results["B"][0])
            entry={"pair":pair,"warmup":pair<2,"order":list(order),"A":results["A"][1],"B":results["B"][1],
                "ratio":results["B"][1]["wallSeconds"]/results["A"][1]["wallSeconds"],"correctness":comparison}
            write_json(run / ("pair-%02d.json"%pair),entry); pairs.append(entry)
            log({"phase":"PAIR_COMMITTED","pair":pair})
        measured=pairs[2:]
        improvements=sum(p["ratio"]<1 for p in measured); median=statistics.median(p["ratio"] for p in measured)
        require(COUNTS["timingSteps"]==420 and COUNTS["mechanismSteps"]==64 and COUNTS["stepAttempts"]==484 and
                COUNTS["stepCompleted"]==444 and COUNTS["stepRejected"]==40 and COUNTS["backwardAttempts"]==COUNTS["backwards"]==24 and
                COUNTS["constructionAttempts"]==COUNTS["constructions"]==4 and INFLIGHT is None,"ACTUAL_CALL_COVERAGE")
        remaining()
        return {"scope":"COALESCED-INNOVATION-CHECKS-1","status":"COMPLETE","correctnessPass":True,
            "performancePass":improvements>=7 and median<=.90,"improvedPairs":improvements,"medianPairedWallRatio":median,
            "measuredPairs":8,"warmupPairs":2,"counts":COUNTS,"inflight":INFLIGHT,"pid":os.getpid(),
            "device":str(device),"deviceName":properties.name,"torch":str(torch.__version__),"python":sys.version,
            "threads":1,"deterministic":True,"tf32":False,"cublasWorkspaceConfig":os.environ["CUBLAS_WORKSPACE_CONFIG"],
            "allocatorCapBytes":cap,"peakAllocatedBytes":torch.cuda.max_memory_allocated(device),
            "peakReservedBytes":torch.cuda.max_memory_reserved(device),"elapsedSeconds":time.monotonic()-STARTED,
            "timingMeaning":"wall covers forward/backward with native checks; CUDA events are not pure operator time",
            "validationClaim":"one batched validation D2H, not one total step synchronization; nonzero remains",
            "scopeLimit":"SHORT_FRESH_SYNTHETIC_ONLY","formal432Updates":"NOT_RUN","endToEnd600Seconds":"NOT_RUN",
            "oldArtifactsRead":0,"optimizerConstructed":False,"typescriptHost":"NOT_RUN"}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",required=True); parser.add_argument("--device",required=True)
    args=parser.parse_args()
    temps=[external(os.environ.get(k,"")) for k in ("TEMP","TMP","TMPDIR")]
    require(len(set(temps))==1 and temps[0].is_dir(),"PREBOUND_TEMP_REQUIRED")
    run=external(args.run_dir)
    require(not run.exists(),"NEW_RUN_DIRECTORY_REQUIRED")
    run.mkdir()
    source=pins()
    write_json(run / "INDEX.json",{"scope":"COALESCED-INNOVATION-CHECKS-1","sourceSha256":source,"seed":SEED,
        "caps":CAPS,"device":args.device,"pid":os.getpid(),"totalSeconds":60,"cooperativeSeconds":55,
        "outerSupervisor":"ROOT_REQUIRED_WHOLE_PROCESS_TREE_INCLUDING_FINAL_SAVE","retry":"NONE",
        "timingPairs":10,"warmupPairs":2,"fixture":"HANDWRITTEN_ARITHMETIC_16_EVENTS_5_QUIET",
        "cublasWorkspaceConfig":":4096:8","temp":str(temps[0])})
    with (run / "benchmark.once").open("xb") as marker:
        marker.write(canonical({"pid":os.getpid(),"retry":"NONE"})); marker.flush(); os.fsync(marker.fileno())
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    try:
        remaining()
        result=benchmark(run,args.device)
        require(pins()==source,"SOURCE_CHANGED")
        result["sourceSha256"]=source
        write_json(run / "report.json",result)
        remaining()
        write_json(run / "result.json",{"status":"COMPLETE","correctnessPass":True,"performancePass":result["performancePass"],
            "budgetPass":time.monotonic()-STARTED<TOTAL_SECONDS,"reportSha256":digest((run / "report.json").read_bytes()),
            "elapsedSeconds":time.monotonic()-STARTED,"qualification":"SHORT_SYNTHETIC_ONLY_NOT_FORMAL_TRAINING"})
    except BaseException as error:
        write_json(run / "failure.json",{"status":"FAILED_OR_UNKNOWN","type":type(error).__name__,"message":str(error)[:512],
            "counts":COUNTS,"inflight":INFLIGHT,"elapsedSeconds":time.monotonic()-STARTED,"retry":"NONE","partial":"PRESERVED"})
        raise


if __name__=="__main__":
    main()
