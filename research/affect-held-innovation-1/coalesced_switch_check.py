"""One bounded H8 routing check; no training, old artifacts or performance benchmark."""
from __future__ import annotations

import time
STARTED = time.monotonic()
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
torch = None
RUN = None
DEADLINE = None
STREAM = None
PHASE = None
PREFIX = {"constructionAttempts": 0, "constructionCompleted": 0, "stepAttempts": 0, "stepCompleted": 0, "initialCalls": 0}
COUNTS = {**PREFIX, "backward": 0, "optimizer": 0, "finiteDifference": 0, "negativeApiCalls": 0}
INFLIGHT = None
FIELDS = ("h", "mu", "tau", "initialized", "elapsed_since_observation_ms")


def require(ok, code):
    if not ok:
        raise ValueError(code)


def remaining():
    require(time.monotonic() < DEADLINE, "ROUTE_DEADLINE")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open("xb") as handle:
        handle.write(canonical(value)+b"\n"); handle.flush(); os.fsync(handle.fileno())


def read(path):
    return json.loads(Path(path).read_bytes())


def totals():
    return {k: COUNTS[k]+PREFIX.get(k, 0) for k in COUNTS}


def log(value):
    STREAM.write(canonical({**value, "phase": PHASE, "pid": os.getpid(), "counts": dict(COUNTS),
        "aggregate": totals(), "inflight": INFLIGHT, "elapsedSeconds": time.monotonic()-STARTED})+b"\n")
    STREAM.flush(); os.fsync(STREAM.fileno())


def source_pins():
    return {"research/affect-held-innovation-1/"+n: sha(HERE/n) for n in
        ("kernel.py", "experiment.py", "coalesced_switch_check.py")}


def load_experiment():
    global torch
    spec = importlib.util.spec_from_file_location("innovation_switch_subject", HERE / "experiment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch = module.torch
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    require(not torch.cuda.is_available(), "CPU_ONLY")
    return module


def construct(exp, kind, mode, artifact=None, weight_sha=None):
    global INFLIGHT
    remaining()
    require(type(mode) is bool and kind in ("fresh", "load"), "ROUTE_ARGUMENT")
    limit = 4 if PHASE == "parent" else 2
    require(COUNTS["constructionAttempts"] < limit and totals()["constructionAttempts"] < 6, "CONSTRUCTION_CAP")
    COUNTS["constructionAttempts"] += 1
    INFLIGHT = {"operation": "construction", "kind": kind, "coalescedChecks": mode}
    log({"event": "BEFORE_CONSTRUCTION"})
    rng = torch.get_rng_state().clone()
    if kind == "fresh":
        model = exp.fresh_model(8, coalesced_checks=True) if mode else exp.fresh_model(8)
    else:
        model, manifest = (exp.load_model(artifact, weight_sha, coalesced_checks=True) if mode
                           else exp.load_model(artifact, weight_sha))
        require(manifest == read(artifact / "manifest.json"), "MANIFEST_CHANGED")
    COUNTS["constructionCompleted"] += 1
    expected = exp.CoalescedHeldInnovationObservationFlow if mode else exp.HeldInnovationObservationFlow
    require(type(model) is expected and model.hidden_size == 8, "EXACT_H8_CLASS")
    require(torch.equal(rng, torch.get_rng_state()), "CONSTRUCTOR_RNG_MUTATION")
    INFLIGHT = None
    log({"event": "AFTER_CONSTRUCTION", "modelClass": type(model).__name__, "coalescedChecks": mode})
    return model.eval()


def fixture():
    rows = []
    for row in range(2):
        values = [.2+.02*((row+j)%13) for j in range(16)]
        values = [2*v-1 if j in (5,11) else v for j,v in enumerate(values)]
        first = values+[1.]*16+[0.]*16
        known = {5: -.3, 6: .8, 11: .6}
        second = [known.get(j, 0.) for j in range(16)]+[float(j in known) for j in range(16)]+[0. if j in known else .25 for j in range(16)]
        rows.append([first, second])
    return torch.tensor(rows, dtype=torch.float32), torch.tensor([[0.,1500.]]*2, dtype=torch.float32)


def records_equal(actual, expected):
    require(len(actual) == len(expected) == 2, "RECORD_COUNT")
    compared = 0
    for a,b in zip(actual, expected):
        for name in ("prediction", *FIELDS):
            dtype = torch.bool if name == "initialized" else torch.float64 if name == "elapsed_since_observation_ms" else torch.float32
            x, y = torch.tensor(a[name], dtype=dtype), torch.tensor(b[name], dtype=dtype)
            require(x.shape == y.shape and bool(torch.isfinite(x).all()) and bool(torch.isfinite(y).all()) and torch.equal(x,y), "EXACT_RECORD_PARITY")
            compared += x.numel()
    return compared


def sequence(model, label):
    global INFLIGHT
    x, dt = fixture()
    before_x, before_dt = x.clone(), dt.clone()
    before_parameters = {n:p.detach().clone() for n,p in model.named_parameters()}
    rng = torch.get_rng_state().clone()
    COUNTS["initialCalls"] += 1
    require(totals()["initialCalls"] <= 6, "INITIAL_CAP")
    state = model.initial(2)
    records = []
    with torch.inference_mode():
        for index in range(2):
            remaining()
            limit = 8 if PHASE == "parent" else 4
            require(COUNTS["stepAttempts"] < limit and totals()["stepAttempts"] < 12, "STEP_CAP")
            old = tuple(v.clone() for v in state)
            old_state = state
            COUNTS["stepAttempts"] += 1
            INFLIGHT = {"operation": "step", "model": label, "event": index}
            log({"event": "BEFORE_STEP"})
            prediction, state = model.step(x[:,index], state, dt[:,index])
            COUNTS["stepCompleted"] += 1
            require(all(torch.equal(a,b) for a,b in zip(old,old_state)), "CALLER_STATE_MUTATION")
            require(all(bool(torch.isfinite(v).all()) for v in (prediction,*state)), "NONFINITE_RESULT")
            require(prediction.dtype == torch.float32 and prediction.shape == (2,16) and
                all(v.dtype == torch.float32 and v.shape == (2,8) for v in state[:3]) and
                state.initialized.dtype == torch.bool and state.initialized.shape == (2,) and
                state.elapsed_since_observation_ms.dtype == torch.float64 and state.elapsed_since_observation_ms.shape == (2,), "RESULT_SCHEMA")
            records.append({"prediction": prediction.tolist(), **{name:value.tolist() for name,value in zip(FIELDS,state)}})
            INFLIGHT = None
            log({"event": "AFTER_STEP", "model": label, "eventIndex": index})
    require(torch.equal(x,before_x) and torch.equal(dt,before_dt), "INPUT_MUTATION")
    require(all(torch.equal(p,before_parameters[n]) for n,p in model.named_parameters()), "PARAMETER_MUTATION")
    require(torch.equal(rng,torch.get_rng_state()), "STEP_RNG_MUTATION")
    write(RUN / (label+"-predictions.json"), {"modelClass":type(model).__name__, "records":records,
        "inputStateParameterRngUnchanged":True})
    return records


class UnreadablePath:
    def __fspath__(self):
        raise AssertionError("FILESYSTEM_CONVERSION_BEFORE_FLAG_GUARD")


def rejected(call, expected):
    global INFLIGHT
    remaining(); COUNTS["negativeApiCalls"] += 1
    INFLIGHT = {"operation":"metadata-negative", "expected":expected,
        "unexpectedConstructorReach":"UNKNOWN_IF_FLAG_PRIORITY_FAILS"}
    rng = torch.get_rng_state().clone()
    try:
        call()
    except ValueError as error:
        require(str(error) == expected, "NEGATIVE_ERROR_PRIORITY")
    else:
        raise AssertionError("NEGATIVE_ACCEPTED")
    require(torch.equal(rng,torch.get_rng_state()), "NEGATIVE_RNG_MUTATION")
    INFLIGHT = None
    log({"event":"NEGATIVE_REJECTED", "error":expected})


def metadata(exp):
    default, explicit_false, enabled = exp.plan("cpu"), exp.plan("cpu",coalesced_checks=False), exp.plan("cpu",coalesced_checks=True)
    require(default == explicit_false and "coalescedChecks" not in default and enabled == {**default,"coalescedChecks":True}, "PLAN_DEFAULT_SHAPE")
    hashes = [exp.digest(exp.canonical(p)) for p in (default,explicit_false,enabled)]
    require(hashes[0] == hashes[1] and hashes[0] != hashes[2], "PLAN_HASH")
    require(default["hiddenSizes"] == {"I":600}, "PLAN_METADATA_ONLY_I600")
    for name,plan in (("default",default),("coalesced",enabled)):
        directory = RUN / (name+"-plan"); directory.mkdir()
        write(directory / "run-plan.json",plan)
        require(exp.load_run(directory) == plan, "FROZEN_PLAN_RELOAD")
    for index,bad in enumerate((None,0,1,"true",[],{})):
        rejected(lambda:exp.fresh_model(-1,coalesced_checks=bad),"COALESCED_CHECKS")
        rejected(lambda:exp.load_model(UnreadablePath(),"unused",coalesced_checks=bad),"COALESCED_CHECKS")
        rejected(lambda:exp.plan(None,coalesced_checks=bad),"COALESCED_CHECKS")
        directory = RUN / ("bad-plan-%d"%index); directory.mkdir()
        write(directory / "run-plan.json",{**default,"coalescedChecks":bad})
        rejected(lambda:exp.load_run(directory),"COALESCED_CHECKS")
    directory = RUN / "noncanonical-false-plan"; directory.mkdir()
    write(directory / "run-plan.json",{**default,"coalescedChecks":False})
    rejected(lambda:exp.load_run(directory),"PLAN_OR_SOURCE_CHANGED")
    return {"defaultSha256":hashes[0],"trueSha256":hashes[2],"defaultEqualsExplicitFalse":True,
            "trueAddsOnlyOneField":True,"constructorSize":8,"planHiddenSizeMetadataOnly":600,
            "negativeCases":COUNTS["negativeApiCalls"]}


def parent(exp):
    meta = metadata(exp)
    models = [construct(exp,"fresh",mode) for mode in (False,True)]
    tensors = [m.export_tensors() for m in models]
    require(len(tensors[0]) == len(tensors[1]) == 15 and tuple(tensors[0]) == tuple(tensors[1]) and
            all(torch.equal(tensors[0][n],tensors[1][n]) for n in tensors[0]) and
            all(bool((m.innovation_K == 0).all()) for m in models), "SAME_FRESH_INITIALIZATION")
    with torch.no_grad():
        pattern = ((torch.arange(128,dtype=torch.float32).remainder(7)-3)*.001).reshape(8,16)
        for model in models:
            model.innovation_K.copy_(pattern)
    baseline = sequence(models[0],"fresh-default")
    compared = records_equal(sequence(models[1],"fresh-coalesced"),baseline)
    artifact = RUN / "tiny-artifact"
    manifest = exp.export_model(artifact,models[0],models[0].export_tensors())
    require(set(manifest)=={"format","featureSchema","hiddenSize","weightsSha256"} and manifest["hiddenSize"]==8, "MANIFEST_FOUR_KEYS")
    weight_sha = manifest["weightsSha256"]
    require(sha(artifact / "weights.f32le")==weight_sha,"NEW_WEIGHT_HASH")
    for mode in (False,True):
        model = construct(exp,"load",mode,artifact,weight_sha)
        require(all(torch.equal(tensors[0][n],model.export_tensors()[n]) for n in tensors[0]),"LOADED_TENSORS_EQUAL")
        compared += records_equal(sequence(model,"load-"+("coalesced" if mode else "default")),baseline)
    require(COUNTS["constructionAttempts"]==COUNTS["constructionCompleted"]==4 and
            COUNTS["stepAttempts"]==COUNTS["stepCompleted"]==8 and COUNTS["initialCalls"]==4 and INFLIGHT is None,"PARENT_COUNTS")
    write(RUN / "cold-request.json", {"parentPid":os.getpid(),"parentCounts":dict(COUNTS),"weightSha256":weight_sha,
        "sourceSha256":source_pins(),"referenceRecords":baseline,"deadlineMonotonic":DEADLINE})
    remaining()
    with (RUN / "cold.stdout.log").open("xb") as out, (RUN / "cold.stderr.log").open("xb") as err:
        child = subprocess.run([sys.executable,"-I","-B","-X","utf8",str(Path(__file__)),"_cold","--run-dir",str(RUN),
            "--deadline-monotonic",str(DEADLINE)],env=dict(os.environ),stdin=subprocess.DEVNULL,stdout=out,stderr=err,
            timeout=max(.001,DEADLINE-time.monotonic()),check=False)
    require(child.returncode==0,"COLD_CHILD_FAILED")
    cold = read(RUN / "cold-result.json")
    require(cold["pass"] and cold["pid"] != os.getpid() and cold["parentPid"]==os.getpid() and
            cold["sourceSha256"]==source_pins() and cold["weightSha256"]==weight_sha,"COLD_BINDING")
    combined = {k:COUNTS[k]+cold["counts"][k] for k in COUNTS}
    require(combined["constructionAttempts"]==combined["constructionCompleted"]==6 and
            combined["stepAttempts"]==combined["stepCompleted"]==12 and combined["initialCalls"]==6 and
            all(combined[k]==0 for k in ("backward","optimizer","finiteDifference")),"AGGREGATE_COUNTS")
    require(sha(artifact / "weights.f32le")==weight_sha,"ARTIFACT_CHANGED")
    remaining()
    return {"pass":True,"scope":"H8_ROUTING_ONLY","pid":os.getpid(),"coldPid":cold["pid"],"counts":combined,
        "inflight":None,"metadata":meta,"parentComparedElements":compared,"coldComparedElements":cold["comparedElements"],
        "sourceSha256":source_pins(),"weightSha256":weight_sha,"manifest":manifest,"freshInitializationEqual":True,
        "classNames":[type(m).__name__ for m in models],"oldArtifactsRead":0,"formalTraining":"NOT_RUN",
        "quality":"NOT_RUN","performanceBenchmark":"NOT_RUN","elapsedSeconds":time.monotonic()-STARTED}


def cold(exp):
    global PREFIX
    request = read(RUN / "cold-request.json")
    require(request["parentPid"]!=os.getpid() and request["sourceSha256"]==source_pins(),"COLD_REQUEST_BINDING")
    PREFIX = {k:request["parentCounts"][k] for k in PREFIX}
    require(PREFIX==dict(constructionAttempts=4,constructionCompleted=4,stepAttempts=8,stepCompleted=8,initialCalls=4),"COLD_PREFIX")
    require(request["deadlineMonotonic"]==DEADLINE,"COLD_DEADLINE")
    compared, classes = 0,[]
    for name in ("default","coalesced"):
        frozen = exp.load_run(RUN / (name+"-plan"))
        mode = frozen.get("coalescedChecks",False)
        require(type(mode) is bool and mode is (name=="coalesced"),"COLD_FROZEN_MODE")
        model = construct(exp,"load",mode,RUN / "tiny-artifact",request["weightSha256"])
        classes.append({"coalescedChecks":mode,"modelClass":type(model).__name__,"planSha256":exp.digest(exp.canonical(frozen))})
        compared += records_equal(sequence(model,"cold-"+name),request["referenceRecords"])
    require(COUNTS["constructionAttempts"]==COUNTS["constructionCompleted"]==2 and
            COUNTS["stepAttempts"]==COUNTS["stepCompleted"]==4 and COUNTS["initialCalls"]==2 and INFLIGHT is None,"COLD_COUNTS")
    remaining()
    return {"pass":True,"pid":os.getpid(),"parentPid":request["parentPid"],"counts":dict(COUNTS),"aggregate":totals(),
        "inflight":None,"comparedElements":compared,"modes":classes,"sourceSha256":source_pins(),
        "weightSha256":request["weightSha256"],"environment":{k:os.environ[k] for k in ("TEMP","TMP","TMPDIR","CUDA_VISIBLE_DEVICES")},
        "elapsedSeconds":time.monotonic()-STARTED}


def main():
    global RUN,DEADLINE,STREAM,PHASE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("run","_cold")); parser.add_argument("--run-dir",required=True)
    parser.add_argument("--deadline-monotonic",type=float)
    args = parser.parse_args()
    RUN = Path(args.run_dir).resolve(); PHASE = "parent" if args.phase=="run" else "cold"
    require(RUN.is_absolute() and RUN.is_dir() and ROOT not in RUN.parents and RUN.drive.casefold()!="c:","EXTERNAL_EXISTING_RUN")
    require(all(Path(os.environ[k]).resolve()==RUN / "temp" for k in ("TEMP","TMP","TMPDIR")) and
            os.environ.get("CUDA_VISIBLE_DEVICES")=="-1","BOUND_CPU_ENVIRONMENT")
    DEADLINE = STARTED+55 if PHASE=="parent" else args.deadline_monotonic
    require(type(DEADLINE) is float and 0 < DEADLINE-STARTED <= 55,"FINITE_DEADLINE")
    require(read(RUN / "INDEX.json")["sourceSha256"]==source_pins(),"SOURCE_INDEX_BINDING")
    with (RUN / (PHASE+".once")).open("xb") as marker:
        marker.write(canonical({"pid":os.getpid(),"retry":"NONE"})); marker.flush(); os.fsync(marker.fileno())
    with (RUN / (PHASE+"-progress.jsonl")).open("xb") as stream:
        STREAM = stream
        try:
            remaining(); exp=load_experiment()
            result=parent(exp) if PHASE=="parent" else cold(exp)
            require(source_pins()==read(RUN / "INDEX.json")["sourceSha256"],"SOURCE_CHANGED")
            write(RUN / ("route-result.json" if PHASE=="parent" else "cold-result.json"),result)
            remaining()
        except BaseException as error:
            write(RUN / (PHASE+"-failure.json"),{"status":"FAILED_OR_UNKNOWN","type":type(error).__name__,
                "message":str(error)[:512],"counts":COUNTS,"aggregate":totals(),"inflight":INFLIGHT,"retry":"NONE"})
            raise


if __name__ == "__main__":
    main()
