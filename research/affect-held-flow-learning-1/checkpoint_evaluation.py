"""One bounded post-failure checkpoint analysis; no training or selection entry point."""
from __future__ import annotations

import time
PROCESS_STARTED = time.monotonic()  # Includes heavy imports and launcher setup.

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_spec = importlib.util.spec_from_file_location("held_checkpoint_original", HERE / "experiment.py")
e = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e)
torch = e.torch
SCOPE = "POST_FAILURE_CHECKPOINT_EVALUATION_ONLY"
ORIGINAL_HEAD = "ca0f0cfd069f89fded7acb25e1db41be06793101"
ORIGINAL_PLAN = "f52072f52813dedcc1d925a3f09a9feca76297d5a861bf0925006e8afc3981e4"
WORK_SECONDS, TOTAL_SECONDS = 270, 300
ARMS = ("F", "O", "E")
NEW_SPLITS = ("dev-B", "probabilityMean", "bernoulli", "history", "sparse")
RECEIPTS = {
    "ROOT-RESULT.json": "aad5e33cdf365686ba869dd5e6bb4a1bec5f31aba672935bd2d28abf65b941ba",
    "run/failure.json": "b8e2bcd761c5b75c3895e3c87d34c83ec6c7d2ed50fe888daa8a138ff2759f4f",
    "run/training-evidence.json": "8f3044afd95d2a446faf75022e4b488657409ee94c37e7e473278c98167ee914",
    "run/run-plan.json": "1880777bafa52e02f542a315f189e59b895cea3f11cb7fd24de26d3994f41c95",
    "run/input-manifest.json": "ef045adbffcc69dbf11b1eb4310bf4b013cff96dda06abc60b36529870e4f877",
    "run/evaluation-progress.jsonl": "19effe95bc6fcee46d0846f3466e415f29dc45e9022b2b83c9f24532224a5766",
}
INPUTS = {
    "train-B": (96, "b80649e47408af37a46d4321cee361112a82b80da0d56f68da383c84dd227df6"),
    "dev-A": (48, "c26f3d1ce31cde2a6594f6c44f2826410e56307682b0f63c2305b9a74f2e1323"),
    "dev-B": (48, "db0a34a8578788aea69434229057e05112f2b39f523e53cff963889045242560"),
    "probabilityMean": (24, "adfeabfa202e207585ea9b42c34c3dd5ec6317e892eb06369dd3763e69c1895f"),
    "bernoulli": (192, "0627e3bbd791f35cddbc30d15202df4dca82621fa7655ef4bf208fd9a563c9d5"),
    "history": (24, "8e734bca341bde93a05e863e6185f5fb6d3a28cb4b59c6765cbd6c9f0ed22536"),
    "sparse": (24, "6ad1a76a637839808a3e958194a986947e90ae9d665a3b12b71416f62af3daa5"),
}
SELECTED = {
    "F": {"hidden": 600, "format": "affect-held-observation-flow-v1",
        "weights": "ff67f95385a7f75c9a80ccf03cd78cb1e0743ae40a1c34155dd8f42ddb78e94e",
        "checkpoint": "aeaa102a28c3d8b35dcfd7fdc986b426048aaef202b0cdb09fd98f4ee36773c7",
        "manifestJson": "2c6d2d04471c5c244140a1c837a82437b35879c96282510f09992f0df778b86b",
        "checkpointJson": "5d8dab01f31c14548d9702c8006f59d4fa4736280d030f22bb58a764cf9d1d6b",
        "gpuReference": "dbd6d79214d1ddcd528838e8709646fa17575f90a2d7be20ba8c5d85fdd7a386",
        "cpuReference": "6e08c4a64bc884d6d0e7b7bb36663958b25c1afe8873eedc2e7e0d926d4089f8"},
    "O": {"hidden": 576, "format": "affect-observation-equilibrium-gru-v1",
        "weights": "3687b599b9e0054b2dc0db60f211ae37a4ab12e6fc1946ec187533f9e251716d",
        "checkpoint": "2e5366bb196fe32cb377bf961e5c435139bf40989da141ca03af253058e2ac1d",
        "manifestJson": "51bb76b22b9b1f92820adad4d9aef582aa1c87105815c2a22c4048cc9605c367",
        "checkpointJson": "052bbd52b9efb26195fd7d56228a47bbb4c2479df9241cbb57e2c1668094ef8a",
        "gpuReference": "c020f6dab31a1c0ead454111a304423ebfd1c0dea6f2045f7332f5fd39d4d05c",
        "cpuReference": "aad70238d1ecedb2b2ac5f3b774efa9853542da8840784eb77c1a1374482c25b"},
    "E": {"hidden": 576, "format": "affect-equilibrium-gru-v1",
        "weights": "424e8ac13a6e2e2a2c42b3b9bf90ac7f536e0f90a9bce9c47a4966a1517811f4",
        "checkpoint": "560aebfcc1ff633202ac96155c3c5f02436366de8acc35bcd69e834f077516f8",
        "manifestJson": "87e69811826b777bbec1387de16c087546128f60606f623991b0e6b02f82bb1d",
        "checkpointJson": "00ea72718b74cc3d4dbf9926e30f23ec5b183b0928dad8e9a497e44f1691ba8d",
        "gpuReference": "529b84cf427bcb4d8f74d474c7c931fbb2094ff7bcba5f07d42bfd7ed69018e1",
        "cpuReference": "e1efd71fddef44ff65a85c7b44a75de4c59cf39b605f1be1d877cd41effd44ea"},
}


def analysis_sources():
    paths = [HERE / "POST-FAILURE-EVALUATION-PROTOCOL.md", Path(__file__), ROOT / "test/test-affect-held-checkpoint-evaluation.py"]
    return {p.relative_to(ROOT).as_posix(): e.file_digest(p) for p in paths}


def remaining(deadline, now=None):
    current = time.monotonic() if now is None else now
    e.require(math.isfinite(deadline) and math.isfinite(current) and current < deadline, "ANALYSIS_DEADLINE")
    return deadline-current


def disjoint_paths(original, output):
    old, new = e.external_path(str(original)), e.external_path(str(output))
    e.require(old != new and old not in new.parents and new not in old.parents, "OLD_NEW_ROOTS_MUST_BE_DISJOINT")
    return old, new


def pinned_bytes(path, expected):
    path = Path(path)
    e.require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 512*1024**2, "PINNED_FILE_REQUIRED")
    raw = path.read_bytes()
    e.require(e.digest(raw) == expected, "PINNED_FILE_HASH")
    return raw


def decode_json(raw):
    return json.loads(raw, parse_constant=lambda _: (_ for _ in ()).throw(ValueError("NONFINITE_JSON")))


def pinned_json(path, expected):
    return decode_json(pinned_bytes(path, expected))


def identity(row):
    return [row["family"], row["replicate"], row.get("noiseReplica")]


def validate_original(original, deadline):
    """Official fixed pins only. The author tests this through synthetic internal patches."""
    receipts = {}
    for name, sha in RECEIPTS.items():
        remaining(deadline)
        raw = pinned_bytes(original / name, sha)
        if name.endswith(".json"):
            receipts[name] = decode_json(raw)
    frozen, training, manifest = (receipts["run/"+n] for n in ("run-plan.json", "training-evidence.json", "input-manifest.json"))
    e.require(e.digest(e.canonical(frozen)) == ORIGINAL_PLAN, "ORIGINAL_PLAN_BINDING")
    e.require(frozen["sourceSha256"] == e.source_hashes() and len(frozen["sourceSha256"]) == 16, "ORIGINAL_SOURCE_DRIFT")
    e.require(receipts["run/failure.json"]["status"] == "FAILED_OR_UNKNOWN", "ORIGINAL_FAILURE_REQUIRED")
    e.require(training["budget"] == {"attempted":1296,"cap":1296,"completed":1296,"inflight":None}, "ORIGINAL_UPDATES")
    e.require(frozen["epochs"] == 72 and frozen["updatesPerArm"] == 432 and frozen["totalUpdates"] == 1296, "ORIGINAL_RECIPE")
    e.require(set(manifest["files"]) == set(INPUTS) and not manifest["authorTiny"], "ORIGINAL_INPUT_MANIFEST")
    rows, hashes = {}, dict(RECEIPTS)
    for name, (count, sha) in INPUTS.items():
        remaining(deadline)
        info = manifest["files"][name]
        e.require((info["rowCount"], info["sha256"]) == (count, sha), "INPUT_MANIFEST_PIN")
        values = [decode_json(line) for line in pinned_bytes(original / "run" / (name+".jsonl"), sha).splitlines()]
        e.require(len(values) == count and [e.digest(e.canonical(r)) for r in values] == info["rowSha256"]
                  and [identity(r) for r in values] == info["identities"], "INPUT_ROWS_BINDING")
        e.require(training["datasets"][name] == info, "TRAINING_INPUT_BINDING")
        rows[name] = values; hashes["run/"+name+".jsonl"] = sha
    e.require(all(e.input_coverage(rows).values()), "INPUT_IDENTITY_COVERAGE")
    for arm in ARMS:
        info, pin = training["arms"][arm], SELECTED[arm]
        e.require(info["selectedEpoch"] == 72 and info["updates"] == 432 and info["weightsSha256"] == pin["weights"]
                  and info["allTrainableGroupsHadGradient"] and info["updateScopeValid"] and info["parityPassed"], "SELECTED_TRAINING_EVIDENCE")
        for name, key in (("manifest.json","manifestJson"),("checkpoint.json","checkpointJson"),
                          ("selected-device-reference.json","gpuReference"),("cpu-reference.json","cpuReference"),
                          ("weights.f32le","weights"),("checkpoint.f32le","checkpoint")):
            hashes["run/"+arm+"/"+name] = pin[key]
    remaining(deadline)
    return rows, {"originalPlanSha256":ORIGINAL_PLAN,"oldFiles":hashes,"originalStatus":"FAILED_OR_UNKNOWN",
        "originalHead":ORIGINAL_HEAD,"originalActualUpdates":1296,"newOptimizerUpdates":0}


def load_selected(original, arm, deadline):
    remaining(deadline)
    pin, directory = SELECTED[arm], original / "run" / arm
    manifest = pinned_json(directory / "manifest.json", pin["manifestJson"])
    checkpoint = pinned_json(directory / "checkpoint.json", pin["checkpointJson"])
    e.require(manifest["format"] == pin["format"] and manifest["hiddenSize"] == pin["hidden"]
              and manifest["weightsSha256"] == pin["weights"], "SELECTED_MANIFEST_BINDING")
    e.require(checkpoint["epoch"] == 72 and checkpoint["planSha256"] == ORIGINAL_PLAN
              and checkpoint["weightsSha256"] == pin["weights"] and checkpoint["checkpointSha256"] == pin["checkpoint"]
              and checkpoint["restorable"] is False, "SELECTED_CHECKPOINT_DECLARATION")
    e.require(e.file_digest(directory / "checkpoint.f32le") == pin["checkpoint"], "CHECKPOINT_BINARY_PIN")
    e.require(e.prior.checkpoint_binding(directory, pin["weights"], ORIGINAL_PLAN, 72, 432), "SELECTED_ADAM_BINDING")
    model, actual = e.load_model(directory, pin["weights"])
    e.require(actual == manifest and model.hidden_size == pin["hidden"], "LOADER_MANIFEST_DRIFT")
    remaining(deadline)
    return model, {"weightsSha256":pin["weights"],"checkpointSha256":pin["checkpoint"],"selectedEpoch":72,
                   "originalOptimizerSteps":432,"newOptimizerUpdates":0,"checkpointBinding":True}


def prediction_tensors(value, rows, weight_hash):
    e.require(value["weightsSha256"] == weight_hash, "PREDICTION_WEIGHT_BINDING")
    predicted = tuple(torch.tensor(value[k], dtype=torch.float32) for k in ("eventPredictions", "quietPredictions"))
    expected = ((len(rows),len(rows[0]["events"]),16), (len(rows),len(rows[0]["quietIndices"]),len(e.data.HORIZONS),16))
    e.require(all(tuple(v.shape) == shape and bool(torch.isfinite(v).all()) for v, shape in zip(predicted,expected)), "PREDICTION_SHAPE_FINITE")
    return predicted


def references(original, arm, rows):
    pin = SELECTED[arm]
    values = {label: prediction_tensors(pinned_json(original / "run" / arm / name, pin[key]), rows, pin["weights"])
              for label,name,key in (("gpu","selected-device-reference.json","gpuReference"),("cpu","cpu-reference.json","cpuReference"))}
    error = max(float((a-b).abs().max()) for a,b in zip(values["gpu"], values["cpu"]))
    e.require(error <= e.PARITY_TOLERANCE, "PERSISTED_REFERENCE_PARITY")
    return values, {"provenance":"REUSED_PERSISTED","gpuReferenceSha256":pin["gpuReference"],
        "cpuReferenceSha256":pin["cpuReference"],"weightsSha256":pin["weights"],
        "scalarCount":sum(v.numel() for v in values["gpu"]),"originalWorkerParityMaxAbs":error,"newForwardCalls":0}


def progress(handle, value):
    handle.write(e.canonical(value)+b"\n"); handle.flush(); os.fsync(handle.fileno())


def prediction_payload(predictions, weight_hash, **extra):
    return {"weightsSha256":weight_hash,"eventPredictions":predictions[0].tolist(),
            "quietPredictions":predictions[1].tolist(),**extra}


def persist_rollout(model, packed, rows, run, relative, arm, split, deadline, stream, batch_size=16):
    directory = run / relative
    directory.mkdir(parents=True)
    chunks, receipts = [], []
    for start in range(0,len(rows),batch_size):
        remaining(deadline)
        stop = min(start+batch_size,len(rows))
        item = {"arm":arm,"split":split,"start":start,"stop":stop,"provenance":"NEW_FORWARD"}
        progress(stream,{**item,"status":"INFLIGHT"})
        counter = dict(eventCalls=0,eventRows=0,quietCalls=0,quietRows=0)
        predicted = tuple(v.cpu() for v in e.rollout(model,e.batch_from(packed,list(range(start,stop))),
                          batch_size=batch_size,counter=counter,deadline=deadline))
        # A just-finished batch is durable even if it crossed the cooperative cutoff.
        payload = prediction_payload(predicted,SELECTED[arm]["weights"],**item,inputSha256=INPUTS[split][1],
                                     identities=[identity(r) for r in rows[start:stop]],counter=counter)
        prediction_tensors(payload,rows[start:stop],SELECTED[arm]["weights"])
        path = directory / ("batch-%04d.json" % start)
        e.write_json(path,payload)  # Exclusive creation, flush+fsync before COMMITTED.
        receipt = {**item,"path":path.relative_to(run).as_posix(),"sha256":e.file_digest(path),"counter":counter,
                   "scalarCount":sum(v.numel() for v in predicted)}
        progress(stream,{**receipt,"status":"COMMITTED"})
        receipts.append(receipt);chunks.append(predicted)
    return tuple(torch.cat([p[i] for p in chunks]) for i in (0,1)), receipts


def file_receipt(run, path, **extra):
    return {"path":path.relative_to(run).as_posix(),"sha256":e.file_digest(path),**extra}


def read_output(run, receipt):
    path = run / receipt["path"]
    e.require(not Path(receipt["path"]).is_absolute() and run.resolve() in path.resolve().parents, "OUTPUT_PATH_ESCAPE")
    return pinned_json(path,receipt["sha256"])


def gpu_evaluate(original, run, rows, deadline, device):
    batches = {s:e.pack(rows[s],device) for s in ("dev-A",)+NEW_SPLITS}
    outputs, reused, forwards, quiet, bindings = {}, {}, {}, {}, {}
    (run / "reused").mkdir(); (run / "quiet").mkdir()
    with (run / "gpu-progress.jsonl").open("xb") as stream:
        for arm in ARMS:
            remaining(deadline)
            refs, reuse = references(original,arm,rows["dev-A"])
            path = run / "reused" / (arm+"-dev-A.json")
            e.write_json(path,prediction_payload(refs["gpu"],SELECTED[arm]["weights"],**{
                k:v for k,v in reuse.items() if k != "weightsSha256"},inputSha256=INPUTS["dev-A"][1]))
            reused[arm] = file_receipt(run,path,**reuse)
            outputs[arm] = {"dev-A":refs["gpu"]}
            progress(stream,{"arm":arm,"split":"dev-A","status":"COMMITTED",**reused[arm]})
            model, bindings[arm] = load_selected(original,arm,deadline)
            model.to(device)
            forwards[arm] = {}
            for split in NEW_SPLITS:
                outputs[arm][split],forwards[arm][split] = persist_rollout(model,batches[split],rows[split],run,
                    "new-forward/"+arm+"/"+split,arm,split,deadline,stream)
            quiet[arm] = {}
            for cadence in ("A","B"):
                remaining(deadline)
                progress(stream,{"arm":arm,"operation":"quiet-"+cadence,"status":"INFLIGHT"})
                counter = dict(eventCalls=0,eventRows=0,quietCalls=0,quietRows=0)
                result = e.quiet_insertion(model,batches["dev-"+cadence],counter)
                path = run / "quiet" / (arm+"-"+cadence+".json")
                e.write_json(path,{"arm":arm,"cadence":cadence,"weightsSha256":SELECTED[arm]["weights"],
                    "inputSha256":INPUTS["dev-"+cadence][1],"provenance":"NEW_FORWARD","counter":counter,"result":result})
                quiet[arm][cadence] = file_receipt(run,path,counter=counter,complete=True,passed=result["pass"])
                progress(stream,{"arm":arm,"operation":"quiet-"+cadence,"status":"COMMITTED",**quiet[arm][cadence]})
            model.cpu(); del model
    remaining(deadline)
    metrics = e.summarize(outputs,{s:rows[s] for s in batches},{s:e.cpu_batch(b) for s,b in batches.items()})
    decision = e.quality_decision(metrics)
    remaining(deadline)
    e.write_json(run / "metrics.json",e.json_safe({"scope":SCOPE,"metrics":metrics,"qualityDecision":decision}))
    return {"scope":SCOPE,"pid":os.getpid(),"device":str(device),"bindings":bindings,"reused":reused,
        "forwards":forwards,"quiet":quiet,"metrics":file_receipt(run,run / "metrics.json"),
        "qualityDecision":decision,"allocator":e.gpu_allocator_limit(device),"gpu":e.gpu_stats(device),
        "actualOptimizerUpdates":0,"originalExperimentStatus":"FAILED_OR_UNKNOWN","formalSealed":"NOT_RUN"}


def cold_evaluate(original, run, rows, deadline, launcher_pid):
    e.require(os.getpid() != launcher_pid,"FRESH_PROCESS_REQUIRED")
    batch, arms = e.pack(rows["dev-A"],torch.device("cpu")), {}
    with (run / "cold-progress.jsonl").open("xb") as stream:
        for arm in ARMS:
            model,binding = load_selected(original,arm,deadline)
            refs,reuse = references(original,arm,rows["dev-A"])
            predicted,receipts = persist_rollout(model,batch,rows["dev-A"],run,"cold/"+arm+"/dev-A",arm,"dev-A",deadline,stream)
            errors = {label:max(float((a-b).abs().max()) for a,b in zip(predicted,values)) for label,values in refs.items()}
            remaining(deadline)
            progress(stream,{"arm":arm,"operation":"golden","status":"INFLIGHT"})
            golden = e.golden(model,SELECTED[arm]["weights"],rows["dev-A"][0])
            e.require(golden["weightsSha256"] == SELECTED[arm]["weights"] and len(golden["frames"]) == 16 and
                all(len(f["predictions"]) == 16 and all(e.finite(v) for v in f["predictions"]) for f in golden["frames"]), "GOLDEN_COMPLETE")
            path = run / "cold" / arm / "golden.json"
            e.write_json(path,golden)
            golden_receipt = file_receipt(run,path,frames=16,forwardCalls=16,scalarCount=256,complete=True)
            progress(stream,{"arm":arm,"operation":"golden","status":"COMMITTED",**golden_receipt})
            arms[arm] = {"binding":binding,"forwards":receipts,"golden":golden_receipt,"comparisonMaxAbs":errors,
                "comparedScalarsPerReference":reuse["scalarCount"],"pass":all(v <= e.PARITY_TOLERANCE for v in errors.values())}
            e.write_json(run / ("cold-"+arm+"-report.json"),arms[arm])
            del model
    return {"scope":SCOPE,"freshProcess":True,"pid":os.getpid(),"launcherPid":launcher_pid,"device":"cpu",
        "arms":arms,"pass":all(v["pass"] for v in arms.values()),"tolerance":e.PARITY_TOLERANCE,
        "actualOptimizerUpdates":0,"typescriptParity":"NOT_RUN","cudaInitialized":torch.cuda.is_initialized()}


def verify_batches(run, receipts, arm, split):
    position, calls = 0, 0
    for receipt in receipts:
        value = read_output(run,receipt)
        stop = value["stop"]
        e.require(value["start"] == position and position < stop <= INPUTS[split][0] and stop-position <= 16,
                  "BATCH_CONTIGUOUS_COVERAGE")
        e.require(value["arm"] == arm and value["split"] == split and value["provenance"] == "NEW_FORWARD"
                  and value["weightsSha256"] == SELECTED[arm]["weights"] and value["inputSha256"] == INPUTS[split][1], "BATCH_BINDING")
        p,q = (torch.tensor(value[k],dtype=torch.float32) for k in ("eventPredictions","quietPredictions"))
        expected_t,expected_q = (191,3) if split in ("probabilityMean","bernoulli") else (35,2) if split in ("history","sparse") else (96,3)
        n = stop-position
        e.require(tuple(p.shape) == (n,expected_t,16) and tuple(q.shape) == (n,expected_q,5,16) and
                  bool(torch.isfinite(p).all()) and bool(torch.isfinite(q).all()), "PERSISTED_BATCH_SHAPE_FINITE")
        expected_counter = {"eventCalls":expected_t,"eventRows":n*expected_t,"quietCalls":expected_q*5,"quietRows":n*expected_q*5}
        e.require(value["counter"] == receipt["counter"] == expected_counter and
                  receipt["scalarCount"] == p.numel()+q.numel(), "PERSISTED_BATCH_COUNTERS")
        position = stop; calls += expected_t+expected_q*5
    e.require(position == INPUTS[split][0],"MISSING_BATCH_PREDICTIONS")
    return calls


def completion_checks(run, gpu, cold):
    """Re-read completed output bytes. Missing/partial files cannot become a PASS."""
    try:
        e.require(set(gpu["forwards"]) == set(gpu["quiet"]) == set(gpu["reused"]) == set(cold["arms"]) == set(ARMS), "ARM_COVERAGE")
        e.require(cold["freshProcess"] and cold["pid"] != cold["launcherPid"] and not cold["cudaInitialized"], "COLD_PROCESS_PROOF")
        gpu_calls,cpu_calls,numeric = 0,0,True
        for arm in ARMS:
            e.require(set(gpu["forwards"][arm]) == set(NEW_SPLITS),"SPLIT_COVERAGE")
            reused = read_output(run,gpu["reused"][arm])
            e.require(reused["provenance"] == "REUSED_PERSISTED" and reused["newForwardCalls"] == 0
                and reused["weightsSha256"] == SELECTED[arm]["weights"] and reused["inputSha256"] == INPUTS["dev-A"][1]
                and reused["gpuReferenceSha256"] == SELECTED[arm]["gpuReference"]
                and reused["cpuReferenceSha256"] == SELECTED[arm]["cpuReference"],"REUSE_BINDING")
            p,q = (torch.tensor(reused[k]) for k in ("eventPredictions","quietPredictions"))
            e.require(tuple(p.shape) == (INPUTS["dev-A"][0],96,16) and tuple(q.shape) == (INPUTS["dev-A"][0],3,5,16)
                      and bool(torch.isfinite(p).all()) and bool(torch.isfinite(q).all()) and
                      reused["scalarCount"] == p.numel()+q.numel(),"REUSE_PERSISTED_SHAPE_FINITE")
            for split in NEW_SPLITS:
                gpu_calls += verify_batches(run,gpu["forwards"][arm][split],arm,split)
            e.require(set(gpu["quiet"][arm]) == {"A","B"},"QUIET_COVERAGE")
            for cadence,receipt in gpu["quiet"][arm].items():
                value = read_output(run,receipt)
                n = INPUTS["dev-"+cadence][0]
                expected = {"eventCalls":96,"eventRows":96*n,"quietCalls":75,"quietRows":75*n}
                e.require(receipt["complete"] and value["counter"] == receipt["counter"] == expected and
                    value["weightsSha256"] == SELECTED[arm]["weights"] and value["inputSha256"] == INPUTS["dev-"+cadence][1]
                    and value["result"]["endpoints"] == n*15,"QUIET_COMPLETION")
                numeric &= value["result"]["pass"] and receipt["passed"]
                gpu_calls += 171
            result = cold["arms"][arm]
            cpu_calls += verify_batches(run,result["forwards"],arm,"dev-A")
            golden = read_output(run,result["golden"])
            e.require(result["golden"]["complete"] and len(golden["frames"]) == result["golden"]["frames"] == 16 and
                result["golden"]["forwardCalls"] == 16 and result["golden"]["scalarCount"] == 256 and
                golden["weightsSha256"] == SELECTED[arm]["weights"] and
                all(len(f["predictions"]) == 16 and all(e.finite(v) for v in f["predictions"]) for f in golden["frames"]),"GOLDEN_COMPLETION")
            e.require(result["comparedScalarsPerReference"] == INPUTS["dev-A"][0]*(96+15)*16,"COLD_FULL_SCALAR_COUNT")
            e.require(set(result["comparisonMaxAbs"]) == {"gpu","cpu"},"BOTH_COLD_REFERENCE_COMPARISONS_REQUIRED")
            numeric &= result["pass"] and all(e.finite(v) and 0 <= v <= e.PARITY_TOLERANCE for v in result["comparisonMaxAbs"].values())
            cpu_calls += 16
        metrics = read_output(run,gpu["metrics"])
        e.require(metrics["qualityDecision"] == gpu["qualityDecision"],"QUALITY_REPORT_BINDING")
        return {"coveragePass":True,"numericalPass":bool(numeric),"newGpuBatchStepCalls":gpu_calls,"newCpuBatchStepCalls":cpu_calls,
                "qualityPass":gpu["qualityDecision"]["qualityPass"]}
    except (ValueError,KeyError,TypeError,OSError,RuntimeError) as error:
        return {"coveragePass":False,"numericalPass":False,"qualityPass":False,"failure":type(error).__name__+":"+str(error)[:256]}


def setup_run(original, run, started):
    original,run = disjoint_paths(original,run)
    e.require(original.is_dir(),"ORIGINAL_ROOT_REQUIRED")
    remaining(started+WORK_SECONDS)
    run.mkdir()  # Existing/consumed directories are never resumed.
    (run / "temp").mkdir()
    index = {"scope":SCOPE,"originalRoot":str(original),"runRoot":str(run),"originalHead":ORIGINAL_HEAD,
        "originalPlanSha256":ORIGINAL_PLAN,"analysisSources":analysis_sources(),"startedMonotonic":started,
        "workDeadline":started+WORK_SECONDS,"hardDeadline":started+TOTAL_SECONDS,"launcherPid":os.getpid(),
        "device":"cuda:0","newOptimizerUpdates":0,"originalExperimentStatus":"FAILED_OR_UNKNOWN"}
    e.write_json(run / "INDEX.json",index)
    e.write_json(run / "invocation.once.json",{"scope":SCOPE,"indexSha256":e.file_digest(run / "INDEX.json"),"retry":"NONE"})
    return original,run,index


def child_environment(run, cpu=False):
    env = {**os.environ,**{key:str(run / "temp") for key in ("TEMP","TMP","TMPDIR")},
           "PYTHONDONTWRITEBYTECODE":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    return env


def run_child(command, run, label, deadline, environment):
    with (run / (label+".stdout.log")).open("xb") as out,(run / (label+".stderr.log")).open("xb") as err:
        child = subprocess.run(command,env=environment,stdin=subprocess.DEVNULL,stdout=out,stderr=err,
                               timeout=remaining(deadline),check=False)
    e.require(child.returncode == 0,"ANALYSIS_CHILD_FAILED_"+label)


def phase(run, name, index_sha):
    index = pinned_json(run / "INDEX.json",index_sha)
    e.require(index["scope"] == SCOPE and index["analysisSources"] == analysis_sources() and index["device"] == "cuda:0", "ANALYSIS_SOURCE_BINDING")
    e.require(index["workDeadline"] == index["startedMonotonic"]+WORK_SECONDS and
              index["hardDeadline"] == index["startedMonotonic"]+TOTAL_SECONDS,"FROZEN_DEADLINES")
    original,run = disjoint_paths(index["originalRoot"],run)
    e.require(str(run) == index["runRoot"] and (run / "invocation.once.json").is_file(),"INVOCATION_BINDING")
    e.write_json(run / (name+"-started.once.json"),{"pid":os.getpid(),"indexSha256":index_sha})
    try:
        deadline = index["workDeadline"]
        remaining(deadline)
        device = e.configure("cuda:0" if name == "gpu" else "cpu",e.data.SEED)
        e.write_json(run / (name+"-allocator.json"),e.gpu_allocator_limit(device))
        rows,validation = validate_original(original,deadline)
        e.write_json(run / (name+"-original-validation.json"),validation)
        report = gpu_evaluate(original,run,rows,deadline,device) if name == "gpu" else cold_evaluate(original,run,rows,deadline,index["launcherPid"])
        remaining(deadline)
        e.write_json(run / (name+"-report.json"),report)
    except BaseException as error:
        e.write_json(run / (name+"-failure.json"),{"status":"FAILED_OR_UNKNOWN","type":type(error).__name__,"message":str(error)[:512],
            "newOptimizerUpdates":0,"originalExperimentStatus":"FAILED_OR_UNKNOWN","elapsedSeconds":time.monotonic()-index["startedMonotonic"],"retry":"NONE"})
        raise


def finish_analysis(run, index):
    remaining(index["hardDeadline"])
    gpu,cold = e.read_json(run / "gpu-report.json"),e.read_json(run / "cpu-report.json")
    e.require(cold["launcherPid"] == index["launcherPid"],"COLD_PARENT_BINDING")
    checks = completion_checks(run,gpu,cold)
    old = e.read_json(run / "gpu-original-validation.json")
    for name,sha in old["oldFiles"].items():
        remaining(index["hardDeadline"])
        e.require(e.file_digest(Path(index["originalRoot"]) / name) == sha,"ORIGINAL_FILES_CHANGED")
    elapsed = time.monotonic()-index["startedMonotonic"]
    budget_pass = elapsed < TOTAL_SECONDS
    report = {"scope":SCOPE,"status":"ANALYSIS_COMPLETED" if checks["coveragePass"] and budget_pass else "ANALYSIS_INCOMPLETE",
        **checks,"analysisPass":all(checks[k] for k in ("coveragePass","numericalPass","qualityPass")) and budget_pass,
        "budgetPass":budget_pass,"elapsedSeconds":elapsed,"originalFilesUnchanged":True,"originalExperimentStatus":"FAILED_OR_UNKNOWN",
        "original900SecondResult":"UNCHANGED_FAILURE","newOptimizerUpdates":0,"checkpointEpoch":72,
        "gpuReportSha256":e.file_digest(run / "gpu-report.json"),"coldReportSha256":e.file_digest(run / "cpu-report.json"),
        "metricsSha256":gpu["metrics"]["sha256"],"typescriptParity":"NOT_RUN","formalSealed":"NOT_RUN"}
    e.write_json(run / "checkpoint-analysis.json",report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command",required=True)
    execute = sub.add_parser("evaluate")
    execute.add_argument("--original-root",required=True);execute.add_argument("--run-dir",required=True)
    execute.add_argument("--device",choices=("cuda:0",),required=True)
    for name in ("_gpu","_cpu"):
        child = sub.add_parser(name);child.add_argument("--run-dir",required=True);child.add_argument("--index-sha256",required=True)
    args = parser.parse_args();e.check_temp_binding()
    run = e.external_path(args.run_dir)
    if args.command != "evaluate":
        return phase(run,args.command[1:],args.index_sha256)
    original,run,index = setup_run(args.original_root,run,PROCESS_STARTED)
    try:
        index_sha = e.file_digest(run / "INDEX.json")
        for name in ("gpu","cpu"):
            remaining(index["workDeadline"])
            command = [sys.executable,"-I","-B",str(Path(__file__)),"_"+name,"--run-dir",str(run),"--index-sha256",index_sha]
            run_child(command,run,name,index["hardDeadline"],child_environment(run,cpu=name=="cpu"))
        result = finish_analysis(run,index)
        e.require(result["coveragePass"] and result["budgetPass"],"ANALYSIS_INCOMPLETE")
    except BaseException as error:
        e.write_json(run / "failure.json",{"scope":SCOPE,"status":"FAILED_OR_UNKNOWN","type":type(error).__name__,"message":str(error)[:512],
            "elapsedSeconds":time.monotonic()-PROCESS_STARTED,"newOptimizerUpdates":0,"originalExperimentStatus":"FAILED_OR_UNKNOWN","retry":"NONE"})
        raise


if __name__ == "__main__":
    main()
