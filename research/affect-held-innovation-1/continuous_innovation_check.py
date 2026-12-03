"""One synthetic H8 continuous-innovation check; never invokes formal training."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CAPS = {"construct": 8, "step": 48, "backward": 1, "optimizer": 1}
FIELDS = ("h", "mu", "tau", "initialized", "elapsed_since_observation_ms")
BINARY = (2, 3, 10)
MODES = ((False, False), (True, False), (False, True), (True, True))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, sort_keys=True, allow_nan=False, separators=(",", ":"))
        handle.write("\n"); handle.flush(); os.fsync(handle.fileno())


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check(valid, label):
    if not valid:
        raise AssertionError(label)


def rejected(function, code):
    try:
        function()
    except ValueError as error:
        check(str(error) == code, "wrong rejection: "+str(error))
    else:
        raise AssertionError("missing rejection: "+code)


def flags(mode):
    return dict(coalesced_checks=mode[0], continuous_innovation=mode[1])


class Calls:
    """This one fixture's cap, persisted before/after each actual dynamic call."""
    def __init__(self, root, phase, deadline, prior=None):
        self.deadline, self.phase = deadline, phase
        self.attempted = dict(prior["attempted"]) if prior else dict.fromkeys(CAPS, 0)
        self.completed = dict(prior["completed"]) if prior else dict.fromkeys(CAPS, 0)
        self.inflight = None
        self.stream = (root / (phase+"-calls.jsonl")).open("x", encoding="utf-8")

    def receipt(self):
        return {"attempted": dict(self.attempted), "completed": dict(self.completed), "inflight": self.inflight}

    def log(self, phase):
        self.stream.write(json.dumps({"phase": phase, "pid": os.getpid(), **self.receipt()}, sort_keys=True)+"\n")
        self.stream.flush(); os.fsync(self.stream.fileno())

    def call(self, kind, label, function):
        check(time.monotonic() < self.deadline, "cooperative deadline")
        check(self.inflight is None and self.attempted[kind] < CAPS[kind], "call cap/unknown")
        self.attempted[kind] += 1; self.inflight = {"kind": kind, "label": label}
        self.log("BEFORE")
        value = function()
        self.completed[kind] += 1; self.inflight = None; self.log("AFTER")
        return value


def state_values(state):
    return {k: getattr(state, k).detach().clone() for k in FIELDS}


def equal_tensors(torch, first, second, label):
    check(set(first) == set(second), label+" keys")
    for key in first:
        check(torch.equal(first[key], second[key]), label+"/"+key)
        if first[key].dtype != torch.bool:
            check(bool(torch.isfinite(first[key]).all()), label+" finite/"+key)


def result_values(prediction, state):
    return {"prediction": prediction.detach().clone(), **state_values(state)}


def step(calls, torch, model, x, state, dt, label, **kwargs):
    before = {"x": x.detach().clone(), "dt": dt.detach().clone(), **state_values(state)}
    parameters = {n: p.detach().clone() for n, p in model.named_parameters()}
    rng = torch.get_rng_state().clone()
    out = calls.call("step", label, lambda: model.step(x, state, dt, **kwargs))
    equal_tensors(torch, before, {"x": x, "dt": dt, **state_values(state)}, label+" unchanged inputs/state")
    equal_tensors(torch, parameters, dict(model.named_parameters()), label+" unchanged parameters")
    check(torch.equal(rng, torch.get_rng_state()), label+" RNG")
    check(bool((out[1].h.detach().abs() <= 1).all()), label+" bounded")
    result_values(*out)  # Conversion only; no extra model call.
    return out


def fixture(torch, k):
    values = torch.full((2, 16), .5)
    values[:, [5,11]] = 0.
    x = torch.cat((values, torch.ones_like(values), torch.zeros_like(values)), dim=1)
    binary = x.clone(); binary[:,2] = 1.; binary[:,3] = 0.; binary[:,10] = 1.
    continuous = x.clone(); continuous[:,1] = .7; continuous[:,5] = .4
    hidden = torch.full((2,8), .2)
    state = k.HeldHistoryFlowState(hidden, torch.full_like(hidden, -.1), torch.full_like(hidden, 60000.),
        torch.ones(2, dtype=torch.bool), torch.zeros(2, dtype=torch.float64))
    return x, binary, continuous, state, torch.zeros(2, dtype=torch.float64)


def sequence(calls, torch, model, inputs, label):
    state = model.initial(2)
    results = []
    for index, x in enumerate(inputs):
        prediction, state = step(calls, torch, model, x, state, torch.full((2,), 1000.*index, dtype=torch.float64),
                                 label+"/"+str(index))
        results.append(result_values(prediction, state))
    return results


def as_json(results):
    return [{k: v.tolist() for k, v in row.items()} for row in results]


def metadata_checks(root, exp, k):
    plans = [exp.plan("cpu", **flags(mode)) for mode in MODES]
    check(plans[0] == exp.plan("cpu"), "default/explicit false plan")
    check("continuousInnovation" not in plans[0] and "coalescedChecks" not in plans[0], "default keys")
    check({**plans[0], "coalescedChecks": True} == plans[1], "only coalesced plan field")
    for mode, frozen in zip(MODES, plans):
        arm = "J" if mode[1] else "I"
        check(frozen["arms"] == [arm] and frozen["hiddenSizes"] == {arm:600}, "metadata only formal shape")
        if mode[1]:
            check(frozen["artifactFormat"] == k.CONTINUOUS_FORMAT and frozen["innovationZeroSlots"] == [2,3,10], "J format")
            check(frozen["continuousProtocolSha256"] == sha(HERE / "CONTINUOUS-INNOVATION-PROTOCOL.md"), "protocol binding")
        directory = root / ("plan-"+str(MODES.index(mode))); directory.mkdir()
        write(directory / "run-plan.json", frozen)
        check(exp.load_run(directory) == frozen, "plan reload")
    class ForbiddenPath:
        def __fspath__(self):
            raise AssertionError("non-bool reached file access")
    negative = 0
    for field, code in (("continuous_innovation", "CONTINUOUS_INNOVATION"), ("coalesced_checks", "COALESCED_CHECKS")):
        for bad in (0, 1, None, "true", []):
            for fn in (lambda: exp.fresh_model(8, **{field: bad}),
                       lambda: k.load_model(ForbiddenPath(), "not-read", **{field: bad}),
                       lambda: exp.plan("cpu", **{field: bad})):
                rejected(fn, code); negative += 1
        directory = root / ("bad-"+field); directory.mkdir()
        frozen = dict(plans[0]); frozen["continuousInnovation" if field == "continuous_innovation" else "coalescedChecks"] = 1
        write(directory / "run-plan.json", frozen)
        rejected(lambda: exp.load_run(directory), code); negative += 1
    return {"plans": len(plans), "nonBoolRejections": negative, "formalH600Constructed": False}


def parent_run(root, calls, exp, k, torch):
    metadata = metadata_checks(root, exp, k)
    models = []
    for mode in MODES:
        before = torch.get_rng_state().clone()
        model = calls.call("construct", "fresh/"+str(mode), lambda: exp.fresh_model(8, **flags(mode)))
        check(type(model) is k.model_class(**flags(mode)), "fresh exact type")
        check(torch.equal(before, torch.get_rng_state()), "fresh RNG preserved")
        models.append(model)
    native = k.snapshot(models[0])
    check(len(native) == 15 and bool((native["innovation_K"] == 0).all()), "native 15/K0")
    for model in models[1:]:
        equal_tensors(torch, native, k.snapshot(model), "same native initialization")
    with torch.no_grad():
        for model in models:
            model.innovation_K.fill_(.05)
            model.head.weight.zero_(); model.head.bias.zero_(); model.rate.weight.fill_(.001)
    x, binary, continuous, state, dt = fixture(torch, k)
    results = {}
    with torch.no_grad():
        for label, inputs in (("neutral",x), ("binary",binary), ("continuous",continuous)):
            results[label] = [step(calls, torch, m, inputs, state, dt, label+"/"+str(i)) for i,m in enumerate(models)]
            for a,b in ((0,1),(2,3)):
                equal_tensors(torch, result_values(*results[label][a]), result_values(*results[label][b]), label+" coalesced")
        for index in (2,3):
            check(torch.equal(results["binary"][index][1].h, state.h), "J binary direct correction zero")
            check(not torch.equal(results["continuous"][index][1].h, state.h), "J continuous correction nonzero")
            check(not torch.equal(results["neutral"][index][1].mu, results["binary"][index][1].mu), "binary encoder/mu retained")
            check(not torch.equal(results["neutral"][index][1].tau, results["binary"][index][1].tau), "binary rate retained")
        check(not torch.equal(results["binary"][0][1].h, state.h), "I binary direct correction nonzero")
        for label in results:
            for key in ("mu", "tau", "elapsed_since_observation_ms"):
                check(torch.equal(getattr(results[label][0][1],key), getattr(results[label][2][1],key)), "uncorrected rate/mu ordering")
        expected = state.h + (1-state.h.abs())*torch.tanh(torch.full_like(state.h, .05*(.2+.2)))
        check(float((results["continuous"][2][1].h-expected).abs().max()) <= 2e-6, "signed slot5 normalization")
        first = [step(calls, torch, m, binary, m.initial(2), dt, "first/"+str(i)) for i,m in enumerate(models)]
        for value in first[1:]:
            equal_tensors(torch, result_values(*first[0]), result_values(*value), "first ignores K/D")
        missing = torch.zeros_like(x); confidence = missing.clone(); confidence[:,6] = .8; confidence[:,22] = 1
        masked = x.clone(); masked[:,list(BINARY)] = 0.; masked[:,[16+i for i in BINARY]] = 0.
        quiet_errors = []
        for i in (2,3):
            m = models[i]
            absent = step(calls, torch, m, missing, state, dt, "allmissing/"+str(i))
            equal_tensors(torch, state_values(state), state_values(absent[1]), "allmissing unchanged dt0")
        for i in (2,3):
            m = models[i]
            direct = step(calls, torch, m, missing, state, dt+3000, "quiet-direct/"+str(i), event=False)
            half = step(calls, torch, m, missing, state, dt+1000, "quiet-part1/"+str(i), event=False)
            split = step(calls, torch, m, missing, half[1], dt+2000, "quiet-part2/"+str(i), event=False)
            error = max(float((a-b).abs().max()) for key in ("prediction","h","mu","tau")
                        for a,b in [(result_values(*direct)[key],result_values(*split)[key])])
            quiet_errors.append(error); check(error <= 2e-6, "quiet closure")
            check(torch.equal(direct[1].elapsed_since_observation_ms, split[1].elapsed_since_observation_ms), "quiet clock exact")
        for i in (2,3):
            reset = step(calls, torch, models[i], binary, state, dt, "reset/"+str(i), reset=True)
            equal_tensors(torch, result_values(*first[i]), result_values(*reset), "reset equals first")
        for i in (2,3):
            c = step(calls, torch, models[i], confidence, state, dt, "confidence/"+str(i))
            check(not torch.equal(c[1].h,state.h), "confidence direct correction retained")
        for i in (2,3):
            masked_result = step(calls, torch, models[i], masked, state, dt, "masked-binary/"+str(i))
            check(torch.equal(masked_result[1].h,state.h), "masked binary no correction")
    check(calls.completed["step"] == 30, "mechanism step budget")
    write(root / "mechanisms.json", {"metadata": metadata, "quietMaxAbs": max(quiet_errors),
        "binaryHiddenCorrectionJ": float((results["binary"][2][1].h-state.h).abs().max()),
        "binaryHiddenCorrectionI": float((results["binary"][0][1].h-state.h).abs().max()),
        "continuousHiddenCorrectionJ": float((results["continuous"][2][1].h-state.h).abs().max()),
        "sameInitialization": True, "binaryStillConditionsMuAndTau": True, "counts": calls.receipt()})
    # Fixture restoration precedes the one learning attempt; no constructor/replay.
    with torch.no_grad():
        for model in models:
            model.head.weight.copy_(native["weight_out"]); model.head.bias.copy_(native["bias_out"])
            model.rate.weight.copy_(native["weight_tau"])
    learned = models[3]
    initial = k.snapshot(learned)
    optimizer = torch.optim.Adam(learned.parameters(), lr=1e-4, betas=(.9,.999), eps=1e-8,
                                 weight_decay=0., foreach=False, fused=False)
    optimizer.zero_grad(set_to_none=True)
    state0 = learned.initial(2)
    _, state1 = step(calls, torch, learned, binary, state0, dt, "learning/first")
    prediction, _ = step(calls, torch, learned, continuous, state1, dt+1000, "learning/second")
    loss = (k.normalized(prediction)-.7).square().mean()
    calls.call("backward", "one-real-loss", loss.backward)
    gradient = learned.innovation_K.grad.detach().clone()
    continuous_columns = [j for j in range(16) if j not in BINARY]
    check(bool(torch.isfinite(gradient).all()), "finite K gradient")
    check(bool((gradient[:,list(BINARY)] == 0).all()), "binary K gradient exactly zero")
    check(bool((gradient[:,continuous_columns] != 0).any()), "continuous K gradient nonzero")
    torch.nn.utils.clip_grad_norm_(learned.parameters(), 1., error_if_nonfinite=True)
    calls.call("optimizer", "one-real-Adam", optimizer.step)
    final = k.snapshot(learned)
    delta = final["innovation_K"]-initial["innovation_K"]
    check(bool((delta[:,list(BINARY)] == 0).all()), "binary K delta exactly zero")
    check(bool((delta[:,continuous_columns] != 0).any()), "continuous K delta nonzero")
    check(all(bool(torch.isfinite(p).all()) for p in learned.parameters()), "finite final parameters")
    with torch.no_grad():
        for name, parameter in models[2].export_tensors().items():
            parameter.copy_(final[name])
    write(root / "learning.json", {"loss": float(loss.detach()), "lossEvaluations": 1,
        "gradient": gradient.tolist(), "KBefore": initial["innovation_K"].tolist(),
        "KAfter": final["innovation_K"].tolist(), "actualDelta": k.delta_report(initial,final),
        "binaryGradientMaxAbs": float(gradient[:,list(BINARY)].abs().max()),
        "continuousGradientMaxAbs": float(gradient[:,continuous_columns].abs().max()),
        "binaryDeltaMaxAbs": float(delta[:,list(BINARY)].abs().max()),
        "continuousDeltaMaxAbs": float(delta[:,continuous_columns].abs().max()),
        "counts": calls.receipt(), "finiteDifferenceEvaluations": 0})
    references = []
    with torch.no_grad():
        for i,model in enumerate(models):
            references.append(sequence(calls, torch, model, (binary, continuous), "reference/"+str(i)))
    for a,b in ((0,1),(2,3)):
        for first_value, second_value in zip(references[a],references[b]):
            equal_tensors(torch, first_value,second_value,"reference coalesced exact")
    manifests = {"I": k.export_model(root / "I", models[0],k.snapshot(models[0])),
                 "J": k.export_model(root / "J", models[2],k.snapshot(models[2]))}
    check(manifests["I"]["format"] == k.FORMAT and manifests["J"]["format"] == k.CONTINUOUS_FORMAT,"distinct formats")
    for arm,manifest in manifests.items():
        check(set(manifest) == {"format","featureSchema","hiddenSize","weightsSha256"} and manifest["hiddenSize"] == 8,"four-key H8")
        check(sha(root / arm / "weights.f32le") == manifest["weightsSha256"],"new artifact digest")
        check((root / arm / "weights.f32le").stat().st_size == sum(p.numel()*4 for p in models[0].parameters()),"15 tensor length")
    # Format failure occurs before any binary read/construction; only fresh manifests are touched.
    from unittest.mock import patch
    original_read_bytes = Path.read_bytes
    def no_binary(path):
        check(path.name != "weights.f32le", "mismatched format reached binary")
        return original_read_bytes(path)
    with patch.object(Path,"read_bytes",no_binary):
        for coalesced in (False,True):
            rejected(lambda: k.load_model(root / "I", manifests["I"]["weightsSha256"],
                coalesced_checks=coalesced,continuous_innovation=True), "INNOVATION_MANIFEST")
            rejected(lambda: k.load_model(root / "J", manifests["J"]["weightsSha256"],
                coalesced_checks=coalesced), "INNOVATION_MANIFEST")
    check(calls.completed == {"construct":4,"step":40,"backward":1,"optimizer":1},"parent exact calls")
    binding = {"manifests":manifests,"references":[as_json(r) for r in references],"counts":calls.receipt(),
        "parentPid":os.getpid(),"sourceSha256":read(root / "INDEX.json")["sourceSha256"]}
    write(root / "fresh-binding.json",binding)
    check(time.monotonic() < calls.deadline,"pre-cold deadline")
    with (root / "cold.stdout.log").open("xb") as out,(root / "cold.stderr.log").open("xb") as err:
        process = subprocess.run([sys.executable,"-I","-B","-X","utf8",str(Path(__file__)),"_cold",
            "--evidence-root",str(root),"--deadline-monotonic",str(calls.deadline)],
            env=dict(os.environ),stdout=out,stderr=err,stdin=subprocess.DEVNULL,
            timeout=calls.deadline-time.monotonic(),check=False)
    check(process.returncode == 0,"cold child failed; no retry")
    cold = read(root / "cold-result.json")
    check(cold["counts"]["completed"] == CAPS and cold["counts"]["attempted"] == CAPS and
          cold["counts"]["inflight"] is None,"combined exact calls")
    check(cold["pid"] != os.getpid() and cold["pass"],"actual fresh process")
    write(root / "check-result.json", {"pass":True,"pid":os.getpid(),"coldPid":cold["pid"],
        "counts":cold["counts"],"metadata":metadata,"formatRejections":4,
        "modelClasses":[type(m).__name__ for m in models],"coldExitCode":process.returncode,
        "oldModelArtifactsRead":0,"formalH600":"NOT_RUN","gpu":"NOT_RUN","finiteDifferenceEvaluations":0,
        "sourceSha256":binding["sourceSha256"]})


def cold_run(root,calls,exp,k,torch):
    binding=read(root / "fresh-binding.json")
    check(binding["parentPid"] != os.getpid(),"fresh CPU child")
    x,binary,continuous,_,_=fixture(torch,k)
    classes=[]
    with torch.no_grad():
        for index,mode in enumerate(MODES):
            arm="J" if mode[1] else "I"
            before=torch.get_rng_state().clone()
            model,manifest=calls.call("construct","cold-load/"+str(mode),
                lambda:k.load_model(root/arm,binding["manifests"][arm]["weightsSha256"],**flags(mode)))
            check(type(model) is k.model_class(**flags(mode)),"cold exact class")
            check(manifest == binding["manifests"][arm],"cold manifest")
            check(torch.equal(before,torch.get_rng_state()),"cold RNG preserved")
            values=sequence(calls,torch,model,(binary,continuous),"cold/"+str(mode))
            for value,reference in zip(values,binding["references"][index]):
                expected={name:torch.tensor(reference[name],dtype=tensor.dtype) for name,tensor in value.items()}
                equal_tensors(torch,value,expected,"cold all fields exact")
            classes.append(type(model).__name__)
    write(root / "cold-result.json",{"pass":True,"pid":os.getpid(),"parentPid":binding["parentPid"],
        "modelClasses":classes,"maxAbs":0.,"counts":calls.receipt(),"device":"cpu","optimizerUpdatesInChild":0,
        "sourceSha256":binding["sourceSha256"]})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("check","_cold"))
    parser.add_argument("--evidence-root",required=True)
    parser.add_argument("--deadline-monotonic",type=float,required=True)
    args=parser.parse_args(); root=Path(args.evidence_root).resolve()
    check(root.is_dir() and ROOT not in root.parents and root != ROOT,"external existing evidence root")
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "-1","CPU only")
    for key in ("TEMP","TMP","TMPDIR"):
        check(Path(os.environ[key]).resolve() == root/"temp","bound temporary directory")
    write(root / (args.command+".once"),{"pid":os.getpid(),"retry":"NONE"})
    index=read(root/"INDEX.json")
    for name,digest in index["sourceSha256"].items():
        check(sha(ROOT/name) == digest,"source changed: "+name)
    check(time.monotonic() < args.deadline_monotonic,"deadline before import")
    spec=importlib.util.spec_from_file_location("continuous_check_experiment",HERE/"experiment.py")
    exp=importlib.util.module_from_spec(spec); spec.loader.exec_module(exp)
    import kernel as k
    torch=exp.torch
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    check(not torch.cuda.is_available(),"CUDA hidden")
    prior=read(root/"fresh-binding.json")["counts"] if args.command == "_cold" else None
    calls=Calls(root,args.command,args.deadline_monotonic,prior)
    try:
        (cold_run if args.command == "_cold" else parent_run)(root,calls,exp,k,torch)
        check(time.monotonic() < args.deadline_monotonic,"deadline including receipt")
    except BaseException as error:
        write(root/(args.command+"-failure.json"),{"type":type(error).__name__,"message":str(error),
            "counts":calls.receipt(),"status":"FAILED_OR_UNKNOWN_NO_RETRY","pid":os.getpid()})
        raise
    finally:
        calls.stream.close()


if __name__ == "__main__":
    main()
