"""CPU-only synthetic mechanisms. Default zero updates; explicit once two-step mode.

No official model/tokenizer, CUDA API, network, calibration/gold or real fit reads.
The tiny width=8 fixture has the same eight target paths and 16 tensors (512
trainable values), not BGE's width=1024 /65536 values or quality evidence.
"""
import argparse
import copy
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research" / "memory-rerank-lora"))
import data as contract
import worker
import torch
from safetensors.torch import save_file

WIDTH = 8


class TinyLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = torch.nn.Module()
        attention = torch.nn.Module()
        attention.query = torch.nn.Linear(WIDTH, WIDTH, device="cpu")
        attention.value = torch.nn.Linear(WIDTH, WIDTH, device="cpu")
        self.attention.add_module("self", attention)

    def forward(self, value):
        attention = self.attention.get_submodule("self")
        return value + 0.1 * torch.tanh(attention.query(value) + attention.value(value))


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(64, WIDTH, device="cpu")
        self.roberta = torch.nn.Module()
        self.roberta.encoder = torch.nn.Module()
        self.roberta.encoder.layer = torch.nn.ModuleList([TinyLayer() for _ in range(24)])
        self.classifier = torch.nn.Linear(WIDTH, 1, device="cpu")

    def forward(self, input_ids, attention_mask, return_dict):
        assert return_dict is True
        values = self.embedding(input_ids)
        weights = attention_mask.to(torch.float32).unsqueeze(-1)
        values = (values * weights).sum(1) / weights.sum(1)
        for layer in self.roberta.encoder.layer:
            values = layer(values)
        return SimpleNamespace(logits=self.classifier(values))


def tiny():
    # CPU RNG only: no torch.manual_seed (which also queues CUDA seeds).
    previous = torch.get_rng_state()
    torch.set_rng_state(torch.Generator(device="cpu").manual_seed(73).get_state())
    try:
        return TinyModel().eval()
    finally:
        torch.set_rng_state(previous)


class SyntheticTokenizer:
    is_fast = True
    padding_side = "right"

    def __call__(self, text, text_pair=None, **kwargs):
        assert kwargs.get("truncation") is False
        if type(text) is list:
            assert kwargs["padding"] == "max_length" and kwargs["max_length"] == 1024
            ids, masks = [], []
            for query, body in zip(text, text_pair):
                values = self(query, body, add_special_tokens=True, truncation=False)["input_ids"]
                ids.append(values + [1] * (1024 - len(values)))
                masks.append([1] * len(values) + [0] * (1024 - len(values)))
            return {"input_ids": torch.tensor(ids, dtype=torch.int64, device="cpu"),
                    "attention_mask": torch.tensor(masks, dtype=torch.int64, device="cpu")}
        ids = [3 + ord(char) % 61 for char in text]
        result = {"input_ids": ids}
        if kwargs.get("return_offsets_mapping"):
            result["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        if text_pair is not None:
            result["input_ids"] = [0] + ids + [2, 2] + [3 + ord(c) % 61 for c in text_pair] + [2]
        return result


def fixtures():
    old = contract.old_worker()
    families = ["synthetic-family-" + str(i) for i in range(100)
                if contract.is_fit("synthetic-family-" + str(i))][:4]
    queries = []
    for index, family in enumerate(families):
        query_id = f"synthetic-q{index}"
        refs = [{"memoryId": f"synthetic-m{index}-{j}", "revision": 1} for j in range(4)]
        pairs = []
        for position, reference in enumerate(refs):
            pairs.append({"pairId": old.sha256_bytes(old._json_bytes([query_id, reference["memoryId"], 1])),
                "queryId": query_id, **reference, "queryText": f"synthetic query {index}",
                "asOf": None, "statement": ("ABCDE"[position] * 15) + str(index),
                "kind": "fact", "createdAt": None, "validFrom": None, "validTo": None})
        groups = [[refs[0], refs[1]], [refs[2]]] if index == 0 else ([] if index == 1 else [[refs[0]]])
        queries.append({"queryId": query_id, "querySha256": contract.sha(contract.canonical(
            [pairs[0]["queryText"], None])), "grant4": refs, "pairs": pairs,
            "familyId": family, "requiredGroups": groups})
    source = {key: contract.sha(("synthetic:" + key).encode()) for key in contract.SOURCE_FIELDS}
    fit = {"format": "memory-rerank-lora-fit-v1", "source": {**source,
           "familyMapSha256": contract.FAMILY_MAP_SHA256,
           "requiredGroupsSha256": contract.sha(b"synthetic-fit-only-groups")}, "queries": queries}
    inference = {"format": "memory-rerank-lora-inference-v1", "source": source,
                 "queries": [contract.safe_query(query) for query in queries]}
    return fit, inference


def must_fail(fn, code=None):
    try:
        fn()
    except contract.ContractError as exc:
        if code is not None:
            assert str(exc) == code, (code, str(exc))
        return
    raise AssertionError("Expected contract rejection")


def synthetic_binding(model, inference_sha):
    return {"domain": "synthetic-author", "width": WIDTH,
            "base": {"fixture": "cpu-tiny-24layer-8target", "seed": 73},
            "baseFingerprint": worker.base_fingerprint(model), "source": worker.source_hashes(),
            "inputSha256": inference_sha, "loss": worker.LOSS, "hyperparameters": worker.HYPER}


def environment(run):
    expected = str((run / "TEMP").resolve())
    assert all(os.environ.get(name) == expected for name in ("TEMP", "TMP", "TMPDIR"))
    assert os.environ.get("PYTHONDONTWRITEBYTECODE") == "1"
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    return {name: os.environ.get(name) for name in
            ("TEMP", "TMP", "TMPDIR", "PYTHONDONTWRITEBYTECODE", "CUDA_VISIBLE_DEVICES")}


def make_engine(run, name, model, progress_class=worker.Progress):
    progress = progress_class(run / name, "synthetic-author")
    budget = worker.Budget(time.time(), "micro", True)
    return worker.Engine(contract.old_worker(), SyntheticTokenizer(), model, budget, progress, "cpu", WIDTH)


def cold_child(run, checkpoint, checkpoint_sha, input_path, input_sha):
    # This branch does not construct an optimizer, even for validation.
    worker.make_optimizer = lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("cold optimizer"))
    inference = contract.validate(contract.read_bound(input_path, input_sha), False, native_counts=False)
    model = worker.install_adapter(tiny(), WIDTH)
    binding = synthetic_binding(model, input_sha)
    metadata = worker.load_checkpoint(checkpoint, checkpoint_sha, model, binding, WIDTH)
    assert metadata["writerPid"] != os.getpid()
    engine = make_engine(run, "cold-child-" + Path(checkpoint).parent.name, model)
    actual = worker.score_queries(engine, inference["queries"], engine.prepare(inference["queries"]), "probePairs")
    worker.compare_probes(metadata["probes"], actual)
    assert worker.base_fingerprint(model) == binding["baseFingerprint"]
    assert engine.progress.value["optimizerCalls"] == 0
    worker.write_json_new(engine.progress.output / "result.json",
        {"status": "SYNTHETIC_COLD_PASS", "pid": os.getpid(), "optimizerCalls": 0,
         "probePairs": engine.progress.value["probePairs"], "environment": environment(run)})


def spawn_cold(run, checkpoint, checkpoint_sha, input_path, input_sha, label):
    command = [sys.executable, str(Path(__file__).resolve()), "cold-child", "--run-dir", str(run),
               "--checkpoint", str(checkpoint), "--checkpoint-sha256", checkpoint_sha,
               "--input", str(input_path), "--input-sha256", input_sha]
    completed = subprocess.run(command, env=dict(os.environ), capture_output=True, timeout=60, check=False)
    (run / (label + ".stdout.txt")).write_bytes(completed.stdout)
    (run / (label + ".stderr.txt")).write_bytes(completed.stderr)
    assert completed.returncode == 0, (completed.returncode, completed.stderr.decode("utf-8", "replace"))


def zero_checks(run):
    fit, inference = fixtures()
    contract.validate(fit, True, native_counts=False)
    contract.validate(inference, False, native_counts=False)
    contract.match_fit_inference(fit, inference)
    must_fail(lambda: contract.validate(fit, True), "NATIVE4_FIT_COUNTS")
    must_fail(lambda: contract.validate(inference, False), "NATIVE4_INFERENCE_COUNTS")
    for edit, code in [
        (lambda x: x["queries"][0].update(category="label"), "QUERY_FIELDS"),
        (lambda x: x["queries"][0].update(requiredGroups=[[{"memoryId":"absent", "revision":1}]]),
         "REQUIRED_GROUP_MISSING"),
        (lambda x: x["queries"][0]["pairs"][0].update(revision=2), "PAIR_REVISION"),
        (lambda x: x["queries"][0].update(querySha256="0" * 64), "QUERY_SHA256"),
        (lambda x: x["queries"][0].update(familyId=next("cal-" + str(i) for i in range(100)
                                                       if not contract.is_fit("cal-" + str(i)))),
         "CALIBRATION_FAMILY_REJECTED")]:
        bad = copy.deepcopy(fit)
        edit(bad)
        must_fail(lambda: contract.validate(bad, True, native_counts=False), code)
    for field in ("requiredGroups", "familyId", "category", "labels"):
        bad = copy.deepcopy(inference)
        bad["queries"][0][field] = []
        must_fail(lambda: contract.validate(bad, False, native_counts=False), "QUERY_FIELDS")
    bad = copy.deepcopy(fit)
    bad["queries"][0]["pairs"][0]["statement"] += "changed"
    must_fail(lambda: contract.match_fit_inference(bad, inference), "FIT_SAFE_PROJECTION_MISMATCH")
    must_fail(lambda: contract.parse(b'{"a":1,"a":2}'), "DUPLICATE_JSON_KEY")
    must_fail(lambda: contract.parse(b'{"a":NaN}'), "NONFINITE_JSON")
    scores = torch.tensor([0.5, -0.7, 1.2, -0.3], dtype=torch.float32, device="cpu", requires_grad=True)
    groups = [[0, 1], [2]]
    actual = worker.group_loss(scores, groups)
    softplus = lambda x: math.log1p(math.exp(x))
    u = [math.log(math.exp(0.5) + math.exp(-0.7)), 1.2]
    expected = sum(math.log(math.exp(x) + math.exp(-0.3)) - x for x in u) / 2
    expected += 0.1 * (sum(softplus(-x) for x in u) / 2 + softplus(-0.3))
    assert abs(actual.item() - expected) < 1e-6
    assert abs(worker.group_loss(scores, []).item() - sum(softplus(x) for x in scores.tolist()) / 4) < 1e-6
    assert abs(worker.group_loss(scores, [[0, 1, 2, 3]]).item() -
               0.1 * softplus(-math.log(sum(math.exp(x) for x in scores.tolist())))) < 1e-6
    assert abs(actual.item() - torch.nn.functional.mse_loss(scores, torch.ones_like(scores)).item()) > 0.01
    must_fail(lambda: worker.group_loss(scores, [[]]), "LOSS_GROUP")
    original = tiny()
    engine = make_engine(run, "zero", original)
    prepared = engine.prepare(inference["queries"])
    before = worker.score_queries(engine, inference["queries"], prepared, "probePairs")
    worker.install_adapter(original, WIDTH)
    after = worker.score_queries(engine, inference["queries"], prepared, "probePairs")
    assert before == after  # bit-identical original classifier output at B=0
    assert set(worker.adapter_parameters(original)) == set(worker.ADAPTER_KEYS)
    assert sum(p.numel() for p in worker.adapter_parameters(original).values()) == 512
    assert all(p.device.type == "cpu" for p in original.parameters())
    optimizer = worker.make_optimizer(original, WIDTH)
    early, late = [], []
    h1 = original.roberta.encoder.layer[19].register_forward_hook(lambda _m, _i, o: early.append(o.requires_grad))
    h2 = original.roberta.encoder.layer[20].register_forward_hook(lambda _m, _i, o: late.append(o.requires_grad))
    value = engine.query_scores(prepared[inference["queries"][0]["queryId"]], "trainingPairs", True)
    worker.group_loss(value, groups).backward()
    h1.remove()
    h2.remove()
    assert early == [False, False] and late == [True, True]
    worker.assert_parameters(original, WIDTH, require_grads=True)
    assert all(torch.count_nonzero(p.grad).item() == 0 for name, p in
               worker.adapter_parameters(original).items() if name.endswith("_A"))
    optimizer.zero_grad(set_to_none=True)
    optimizer.param_groups[0]["params"].append(original.classifier.weight)
    must_fail(lambda: worker.assert_optimizer(original, optimizer), "OPTIMIZER_ALLOWLIST")
    optimizer.param_groups[0]["params"].pop()
    input_path = engine.progress.output / "input.json"
    worker.write_json_new(input_path, inference)
    input_sha = contract.sha(input_path.read_bytes())
    binding = synthetic_binding(original, input_sha)
    checkpoint = engine.progress.output / "checkpoint"
    checkpoint_sha = worker.save_checkpoint(checkpoint, original, binding, after, engine.progress, time.time(), WIDTH)
    spawn_cold(run, checkpoint, checkpoint_sha, input_path, input_sha, "zero-cold")
    reloaded = worker.install_adapter(tiny(), WIDTH)
    worker.load_checkpoint(checkpoint, checkpoint_sha, reloaded, binding, WIDTH)
    wrong = copy.deepcopy(binding)
    wrong["base"]["seed"] = 74
    must_fail(lambda: worker.load_checkpoint(checkpoint, checkpoint_sha, reloaded, wrong, WIDTH), "CHECKPOINT_BINDING")
    wrong["domain"] = "official-formal"
    must_fail(lambda: worker.load_checkpoint(checkpoint, checkpoint_sha, reloaded, wrong, WIDTH), "CHECKPOINT_BINDING")
    tensors = {name: p.detach().clone() for name, p in worker.adapter_parameters(original).items()}
    for kind in ("missing", "extra", "dtype", "shape", "nonfinite"):
        bad = {name: p.clone() for name, p in tensors.items()}
        name = worker.ADAPTER_KEYS[0]
        if kind == "missing":
            del bad[name]
        elif kind == "extra":
            bad["extra"] = torch.zeros(1, device="cpu")
        elif kind == "dtype":
            bad[name] = bad[name].to(torch.float64)
        elif kind == "shape":
            bad[name] = bad[name][:1]
        else:
            bad[name][0, 0] = float("nan")
        must_fail(lambda: worker.validate_tensors(bad, WIDTH))
    worker.compare_probes(after, before)
    bad_probe = copy.deepcopy(after)
    bad_probe[0]["logits"][0] += 0.01
    must_fail(lambda: worker.compare_probes(bad_probe, after), "PROBE_LOGITS_MISMATCH")
    assert engine.progress.value["optimizerCalls"] == engine.progress.value["optimizerReturns"] == 0
    return {"status": "SYNTHETIC_ZERO_UPDATE_PASS", "optimizerCalls": 0,
            "width": WIDTH, "trainableValues": 512, "adapterKeys": list(worker.ADAPTER_KEYS),
            "B0OriginalOutput": "BIT_IDENTICAL", "early20Graph": "ABSENT", "source": worker.source_hashes()}


class TwoStepProgress(worker.Progress):
    model = None
    initial = None
    fingerprint = None

    def count(self, key, amount=1):
        if key == "optimizerCalls":
            assert self.value[key] < 2  # reserve durably before the actual call
            if self.value[key] == 0:
                assert all(torch.count_nonzero(p.grad).item() == 0 for name, p in
                           worker.adapter_parameters(self.model).items() if name.endswith("_A"))
                self.value["firstStepAGradZero"] = True
        super().count(key, amount)
        if key == "optimizerReturns":
            current = worker.adapter_parameters(self.model)
            if self.value[key] == 1:
                assert all(torch.equal(current[name], self.initial[name]) for name in
                           worker.ADAPTER_KEYS if name.endswith("_A"))
                assert any(not torch.equal(current[name], self.initial[name]) for name in
                           worker.ADAPTER_KEYS if name.endswith("_B"))
                self.value["firstStepAUnchangedBChanged"] = True
            assert worker.base_fingerprint(self.model) == self.fingerprint
            self.persist()


def two_step(run):
    # A fresh run cannot confer new authorization: the operator tracks the lifetime
    # author allowance. This exclusive claim also refuses accidental local replay.
    worker.write_json_new(run / "author-two-step-claim.json", {"authorizedCalls": 2,
        "scope": "author lifetime across all attempts", "status": "CONSUMED_NO_RETRY", "pid": os.getpid()})
    fit, inference = fixtures()
    model = worker.install_adapter(tiny(), WIDTH)
    engine = make_engine(run, "two-step", model, TwoStepProgress)
    engine.progress.model = model
    engine.progress.initial = {name: p.detach().clone() for name, p in worker.adapter_parameters(model).items()}
    engine.progress.fingerprint = worker.base_fingerprint(model)
    prepared = engine.prepare(fit["queries"])
    optimizer = worker.make_optimizer(model, WIDTH)
    worker.train_batches(engine, fit["queries"][:2], prepared, optimizer, epochs=1, accumulation=1)
    del optimizer
    assert engine.progress.value["optimizerCalls"] == engine.progress.value["optimizerReturns"] == 2
    assert engine.progress.value["trainingPairs"] == 8 and engine.progress.value["backwardReturns"] == 2
    assert any(not torch.equal(p, engine.progress.initial[name]) for name, p in
               worker.adapter_parameters(model).items() if name.endswith("_A"))
    assert worker.base_fingerprint(model) == engine.progress.fingerprint
    input_path = engine.progress.output / "input.json"
    worker.write_json_new(input_path, inference)
    input_sha = contract.sha(input_path.read_bytes())
    binding = synthetic_binding(model, input_sha)
    probes = worker.score_queries(engine, inference["queries"], engine.prepare(inference["queries"]), "probePairs")
    checkpoint = engine.progress.output / "checkpoint"
    checkpoint_sha = worker.save_checkpoint(checkpoint, model, binding, probes, engine.progress, time.time(), WIDTH)
    spawn_cold(run, checkpoint, checkpoint_sha, input_path, input_sha, "two-step-cold")
    result = {**engine.progress.value, "status": "SYNTHETIC_TWO_STEP_AND_COLD_PASS",
              "checkpointSha256": checkpoint_sha, "source": worker.source_hashes(),
              "width": WIDTH, "trainableValues": 512, "adapterKeys": list(worker.ADAPTER_KEYS),
              "actualBGE": "NOT_RUN", "quality": "NOT_EVALUATED"}
    worker.write_json_new(engine.progress.output / "result.json", result)
    return result



def budget_pid_checks(run):
    """Mocked clocks and small receipt fixtures only: no model or optimizer."""
    checks, receipts = [], []

    def boundary(label, mode, micro, limit, clock_field, error, export=False, shared_probe=False):
        for position, delta in (("before", limit - 0.001), ("exact", limit), ("after", limit + 0.001)):
            clock = {"wall": 10000.0, "mono": 100.0}
            with patch.object(worker.time, "time", side_effect=lambda: clock["wall"]), \
                    patch.object(worker.time, "monotonic", side_effect=lambda: clock["mono"]):
                budget = worker.Budget(clock["wall"], mode, micro)
                assert budget.total_limit == (600 if micro else 5400)
                assert budget.phase_limit == (600 if micro else (3000 if mode == "train" else 900))
                if export:
                    budget.export_phase()
                if shared_probe:
                    budget.save_probe_start = clock["wall"]
                clock[clock_field] += delta
                if position == "before":
                    budget.check()
                    outcome = "ALLOWED"
                else:
                    must_fail(budget.check, error)
                    outcome = error
                checks.append({"boundary": label, "position": position, "limitSeconds": limit,
                               "outcome": outcome})

    # Observe invocation counts; any forbidden call fails rather than doing work.
    with patch.object(torch.optim.AdamW, "__init__", side_effect=AssertionError("optimizer forbidden")) as constructors, \
            patch.object(torch.optim.AdamW, "step", side_effect=AssertionError("optimizer step forbidden")) as steps, \
            patch.object(worker, "make_optimizer", side_effect=AssertionError("optimizer factory forbidden")) as factory, \
            patch.object(worker, "load_official", side_effect=AssertionError("official model forbidden")) as official:
        boundary("formal-total", "train", False, 5400, "wall", "TOTAL_TIMEOUT")
        boundary("train-phase", "train", False, 3000, "mono", "PHASE_TIMEOUT")
        boundary("baseline-phase", "baseline", False, 900, "mono", "PHASE_TIMEOUT")
        boundary("cold-phase", "cold-score", False, 900, "mono", "PHASE_TIMEOUT")
        boundary("micro-total", "micro", True, 600, "wall", "TOTAL_TIMEOUT")
        boundary("micro-cold-total", "cold-score", True, 600, "wall", "TOTAL_TIMEOUT")
        boundary("micro-phase", "micro", True, 600, "mono", "PHASE_TIMEOUT")
        boundary("export-phase", "train", False, 600, "mono", "PHASE_TIMEOUT", export=True)
        boundary("shared-save-probe", "cold-score", False, 600, "wall", "SAVE_PROBE_TIMEOUT", shared_probe=True)
        actual_pid = os.getpid()
        checkpoint_provenance = {"writerPid": actual_pid + 1}  # Deliberately different synthetic provenance.
        for mode in ("baseline", "train", "cold-score", "micro"):
            progress = worker.Progress(run / ("pid-" + mode), mode)
            initial = contract.parse((progress.output / "progress.json").read_bytes())
            assert type(initial["workerPid"]) is int and initial["workerPid"] == actual_pid
            assert initial["optimizerCalls"] == initial["optimizerReturns"] == 0
            # run_official uses this same progress.value in the existing result writer.
            progress.value["status"] = "SYNTHETIC_PID_RECEIPT_ONLY"
            progress.persist()
            worker.write_json_new(progress.output / "result.json", progress.value)
            result = contract.parse((progress.output / "result.json").read_bytes())
            assert result["workerPid"] == actual_pid
            assert result["optimizerCalls"] == result["optimizerReturns"] == 0
            if mode == "cold-score":
                assert initial["workerPid"] != checkpoint_provenance["writerPid"]
                assert result["workerPid"] != checkpoint_provenance["writerPid"]
            receipts.append({"mode": mode, "initialWorkerPid": initial["workerPid"],
                             "resultWorkerPid": result["workerPid"],
                             "checkpointWriterPid": checkpoint_provenance["writerPid"] if mode == "cold-score" else None})
        assert constructors.call_count == steps.call_count == factory.call_count == official.call_count == 0
        return {"status": "BUDGET_PID_ZERO_UPDATE_PASS", "workerPid": actual_pid,
                "optimizerCalls": steps.call_count, "optimizerConstructors": constructors.call_count,
                "optimizerFactoryCalls": factory.call_count, "officialModelCalls": official.call_count,
                "boundaries": checks, "receipts": receipts, "source": worker.source_hashes(),
                "scope": "mocked-clock and progress/result fixtures; old mechanisms and model NOT_RUN"}
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("mode", choices=("zero", "author-two-step", "cold-child", "budget-pid"), default="zero", nargs="?")
    parser.add_argument("--run-dir", required=True)
    for name in ("checkpoint", "checkpoint-sha256", "input", "input-sha256"):
        parser.add_argument("--" + name)
    args = parser.parse_args(argv)
    run = Path(args.run_dir).resolve(strict=True)
    env = environment(run)
    torch.set_num_threads(1)
    if args.mode == "cold-child":
        cold_child(run, args.checkpoint, args.checkpoint_sha256, args.input, args.input_sha256)
        print("SYNTHETIC_COLD_PASS")
        return 0
    if args.mode == "budget-pid":
        result = budget_pid_checks(run)
    else:
        result = zero_checks(run) if args.mode == "zero" else two_step(run)
    result["environment"] = env
    worker.write_json_new(run / (args.mode + "-result.json"), result)
    print(contract.canonical(result).decode("utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
