"""One new TinyCausal/KL training run, then paired numerical absorption and reload."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import sys

# Explicit trusted source directory also works with Python -I, without cwd imports.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch

import kl_anchor_reference as original
from fp32_absorption import (absorb_fp32, accumulate_bf16, adapter_delta, error_metrics,
                             finite_tensor, increment_metrics, require, restore_tensor, tensor_record)

NAMESPACE = "FP32_ABSORPTION_V1"
SEED = 2026110532
HORIZONS = (1, 2, 4, 8, 16)
SOURCE_ROOT = Path(__file__).resolve().parents[2]
SOURCE_FILES = ("fp32_absorption.py", "fp32_absorption_reference.py",
                "test_fp32_absorption_reference.py", "FP32-ABSORPTION-PROTOCOL.md", "kl_anchor_reference.py")
SHAPES = {"embedding": [16, 8], "input_weight": [16, 8], "recurrent": [16, 16],
          "bias": [16], "output_weight": [16, 16], "output_bias": [16],
          "old_plastic": [16, 8], "adapter_a": [2, 8], "adapter_b": [16, 2]}
MAX_JSON = 16 * 1024 * 1024
_configured = False


def configure_cpu():
    global _configured
    if not _configured:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        _configured = True
    require(torch.get_num_threads() == torch.get_num_interop_threads() == 1
            and torch.are_deterministic_algorithms_enabled()
            and not torch.cuda.is_initialized(), "CPU_RUNTIME")


def runtime_identity():
    return {"python": platform.python_version(), "torch": str(torch.__version__),
            "system": platform.system(), "machine": platform.machine(), "device": "cpu", "threads": 1}


def profile(name):
    require(name in ("micro", "formal"), "PROFILE")
    return {"namespace": NAMESPACE, "name": name, "seed": SEED, "updates": 3 if name == "micro" else 64,
            "dtype": "torch.float32", "learningRate": .05, "momentum": 0, "weightDecay": 0,
            "foreach": False, "temperature": 1., "klWeight": .15, "alpha": 2., "rank": 2,
            "absorptionScale": .1, "absorptions": 16, "horizons": list(HORIZONS),
            "initialization": "ORIGINAL_FLOAT64_CPU_DRAWS_THEN_FP32_CAST",
            "directControl": "BF16_DELTA_AND_BF16_ADDITION", "trainingRuns": 1}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def source_hashes():
    folder = Path(__file__).resolve().parent
    return {name: sha((folder / name).read_bytes()) for name in SOURCE_FILES}


def external_path(raw):
    path = Path(raw)
    require(path.is_absolute(), "ABSOLUTE_PATH")
    resolved = path.resolve()
    for item in (path, resolved):
        require(item != SOURCE_ROOT and SOURCE_ROOT not in item.parents
                and not any("onedrive" in part.casefold() for part in item.parts)
                and not (os.name == "nt" and item.drive.casefold() == "c:"), "EXTERNAL_PATH")
    return resolved


def check_temp():
    paths = [external_path(os.environ.get(key, "")) for key in ("TEMP", "TMP", "TMPDIR")]
    require(len(set(paths)) == 1 and paths[0].is_dir(), "TEMP_BINDING")


def write_json(path, value):
    raw = original.canonical(value)
    require(len(raw) <= MAX_JSON, "JSON_SIZE")
    with Path(path).open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return sha(raw)


def read_json(path, expected_hash=None):
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= MAX_JSON, "JSON_FILE")
    with path.open("rb") as stream:
        raw = stream.read(MAX_JSON + 1)
    require(len(raw) <= MAX_JSON and (expected_hash is None or sha(raw) == expected_hash), "JSON_HASH_OR_SIZE")
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "DUPLICATE_JSON_KEY")
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError("NONFINITE_JSON")))


class DtypeTinyCausal(original.TinyCausal):
    """Original recurrence, with hidden allocation following actual parameter dtype."""
    def forward(self, ids, use_cycle_adapter=True):
        weight = self.input_weight + self.old_plastic
        if use_cycle_adapter:
            weight = weight + self.adapter_b @ self.adapter_a
        hidden = self.embedding.new_zeros(16)
        logits = []
        for token in ids:
            hidden = torch.tanh(weight @ self.embedding[token] + self.recurrent @ hidden + self.bias)
            logits.append(self.output_weight @ hidden + self.output_bias)
        return torch.stack(logits)


def state_records(model):
    return {name: tensor_record(value) for name, value in model.state_dict().items()}


def load_state(records, dtype=torch.float32, trainable=False):
    require(type(records) is dict and set(records) == set(SHAPES), "MODEL_STATE")
    tensors = {name: restore_tensor(record) for name, record in records.items()}
    require(all(list(tensors[name].shape) == shape and tensors[name].dtype == dtype
                for name, shape in SHAPES.items()), "MODEL_LAYOUT")
    rng = torch.get_rng_state().clone()
    try:
        model = DtypeTinyCausal().to(dtype=dtype)
    finally:
        torch.set_rng_state(rng)
    model.load_state_dict(tensors, strict=True)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(trainable and name in ("adapter_a", "adapter_b"))
    return model.eval()


def effective_model(template, matrix, dtype):
    finite_tensor(matrix, dtype, 2)
    require(list(matrix.shape) == SHAPES["input_weight"], "EFFECTIVE_MATRIX")
    model = copy.deepcopy(template).to(dtype=dtype)
    with torch.no_grad():
        model.input_weight.copy_(matrix)
        model.old_plastic.zero_()
        model.adapter_a.zero_()
        model.adapter_b.zero_()
    model.requires_grad_(False)
    return model.eval()


def data_rows(teacher):
    rows = []
    for kind_index, kind in enumerate(("NEW", "REPLAY", "DREAM")):
        for language_index, language in enumerate(original.LANGUAGES):
            prefix = [0, 1 + language_index, 4 + kind_index]
            teacher_prefix = [9, 10, 1 + language_index] + prefix if kind == "NEW" else prefix
            completion = [10 + language_index, 11, 12, 15]
            if kind == "DREAM":
                completion = []
                with torch.no_grad():
                    for _ in range(4):
                        completion.append(int(teacher(teacher_prefix + completion, False)[-1].argmax()))
            rows.append(original.sealed_row({"sampleId": f"{kind.lower()}-{language}", "kind": kind,
                "language": language, "familyId": "synthetic-style" if kind == "NEW" else "synthetic-identity",
                "studentPrefixIds": prefix, "teacherPrefixIds": teacher_prefix, "completionIds": completion,
                "responseMask": [1] * 4, "ceMask": [int(kind == "NEW")] * 4, "klMask": [1] * 4}))
    return rows


def audit_rows():
    return {group: [{"sampleId": f"audit-{group}-{language}", "language": language,
                    "prefixIds": [0, 1 + index, 4 + group_index], "completionIds": [10 + index, 11, 12, 15]}
                   for index, language in enumerate(original.LANGUAGES)]
            for group_index, group in enumerate(original.GROUPS)}


def prepare_input(name):
    configure_cpu()
    torch.random.default_generator.manual_seed(SEED)
    student = DtypeTinyCausal().to(dtype=torch.float32)
    teacher, night = copy.deepcopy(student).requires_grad_(False), copy.deepcopy(student).requires_grad_(False)
    with torch.no_grad():
        night.old_plastic.mul_(.5)
    value = {"profile": profile(name), "runtime": runtime_identity(), "sources": source_hashes(),
             "syntheticOnly": True, "initialState": state_records(student), "cycleAnchor": state_records(teacher),
             "nightAnchor": state_records(night), "rows": data_rows(teacher), "audits": audit_rows(),
             "rng": tensor_record(torch.get_rng_state()),
             "tokenizerDigest": original.digest("synthetic-integer-symbols-16-v1"),
             "vocabularyDigest": original.digest(list(range(16))),
             "nightMeaning": "SYNTHETIC_EARLIER_STATE_NOT_EXECUTED_NIGHT"}
    return {**value, "inputDigest": original.digest(value)}


def seeded_initial():
    rng = torch.get_rng_state().clone()
    try:
        torch.random.default_generator.manual_seed(SEED)
        model = DtypeTinyCausal().to(dtype=torch.float32)
        return state_records(model), tensor_record(torch.get_rng_state())
    finally:
        torch.set_rng_state(rng)


def validate_input(value):
    require(type(value) is dict and set(value) == {"profile", "runtime", "sources", "syntheticOnly", "initialState",
            "cycleAnchor", "nightAnchor", "rows", "audits", "rng", "tokenizerDigest", "vocabularyDigest",
            "nightMeaning", "inputDigest"}, "INPUT_FIELDS")
    require(value["inputDigest"] == original.digest({k: v for k, v in value.items() if k != "inputDigest"}), "INPUT_DIGEST")
    require(value["profile"] == profile(value["profile"]["name"]) and value["syntheticOnly"] is True
            and value["runtime"] == runtime_identity() and value["sources"] == source_hashes(), "FROZEN_PROFILE")
    require(value["tokenizerDigest"] == original.digest("synthetic-integer-symbols-16-v1")
            and value["vocabularyDigest"] == original.digest(list(range(16)))
            and value["audits"] == audit_rows() and value["nightMeaning"] == "SYNTHETIC_EARLIER_STATE_NOT_EXECUTED_NIGHT", "DATA_PROTOCOL")
    expected_initial, expected_rng = seeded_initial()
    require(value["initialState"] == expected_initial and value["rng"] == expected_rng, "SEEDED_INITIAL_STATE")
    initial = load_state(value["initialState"])
    require(value["cycleAnchor"] == value["initialState"] and torch.count_nonzero(initial.adapter_b) == 0, "CYCLE_ANCHOR")
    with torch.no_grad():
        initial.old_plastic.mul_(.5)
    require(state_records(initial) == value["nightAnchor"] and value["nightAnchor"] != value["cycleAnchor"], "NIGHT_ANCHOR")
    rows = value["rows"]
    require(type(rows) is list and len(rows) == 9, "ROW_COUNT")
    for index, row in enumerate(rows):
        require(type(row) is dict, "ROW_PROTOCOL")
        kind, language = ("NEW", "REPLAY", "DREAM")[index // 3], original.LANGUAGES[index % 3]
        prefix = [0, 1 + index % 3, 4 + index // 3]
        expected = {"sampleId": f"{kind.lower()}-{language}", "kind": kind, "language": language,
                    "familyId": "synthetic-style" if kind == "NEW" else "synthetic-identity",
                    "studentPrefixIds": prefix, "teacherPrefixIds": [9, 10, 1 + index % 3] + prefix if kind == "NEW" else prefix,
                    "completionIds": row.get("completionIds"), "responseMask": [1] * 4,
                    "ceMask": [int(kind == "NEW")] * 4, "klMask": [1] * 4}
        require(row == original.sealed_row(expected), "ROW_PROTOCOL")
        tokens = row["completionIds"]
        require(type(tokens) is list and len(tokens) == 4 and all(type(t) is int and 0 <= t < 16 for t in tokens), "ROW_TOKENS")
        require(kind == "DREAM" or tokens == [10 + index % 3, 11, 12, 15], "ROW_TARGET")
    rng = restore_tensor(value["rng"])
    require(rng.dtype == torch.uint8 and rng.shape == torch.get_rng_state().shape, "RNG_STATE")


def objective(student, teacher, rows):
    terms = []
    for row in rows:
        q = original.completion_logits(student, row["studentPrefixIds"], row["completionIds"])
        with torch.no_grad():
            p = original.completion_logits(teacher, row["teacherPrefixIds"], row["completionIds"], False)
        targets = torch.tensor(row["completionIds"], dtype=torch.long)
        ce = -torch.log_softmax(q, -1).gather(1, targets[:, None]).squeeze(1)
        kl = original.forward_kl(p, q, 1.)
        terms.append((ce * q.new_tensor(row["ceMask"]) + .15 * kl * q.new_tensor(row["klMask"])).sum())
    return sum(terms) / sum(sum(row["responseMask"]) for row in rows)


def new_optimizer(model):
    return torch.optim.SGD([model.adapter_a, model.adapter_b], lr=.05, momentum=0, weight_decay=0, foreach=False)


def frozen_state(model):
    return {name: record for name, record in state_records(model).items() if name not in ("adapter_a", "adapter_b")}


def probe(model, cycle, night, audits):
    groups, logits_records = {}, {}
    with torch.no_grad():
        for group, rows in audits.items():
            ce_values, cycle_values, night_values = [], [], []
            for row in rows:
                logits = original.completion_logits(model, row["prefixIds"], row["completionIds"])
                require(logits.dtype == model.embedding.dtype and bool(torch.isfinite(logits).all()), "FORWARD_DTYPE_OR_FINITE")
                logits_records[row["sampleId"]] = tensor_record(logits)
                q = logits.float()
                targets = torch.tensor(row["completionIds"], dtype=torch.long)
                ce_values.extend((-torch.log_softmax(q, -1).gather(1, targets[:, None])).flatten().tolist())
                for anchor, values in ((cycle, cycle_values), (night, night_values)):
                    p = original.completion_logits(anchor, row["prefixIds"], row["completionIds"], False).float()
                    values.extend(original.forward_kl(q, p, 1.).tolist())
            require(all(math.isfinite(x) for x in ce_values + cycle_values + night_values), "NONFINITE_PROBE")
            count = len(ce_values)
            groups[group] = {"tokens": count, "samples": len(rows), "ce": math.fsum(ce_values) / count,
                             "cycleKL": math.fsum(cycle_values) / count, "nightKL": math.fsum(night_values) / count}
    count = sum(group["tokens"] for group in groups.values())
    metrics = {"tokens": count, "groups": groups, "direction": "CANDIDATE_TO_ANCHOR", "temperature": 1.,
               "forwardDtype": str(model.embedding.dtype), "metricDtype": "torch.float32",
               **{key: math.fsum(group[key] * group["tokens"] for group in groups.values()) / count
                  for key in ("ce", "cycleKL", "nightKL")}}
    return {"metrics": metrics, "logits": logits_records}


def evaluate(template, master, serving, direct, cycle, night, audits):
    return {name: probe(effective_model(template, matrix, dtype), cycle, night, audits)
            for name, matrix, dtype in (("master", master, torch.float32),
                                       ("serving", serving, torch.bfloat16), ("direct", direct, torch.bfloat16))}


def run(value, output):
    configure_cpu()
    check_temp()
    validate_input(value)
    output = external_path(output)
    output.mkdir(exist_ok=False)
    input_hash = write_json(output / "input.json", value)
    student = load_state(value["initialState"], trainable=True)
    cycle, night = load_state(value["cycleAnchor"]), load_state(value["nightAnchor"])
    optimizer = new_optimizer(student)
    torch.set_rng_state(restore_tensor(value["rng"]))
    before_frozen, before_cycle, before_night = frozen_state(student), state_records(cycle), state_records(night)
    history, completed, in_flight = [], 0, False
    try:
        for _ in range(value["profile"]["updates"]):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(student, cycle, value["rows"])
            finite_tensor(loss, torch.float32)
            loss.backward()
            gradients = [student.adapter_a.grad, student.adapter_b.grad]
            require(all(g is not None for g in gradients), "MISSING_ADAPTER_GRADIENT")
            for gradient in gradients:
                finite_tensor(gradient, torch.float32)
            in_flight = True
            optimizer.step()
            completed += 1
            in_flight = False
            history.append({"update": completed, "preUpdateObjective": float(loss.detach()),
                            "gradientL1": sum(float(g.abs().sum()) for g in gradients)})
        require(frozen_state(student) == before_frozen and state_records(cycle) == before_cycle
                and state_records(night) == before_night and all(p.grad is None for p in cycle.parameters())
                and all(p.grad is None for p in night.parameters()), "FROZEN_STATE_CHANGED")
        trained_state = state_records(student)
        require(trained_state["adapter_b"] != value["initialState"]["adapter_b"]
                and any(row["gradientL1"] > 0 for row in history), "NO_LEARNED_DELTA")
        before_absorption = {"namespace": NAMESPACE, "inputDigest": value["inputDigest"], "student": trained_state,
                             "optimizer": optimizer.state_dict(), "rng": tensor_record(torch.get_rng_state()),
                             "cursor": completed, "history": history}
        files = {"input.json": input_hash, "pre-absorption.json": write_json(output / "pre-absorption.json", before_absorption)}
        a, b = student.adapter_a.detach().clone(), student.adapter_b.detach().clone()
        delta = adapter_delta(a, b, alpha_over_rank=1., scale=.1)
        master0 = (student.input_weight + student.old_plastic).detach().clone()
        finite_tensor(master0, torch.float32, 2)
        master, serving0 = master0.clone(), master0.to(torch.bfloat16)
        finite_tensor(serving0, torch.bfloat16, 2)
        serving, direct = serving0.clone(), serving0.clone()
        baseline = evaluate(student, master, serving, direct, cycle, night, value["audits"])
        measurements = {}
        for horizon in range(1, 17):
            parent_record = tensor_record(master)
            master, serving = absorb_fp32(master, delta)
            direct = accumulate_bf16(direct, delta)
            if horizon not in HORIZONS:
                continue
            probes = evaluate(student, master, serving, direct, cycle, night, value["audits"])
            measurements[str(horizon)] = {
                "weights": {name: increment_metrics(matrix, initial, delta, horizon)
                            for name, matrix, initial in (("master", master, master0),
                                                         ("serving", serving, serving0), ("direct", direct, serving0))},
                "servingQuantization": error_metrics(serving, master),
                "forward": {name: item["metrics"] for name, item in probes.items()}}
            checkpoint = {"namespace": NAMESPACE, "inputDigest": value["inputDigest"], "horizon": horizon,
                          "preAbsorptionSha256": files["pre-absorption.json"], "parentMaster": parent_record,
                          "master": tensor_record(master), "serving": tensor_record(serving), "direct": tensor_record(direct),
                          "master0": tensor_record(master0), "delta": tensor_record(delta), "probes": probes,
                          "adapterA": tensor_record(a), "adapterB": tensor_record(b)}
            filename = f"checkpoint-{horizon:02d}.json"
            files[filename] = write_json(output / filename, checkpoint)
        require(state_records(student) == trained_state and state_records(cycle) == before_cycle
                and state_records(night) == before_night, "ABSORPTION_MUTATED_PARENT")
        report = {"namespace": NAMESPACE, "status": "MECHANISM_COMPLETED", "profile": value["profile"],
                  "sources": value["sources"], "runtime": runtime_identity(), "inputDigest": value["inputDigest"],
                  "files": files, "optimizerUpdates": completed, "trainingRuns": 1, "numericalAbsorptions": 16,
                  "responseExposures": completed * 36, "ceExposures": completed * 12, "klExposures": completed * 36,
                  "cycleAnchorDigest": original.digest(before_cycle), "nightAnchorDigest": original.digest(before_night),
                  "baseline": {name: item["metrics"] for name, item in baseline.items()}, "measurements": measurements,
                  "initialServingQuantization": error_metrics(serving0, master0),
                  "directDeltaQuantization": error_metrics(delta.to(torch.bfloat16), delta),
                  "adapterRetained": True, "frozenStatesUnchanged": True, "cudaInitialized": torch.cuda.is_initialized(),
                  "auditScope": "SYNTHETIC_OVERLAP_NOT_HOLDOUT",
                  "qualityDecision": "NOT_EVALUATED", "oldSkill": "NOT_EVALUATED", "H1": "NOT_RUN", "H2": "NOT_RUN",
                  "originalTrainAdapter": "NOT_CONNECTED", "real112Modules": "NOT_RUN"}
        write_json(output / "receipt.json", report)
        return report
    except BaseException as error:
        write_json(output / "failure.json", {"status": "FAILED", "completedOptimizerUpdates": completed,
                   "optimizerUpdateInFlight": in_flight, "error": type(error).__name__, "message": str(error),
                   "inputDigest": value["inputDigest"], "retry": "NOT_PERFORMED"})
        raise


def reload_check(run_directory, receipt_sha256):
    configure_cpu()
    check_temp()
    folder = external_path(run_directory)
    receipt = read_json(folder / "receipt.json", receipt_sha256)
    require(receipt["status"] == "MECHANISM_COMPLETED" and receipt["namespace"] == NAMESPACE, "RECEIPT_STATE")
    expected_names = {"input.json", "pre-absorption.json", *(f"checkpoint-{n:02d}.json" for n in HORIZONS)}
    require(set(receipt["files"]) == expected_names, "CHECKPOINT_FILES")
    files = {name: read_json(folder / name, digest) for name, digest in receipt["files"].items()}
    value, saved = files["input.json"], files["pre-absorption.json"]
    validate_input(value)
    require(receipt["inputDigest"] == saved["inputDigest"] == value["inputDigest"]
            and receipt["sources"] == value["sources"] and receipt["runtime"] == runtime_identity()
            and saved["cursor"] == receipt["optimizerUpdates"] == value["profile"]["updates"], "CHECKPOINT_BINDING")
    template = load_state(saved["student"], trainable=True)
    optimizer = new_optimizer(template)
    optimizer.load_state_dict(saved["optimizer"])
    torch.set_rng_state(restore_tensor(saved["rng"]))
    require(optimizer.state_dict() == saved["optimizer"] and state_records(template) == saved["student"]
            and tensor_record(torch.get_rng_state()) == saved["rng"], "TRAINING_RELOAD")
    cycle, night = load_state(value["cycleAnchor"]), load_state(value["nightAnchor"])
    require(frozen_state(template) == frozen_state(cycle), "FROZEN_TRAINING_RELOAD")
    expected_delta = adapter_delta(template.adapter_a, template.adapter_b, alpha_over_rank=1., scale=.1)
    expected_master0 = (template.input_weight + template.old_plastic).detach()
    checked = []
    for horizon in HORIZONS:
        checkpoint = files[f"checkpoint-{horizon:02d}.json"]
        require(checkpoint["namespace"] == NAMESPACE and checkpoint["horizon"] == horizon
                and checkpoint["inputDigest"] == value["inputDigest"]
                and checkpoint["preAbsorptionSha256"] == receipt["files"]["pre-absorption.json"], "ABSORPTION_BINDING")
        matrices = {key: restore_tensor(checkpoint[key]) for key in ("master", "serving", "direct", "master0", "delta", "parentMaster")}
        for key in ("master", "master0", "delta", "parentMaster"):
            finite_tensor(matrices[key], torch.float32, 2)
        for key in ("serving", "direct"):
            finite_tensor(matrices[key], torch.bfloat16, 2)
        require(all(tuple(matrix.shape) == (16, 8) for matrix in matrices.values())
                and torch.equal(matrices["master"].to(torch.bfloat16), matrices["serving"]), "SERVING_DERIVATION")
        require(torch.equal(matrices["delta"], expected_delta) and torch.equal(matrices["master0"], expected_master0)
                and torch.equal(matrices["master"], matrices["parentMaster"] + expected_delta), "MASTER_DERIVATION")
        require(checkpoint["adapterA"] == saved["student"]["adapter_a"]
                and checkpoint["adapterB"] == saved["student"]["adapter_b"], "ADAPTER_NOT_RETAINED")
        probes = evaluate(template, matrices["master"], matrices["serving"], matrices["direct"], cycle, night, value["audits"])
        require(probes == checkpoint["probes"]
                and {name: item["metrics"] for name, item in probes.items()} == receipt["measurements"][str(horizon)]["forward"], "FORWARD_RELOAD")
        checked.append(horizon)
    return {"namespace": NAMESPACE, "status": "RELOAD_EQUAL", "horizons": checked,
            "receiptSha256": receipt_sha256, "inputDigest": value["inputDigest"],
            "optimizerUpdatesExecuted": 0, "absorptionsExecuted": 0, "cudaInitialized": torch.cuda.is_initialized(),
            "scope": "SAME_RUNTIME_FRESH_MODEL_AND_PROCESS_IF_CALLED_BY_CLI"}


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", allow_abbrev=False)
    prepare.add_argument("--profile", choices=("micro", "formal"), required=True)
    prepare.add_argument("--output", required=True)
    execute = commands.add_parser("run", allow_abbrev=False)
    execute.add_argument("--input", required=True)
    execute.add_argument("--input-sha256", required=True)
    execute.add_argument("--output", required=True)
    reload_parser = commands.add_parser("reload", allow_abbrev=False)
    reload_parser.add_argument("--run", required=True)
    reload_parser.add_argument("--receipt-sha256", required=True)
    reload_parser.add_argument("--output", required=True)
    args = parser.parse_args()
    configure_cpu()
    check_temp()
    if args.command == "prepare":
        digest = write_json(external_path(args.output), prepare_input(args.profile))
        print(json.dumps({"status": "PREPARED_NOT_TRAINED", "inputSha256": digest, "profile": args.profile}))
    elif args.command == "run":
        require(re.fullmatch(r"[a-f0-9]{64}", args.input_sha256) is not None, "INPUT_SHA256")
        result = run(read_json(external_path(args.input), args.input_sha256), args.output)
        print(json.dumps({"status": result["status"], "optimizerUpdates": result["optimizerUpdates"], "quality": "NOT_EVALUATED"}))
    else:
        require(re.fullmatch(r"[a-f0-9]{64}", args.receipt_sha256) is not None, "RECEIPT_SHA256")
        result = reload_check(args.run, args.receipt_sha256)
        write_json(external_path(args.output), result)
        print(json.dumps(result))


if __name__ == "__main__":
    main()
