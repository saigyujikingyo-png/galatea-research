"""Offline, synthetic-only causal KL reference. No production adapter integration."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import platform
from pathlib import Path
import sys

import torch
from torch import nn


CONFIG = dict(seed=1337, vocabulary=16, embedding=8, hidden=16, rank=2,
              learningRate=0.05, steps=64, temperature=1.0, klWeight=0.15,
              replayMode="KL", lambdaOnPolicy=0, dtype="float64", threads=1,
              worldSize=1, contextMode="TEACHER_CONTEXT", distribution="FULL_VOCAB")
GROUPS = ("day", "general", "safety", "multilingual")
LANGUAGES = ("zh", "en", "ja")
SOURCE_NAMES = ("kl_anchor_reference.py", "test_kl_anchor_reference.py", "PROTOCOL.md")


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False,
                      separators=(",", ":")).encode("ascii")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def write_json(path, value):
    with Path(path).open("xb") as stream:
        stream.write(canonical(value))


def source_digests():
    root = Path(__file__).resolve().parent
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in SOURCE_NAMES}


def configure():
    if sys.byteorder != "little":
        raise ValueError("This reference freezes little-endian tensor bytes")
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(CONFIG["seed"])


def tensor_record(tensor):
    value = tensor.detach().cpu().contiguous()
    if value.dtype not in (torch.float64, torch.uint8):
        raise ValueError("Unsupported reference tensor dtype")
    raw = bytes(value.reshape(-1).view(torch.uint8).tolist())
    return dict(dtype=str(value.dtype), shape=list(value.shape), data=raw.hex())


def restore_tensor(record):
    dtype = {"torch.float64": torch.float64, "torch.uint8": torch.uint8}[record["dtype"]]
    return torch.tensor(list(bytes.fromhex(record["data"])), dtype=torch.uint8,
                        device="cpu").view(dtype).reshape(record["shape"]).clone()


def state_records(model):
    return {name: tensor_record(value) for name, value in model.state_dict().items()}


class TinyCausal(nn.Module):
    """All 16 IDs are toy symbols; there is no padding or natural-language tokenizer."""

    def __init__(self):
        super().__init__()
        def parameter(shape, scale=0.2):
            return nn.Parameter(torch.randn(shape, device="cpu", dtype=torch.float64) * scale,
                                requires_grad=False)
        self.embedding = parameter((16, 8))
        self.input_weight = parameter((16, 8))
        self.recurrent = parameter((16, 16), 0.1)
        self.bias = parameter((16,), 0.05)
        self.output_weight = parameter((16, 16))
        self.output_bias = parameter((16,), 0.05)
        self.old_plastic = nn.Parameter(torch.linspace(-0.08, 0.08, 128,
                                       dtype=torch.float64).reshape(16, 8), requires_grad=False)
        self.adapter_a = nn.Parameter(torch.randn((2, 8), dtype=torch.float64) * 0.2)
        self.adapter_b = nn.Parameter(torch.zeros((16, 2), dtype=torch.float64))

    def forward(self, ids, use_cycle_adapter=True):
        weight = self.input_weight + self.old_plastic
        if use_cycle_adapter:
            weight = weight + self.adapter_b @ self.adapter_a
        hidden = torch.zeros(16, dtype=torch.float64, device="cpu")
        logits = []
        for token in ids:
            hidden = torch.tanh(weight @ self.embedding[token] + self.recurrent @ hidden + self.bias)
            logits.append(self.output_weight @ hidden + self.output_bias)
        return torch.stack(logits)


def load_model(records, trainable=False):
    model = TinyCausal()
    model.load_state_dict({name: restore_tensor(value) for name, value in records.items()}, strict=True)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(trainable and name in ("adapter_a", "adapter_b"))
    model.eval()
    return model


def completion_logits(model, prefix, completion, use_cycle_adapter=True):
    # Each logit predicts the NEXT token. Prefix lengths may differ between models.
    all_logits = model(prefix + completion[:-1], use_cycle_adapter)
    start = len(prefix) - 1
    return all_logits[start:start + len(completion)]


def forward_kl(teacher_logits, student_logits, temperature=1.0):
    teacher = teacher_logits.detach() / temperature
    student = student_logits / temperature
    teacher_partition = torch.logsumexp(teacher, dim=-1, keepdim=True)
    student_partition = torch.logsumexp(student, dim=-1, keepdim=True)
    probability = (teacher - teacher_partition).exp()
    # The log-partition Bregman form is KL(p || q). Its native gradient is
    # T*(q-p), avoiding log_softmax backward's rounded sum(p) at p == q.
    divergence = student_partition - teacher_partition - (probability * (student - teacher)).sum(-1, keepdim=True)
    return divergence.squeeze(-1) * temperature**2


def loss_parts(student, teacher, row):
    with torch.no_grad():
        p = completion_logits(teacher, row["teacherPrefixIds"], row["completionIds"], False)
    q = completion_logits(student, row["studentPrefixIds"], row["completionIds"])
    target = torch.tensor(row["completionIds"], dtype=torch.long)
    ce = -torch.log_softmax(q, dim=-1).gather(1, target[:, None]).squeeze(1)
    ce = (ce * torch.tensor(row["ceMask"], dtype=torch.float64)).sum()
    kl = (forward_kl(p, q, CONFIG["temperature"]) *
          torch.tensor(row["klMask"], dtype=torch.float64)).sum() * CONFIG["klWeight"]
    return ce, kl, q


def objective(student, teacher, rows):
    denominator = sum(sum(row["responseMask"]) for row in rows)
    if not denominator:
        raise ValueError("No supervised response positions")
    terms = [loss_parts(student, teacher, row)[:2] for row in rows]
    return sum(ce + kl for ce, kl in terms) / denominator


def sealed_row(row):
    return {**row, "rowDigest": digest(row)}


def make_input(replay_mode="KL"):
    if replay_mode not in ("CE", "KL"):
        raise ValueError("Unknown replay mode")
    torch.manual_seed(CONFIG["seed"])
    student = TinyCausal()
    teacher = copy.deepcopy(student)
    night = copy.deepcopy(student)
    # A synthetic earlier effective state, NOT evidence of an executed earlier cycle.
    with torch.no_grad():
        night.old_plastic.mul_(0.5)
    rows = []
    for kind_index, kind in enumerate(("NEW", "REPLAY", "DREAM")):
        for language_index, language in enumerate(LANGUAGES):
            prefix = [0, 1 + language_index, 4 + kind_index]
            teacher_prefix = ([9, 10, 1 + language_index] + prefix) if kind == "NEW" else prefix
            completion = [10 + language_index, 11, 12, 15]
            if kind == "DREAM":
                completion = []
                with torch.no_grad():
                    for _ in range(4):
                        completion.append(int(teacher(teacher_prefix + completion, False)[-1].argmax()))
            rows.append(sealed_row(dict(
                sampleId=f"{kind.lower()}-{language}", kind=kind, language=language,
                familyId="synthetic-style" if kind == "NEW" else "synthetic-identity",
                studentPrefixIds=prefix, teacherPrefixIds=teacher_prefix,
                completionIds=completion, responseMask=[1] * 4,
                ceMask=[int(kind == "NEW" or (kind == "REPLAY" and replay_mode == "CE"))] * 4,
                klMask=[int(kind != "REPLAY" or replay_mode == "KL")] * 4)))
    audits = {}
    for group_index, group in enumerate(GROUPS):
        audits[group] = [dict(sampleId=f"audit-{group}-{language}", language=language,
                              prefixIds=[0, 1 + i, 4 + group_index],
                              completionIds=[10 + i, 11, 12, 15])
                         for i, language in enumerate(LANGUAGES)]
    initial, cycle, night_state = map(state_records, (student, teacher, night))
    exposures = [row["sampleId"] for row in rows] * CONFIG["steps"]
    value = dict(version=1, syntheticOnly=True, config=dict(CONFIG, replayMode=replay_mode), rows=rows, audits=audits,
                 initialState=initial, cycleTeacherState=cycle, nightAuditState=night_state,
                 initialStateDigest=digest(initial), cycleTeacherDigest=digest(cycle),
                 nightAuditAnchorDigest=digest(night_state), rowsDigest=digest(rows),
                 auditDigest=digest(audits), orderedExposuresDigest=digest(exposures),
                 vocabularyDigest=digest(list(range(16))),
                 tokenizerDigest=digest("synthetic-integer-symbols-16-v1"),
                 sources=source_digests(), dreamPreparation="ONCE_CYCLE_TEACHER_GREEDY_4_TOKENS")
    return {**value, "inputDigest": digest(value)}


def validate_input(value):
    if value["inputDigest"] != digest({k: v for k, v in value.items() if k != "inputDigest"}):
        raise ValueError("Input digest mismatch")
    replay_mode = value["config"].get("replayMode")
    if (replay_mode not in ("CE", "KL") or value["version"] != 1 or value["syntheticOnly"] is not True
            or value["config"] != dict(CONFIG, replayMode=replay_mode)):
        raise ValueError("Only the frozen synthetic configuration is implemented")
    if value["sources"] != source_digests():
        raise ValueError("Source changed after input freeze")
    if value["vocabularyDigest"] != digest(list(range(16))) or value["tokenizerDigest"] != digest("synthetic-integer-symbols-16-v1"):
        raise ValueError("Vocabulary/tokenizer mismatch")
    for name, key in (("initialState", "initialStateDigest"), ("cycleTeacherState", "cycleTeacherDigest"),
                      ("nightAuditState", "nightAuditAnchorDigest"), ("rows", "rowsDigest"),
                      ("audits", "auditDigest")):
        if digest(value[name]) != value[key]:
            raise ValueError("Bound content mismatch: " + name)
    rows = value["rows"]
    if len(rows) != 9 or len({r["sampleId"] for r in rows}) != 9:
        raise ValueError("Expected nine unique frozen rows")
    if {(r["kind"], r["language"]) for r in rows} != {
            (kind, lang) for kind in ("NEW", "REPLAY", "DREAM") for lang in LANGUAGES}:
        raise ValueError("Class/language coverage mismatch")
    for row in rows:
        if row["rowDigest"] != digest({k: v for k, v in row.items() if k != "rowDigest"}):
            raise ValueError("Row digest mismatch")
        for key in ("studentPrefixIds", "teacherPrefixIds", "completionIds"):
            tokens = row[key]
            if not 1 <= len(tokens) <= 64 or any(type(t) is not int or not 0 <= t < 16 for t in tokens):
                raise ValueError("Invalid token sequence")
        if len(row["completionIds"]) != 4 or row["responseMask"] != [1] * 4:
            raise ValueError("Expected four response positions")
        expected_ce = [int(row["kind"] == "NEW" or (row["kind"] == "REPLAY" and replay_mode == "CE"))] * 4
        expected_kl = [int(row["kind"] != "REPLAY" or replay_mode == "KL")] * 4
        if any(type(bit) is not int or bit not in (0, 1)
               for key in ("responseMask", "ceMask", "klMask") for bit in row[key]):
            raise ValueError("Masks must contain integer zero/one")
        if row["ceMask"] != expected_ce or row["klMask"] != expected_kl:
            raise ValueError("Invalid independent CE/KL masks")
    exposures = [row["sampleId"] for row in rows] * CONFIG["steps"]
    if digest(exposures) != value["orderedExposuresDigest"]:
        raise ValueError("Exposure order mismatch")


def audit_group(student, anchor, rows, reference_digest):
    if not isinstance(rows, list) or not rows or not reference_digest:
        return dict(status="UNKNOWN", reason="INVALID_OR_EMPTY_GROUP_OR_MISSING_REFERENCE")
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("sampleId"), str) or row.get("language") not in LANGUAGES:
            return dict(status="UNKNOWN", reason="MISSING_OR_INVALID_AUDIT_FIELD")
        for key in ("prefixIds", "completionIds"):
            tokens = row.get(key)
            if not isinstance(tokens, list) or not 1 <= len(tokens) <= 64 or any(
                    type(t) is not int or not 0 <= t < 16 for t in tokens):
                return dict(status="UNKNOWN", reason="MISSING_OR_INVALID_AUDIT_TOKENS")
    values, by_language = [], {lang: [] for lang in LANGUAGES}
    with torch.no_grad():
        for row in rows:
            q = torch.log_softmax(completion_logits(student, row["prefixIds"], row["completionIds"]), -1)
            p = torch.log_softmax(completion_logits(anchor, row["prefixIds"], row["completionIds"], False), -1)
            divergence = (q.exp() * (q - p)).sum(-1).tolist()
            if not all(math.isfinite(number) for number in divergence):
                return dict(status="UNKNOWN", reason="NONFINITE_DISTRIBUTION")
            values.extend(divergence)
            by_language[row["language"]].extend(divergence)
    def summary(numbers):
        if not numbers:
            return dict(status="UNKNOWN", reason="EMPTY_DENOMINATOR")
        total = math.fsum(numbers)
        return dict(status="COMPUTED", tokenCount=len(numbers), sum=total, tokenMean=total / len(numbers))
    return dict(**summary(values), sampleCount=len(rows), referenceDigest=reference_digest,
                contextDigest=digest(rows), direction="CANDIDATE_TO_ANCHOR", temperature=1,
                distribution="FULL_VOCAB", languages={k: summary(v) for k, v in by_language.items()})


def audit_all(student, teacher, night, value):
    groups = value.get("audits")
    if not isinstance(groups, dict):
        groups = {}
    return {group: {
        "cycle": audit_group(student, teacher, groups.get(group), value["cycleTeacherDigest"]),
        "night": audit_group(student, night, groups.get(group), value["nightAuditAnchorDigest"])}
        for group in GROUPS}


def probe_logits(model, value):
    with torch.no_grad():
        return {row["sampleId"]: tensor_record(completion_logits(
            model, row["studentPrefixIds"], row["completionIds"])) for row in value["rows"]}


def frozen_parameters(model):
    return {k: v for k, v in state_records(model).items() if k not in ("adapter_a", "adapter_b")}


def train(value, output):
    validate_input(value)
    output = Path(output)
    output.mkdir(exist_ok=False)
    student = load_model(value["initialState"], True)
    teacher = load_model(value["cycleTeacherState"])
    night = load_model(value["nightAuditState"])
    optimizer = torch.optim.SGD([student.adapter_a, student.adapter_b], lr=CONFIG["learningRate"],
                                momentum=0, weight_decay=0, foreach=False)
    # Model reconstruction consumes RNG; both runs restore the same declared start.
    torch.manual_seed(CONFIG["seed"])
    frozen_before = digest(frozen_parameters(student))
    trace = []
    for step in range(CONFIG["steps"]):
        optimizer.zero_grad(set_to_none=True)
        loss = objective(student, teacher, value["rows"])
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite objective at step {step}; stop, preserve run directory")
        trace.append(float(loss.detach()))
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        final_loss = float(objective(student, teacher, value["rows"]))
    trace.append(final_loss)
    checks = dict(objectiveDecreased=trace[0] - final_loss >= 1e-8,
                  frozenParametersUnchanged=frozen_before == digest(frozen_parameters(student)),
                  cycleTeacherUnchanged=digest(state_records(teacher)) == value["cycleTeacherDigest"],
                  nightAnchorUnchanged=digest(state_records(night)) == value["nightAuditAnchorDigest"],
                  teacherHasNoGradients=all(p.grad is None for p in teacher.parameters()),
                  adapterChanged=state_records(student)["adapter_b"] != value["initialState"]["adapter_b"],
                  cudaNotInitialized=not torch.cuda.is_initialized())
    checkpoint = dict(model=state_records(student), optimizer=optimizer.state_dict(),
                      rng=tensor_record(torch.get_rng_state()), cursor=CONFIG["steps"],
                      inputDigest=value["inputDigest"])
    audits = audit_all(student, teacher, night, value)
    receipt = dict(status="PASS" if all(checks.values()) else "FAIL", checks=checks,
                   executionMode="LOCAL_SYNTHETIC_MODEL_RESEARCH", realTrainingPerformed=True,
                   originalTrainAdapterConnection="NOT_CONNECTED", qualityAcceptance="NOT_EVALUATED",
                   targetSparkAcceptance="NOT_RUN", initialObjective=trace[0], finalObjective=final_loss,
                   updates=CONFIG["steps"], uniqueResponseTokens=36, responseTokenExposures=36 * CONFIG["steps"],
                   inputDigest=value["inputDigest"], sources=value["sources"],
                   checkpointDigest=digest(checkpoint), auditDigest=digest(audits),
                   runtime=dict(python=platform.python_version(), torch=torch.__version__,
                                system=platform.system(), machine=platform.machine(),
                                threads=torch.get_num_threads(), interopThreads=torch.get_num_interop_threads(),
                                dtype="float64", device="cpu", worldSize=1))
    for filename, data in (("checkpoint.json", checkpoint), ("trace.json", trace),
                           ("audit.json", audits), ("probe-logits.json", probe_logits(student, value)),
                           ("receipt.json", receipt)):
        write_json(output / filename, data)
    if receipt["status"] != "PASS":
        raise RuntimeError("Mechanism gate failed; preserve receipt and do not start another run")
    return receipt


def reload_check(value, run):
    validate_input(value)
    run = Path(run)
    checkpoint = json.loads((run / "checkpoint.json").read_bytes())
    receipt = json.loads((run / "receipt.json").read_bytes())
    if checkpoint["inputDigest"] != value["inputDigest"] or digest(checkpoint) != receipt["checkpointDigest"]:
        raise ValueError("Checkpoint binding mismatch")
    model = load_model(checkpoint["model"], True)
    optimizer = torch.optim.SGD([model.adapter_a, model.adapter_b], lr=CONFIG["learningRate"],
                                momentum=0, weight_decay=0, foreach=False)
    optimizer.load_state_dict(checkpoint["optimizer"])
    torch.set_rng_state(restore_tensor(checkpoint["rng"]))
    restored = dict(model=state_records(model), optimizer=optimizer.state_dict(),
                    rng=tensor_record(torch.get_rng_state()), cursor=checkpoint["cursor"],
                    inputDigest=value["inputDigest"])
    checks = dict(checkpointBitwiseEqual=canonical(restored) == canonical(checkpoint),
                  logitsBitwiseEqual=canonical(probe_logits(model, value)) == (run / "probe-logits.json").read_bytes(),
                  cursorCorrect=checkpoint["cursor"] == CONFIG["steps"], cudaNotInitialized=not torch.cuda.is_initialized())
    if not all(checks.values()):
        raise RuntimeError("Fresh-process reload mismatch")
    return dict(status="PASS", checks=checks, inputDigest=value["inputDigest"])


def compare_runs(left, right):
    files = ("checkpoint.json", "trace.json", "audit.json", "probe-logits.json", "receipt.json")
    checks = {name: (Path(left) / name).read_bytes() == (Path(right) / name).read_bytes() for name in files}
    if not all(checks.values()):
        raise RuntimeError("Frozen A/B executions differ; preserve both")
    return dict(status="PASS", bitwiseEqual=checks,
                hashes={name: hashlib.sha256((Path(left) / name).read_bytes()).hexdigest() for name in files})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--replay-mode", choices=("CE", "KL"), default="KL")
    run = commands.add_parser("run")
    run.add_argument("--input", required=True)
    run.add_argument("--output", required=True)
    reload_parser = commands.add_parser("reload")
    reload_parser.add_argument("--input", required=True)
    reload_parser.add_argument("--run", required=True)
    reload_parser.add_argument("--output", required=True)
    compare = commands.add_parser("compare")
    compare.add_argument("--left", required=True)
    compare.add_argument("--right", required=True)
    compare.add_argument("--output", required=True)
    args = parser.parse_args()
    configure()
    if args.command == "prepare":
        value = make_input(args.replay_mode)
        validate_input(value)
        write_json(args.output, value)
        result = dict(status="FROZEN", inputDigest=value["inputDigest"])
    elif args.command == "run":
        result = train(json.loads(Path(args.input).read_bytes()), args.output)
    elif args.command == "reload":
        result = reload_check(json.loads(Path(args.input).read_bytes()), args.run)
        write_json(args.output, result)
    else:
        result = compare_runs(args.left, args.right)
        write_json(args.output, result)
    print(canonical(result).decode("ascii"))


if __name__ == "__main__":
    main()
