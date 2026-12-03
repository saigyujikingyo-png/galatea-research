"""Describe original-fit terminal logits only; no model, optimizer or quality gate."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys

VERSION = "TEMPORAL_TERMINAL_FIT/1"
LABELS = ("entails", "neutral", "contradicts")
ARMS = ("base", "ce", "paired")
CASES = ("direct-support", "direct-conflict", "future-unknown", "stale-state", "updated-support", "other-subject")
CASE_LABELS = ("entails", "contradicts", "neutral", "contradicts", "entails", "neutral")
BASE_ID = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
BASE_REVISION = "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c"
BASE_ASSETS = "7f4e6f0fc0d034077ad09c4fc3a1d6b3eed3be2380037d20f49b2ae72798ad46"
POLICY = dict(version="CLAIM_TASK_TIMELINE/1", modelId=BASE_ID, revision=BASE_REVISION,
              assetsSha256=BASE_ASSETS, temperature=1, dtype="float32", maxLength=512,
              maxItems=217, semantics="JOINT_DATED_CONTEXT_NLI_NOT_WORLD_TRUTH")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def canonical(value, *, sort_keys=False):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False, sort_keys=sort_keys)


def checksum(raw):
    return hashlib.sha256(raw.encode("utf-8") if isinstance(raw, str) else raw).hexdigest()


def same(left, right):
    # JSON structural equality also distinguishes bool/int and float/int fields.
    return canonical(left, sort_keys=True) == canonical(right, sort_keys=True)


def fields(value, names, reason):
    require(type(value) is dict and set(value) == set(names.split()), reason)


def sha(value):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None, "INVALID_SHA256")
    return value


def pinned(path, expected):
    sha(expected)
    source = Path(path)
    require(source.is_absolute() and source.stat().st_size <= 64 * 1024**2, "ABSOLUTE_BOUNDED_INPUT_REQUIRED")
    raw = source.read_bytes()
    require(len(raw) <= 64 * 1024**2 and checksum(raw) == expected, "INPUT_SHA256_MISMATCH")
    return raw.decode("utf-8")


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "DUPLICATE_JSON_KEY")
        result[key] = value
    return result


def reject_constant(_value):
    raise ValueError("NONFINITE_JSON_NUMBER")


def json_float(value):
    result = float(value)
    require(math.isfinite(result), "NONFINITE_JSON_NUMBER")
    return result


def parse(text):
    return json.loads(text, object_pairs_hook=unique_object, parse_constant=reject_constant, parse_float=json_float)


def jsonl(text):
    lines = text.splitlines()
    require(bool(lines) and all(line.strip() for line in lines), "NONEMPTY_JSONL_REQUIRED")
    return [parse(line) for line in lines]


def text_value(value):
    require(isinstance(value, str) and bool(value), "NONEMPTY_TEXT_REQUIRED")
    return value


def load_prepared(specs):
    """Reuse Root's exact accepted prepared bytes; check only the result joins."""
    require(len(specs) == 5 and len({str(Path(path).resolve()) for path, _ in specs}) == 5, "FIVE_DISTINCT_PREPARED_FILES")
    records, seen, requests = [], set(), set()
    for path, expected in specs:
        prepared = parse(pinned(path, expected))
        fields(prepared, "policy items requests bindings", "PREPARED_FIELDS")
        require(same(prepared["policy"], POLICY) and all(type(prepared[k]) is list and len(prepared[k]) == 216
                for k in ("items", "requests", "bindings")), "PREPARED_POLICY_OR_COUNT")
        for item, request, binding in zip(prepared["items"], prepared["requests"], prepared["bindings"], strict=True):
            fields(item, "itemId lang claim asOf evidence", "ITEM_FIELDS")
            fields(request, "id premise hypothesis", "REQUEST_FIELDS")
            fields(binding, "itemId requestId inputSha256 claimSha256 contextSha256 pairSha256 members", "BINDING_FIELDS")
            item_id, request_id = text_value(item["itemId"]), text_value(request["id"])
            require(item_id not in seen and request_id not in requests, "DUPLICATE_ITEM_OR_REQUEST_ID")
            require(item["lang"] in ("zh", "en", "ja") and request["hypothesis"] == item["claim"], "ITEM_TEXT_JOIN")
            claim, premise = text_value(request["hypothesis"]), text_value(request["premise"])
            input_sha = sha(binding["inputSha256"])
            require(binding["itemId"] == item_id and binding["requestId"] == request_id
                    and binding["claimSha256"] == checksum(claim) and binding["contextSha256"] == checksum(premise)
                    and binding["pairSha256"] == checksum(canonical([premise, claim]))
                    and request_id == "joint-" + checksum(canonical([item_id, input_sha, binding["contextSha256"]])), "PREPARED_RESULT_JOIN")
            seen.add(item_id)
            requests.add(request_id)
            records.append(dict(itemId=item_id, visible=item, inputSha256=input_sha, request=request, binding=binding))
    require(len(records) == 1080, "PREPARED_TOTAL_COUNT")
    return sorted(records, key=lambda row: row["itemId"])


def integer(value, low, high):
    return type(value) is int and low <= value <= high


def validate_report(report, arm):
    required = ("status inputPairs tokenizedPairs writtenPairs scoredPairs truncatedPairs removedTokens "
                "forwardBatchesAttempted forwardBatchesCompleted device dtype maxLength batchSize labelOrder stage "
                "unwrittenPairs modelId revision assetsSha256 modelKey runtime")
    fields(report, required + (" adapterSha256" if arm != "base" else ""), "WORKER_REPORT_FIELDS")
    require(report["status"] == "COMPLETE" and report["stage"] == "done", "COMPLETE_WORKER_REQUIRED")
    require(all(integer(report[key], 1080, 1080) for key in ("inputPairs", "tokenizedPairs", "writtenPairs", "scoredPairs"))
            and all(integer(report[key], 0, 0) for key in ("truncatedPairs", "removedTokens", "unwrittenPairs")), "WORKER_COUNTS")
    require(integer(report["batchSize"], 1, 16) and integer(report["maxLength"], 512, 512)
            and report["dtype"] == "float32" and report["device"] in ("cpu", "cuda")
            and same(report["labelOrder"], ["entailment", "neutral", "contradiction"]), "WORKER_SETTINGS")
    batches = (1080 + report["batchSize"] - 1) // report["batchSize"]
    require(all(integer(report[key], batches, batches) for key in ("forwardBatchesAttempted", "forwardBatchesCompleted")), "WORKER_BATCH_COUNTS")
    require((report["modelId"], report["revision"], report["assetsSha256"]) == (BASE_ID, BASE_REVISION, BASE_ASSETS), "WORKER_BASE_IDENTITY")
    runtime = report["runtime"]
    fields(runtime, "torch transformers tokenizerClass modelClass", "WORKER_RUNTIME_FIELDS")
    require(all(isinstance(value, str) and value for value in runtime.values())
            and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,127}", runtime["tokenizerClass"]) is not None
            and runtime["modelClass"] == "DebertaV2ForSequenceClassification", "WORKER_RUNTIME")
    key = BASE_ID + "@" + BASE_REVISION + ";assets=" + BASE_ASSETS + ";fp32;device=" + report["device"]
    key += ";max=512;tokenizer=" + runtime["tokenizerClass"]
    if arm != "base":
        key += ";adapter=" + sha(report["adapterSha256"])
    require(report["modelKey"] == key, "WORKER_MODEL_KEY")
    return key


def finite_logits(value):
    require(type(value) is list and len(value) == 3 and all(type(x) in (int, float)
            and math.isfinite(x) and abs(x) <= 1e6 for x in value), "FINITE_THREE_LOGITS_REQUIRED")
    return tuple(float(x) for x in value)


def load_arm(spec, records):
    name, scores_path, scores_sha, report_path, report_sha = spec
    report = parse(pinned(report_path, report_sha))
    model_key = validate_report(report, name)
    by_request = {record["request"]["id"]: record for record in records}
    logits = {}
    for row in jsonl(pinned(scores_path, scores_sha)):
        fields(row, "id modelKey pairSha256 claimText evidenceText logits scoreBinding missing status tokenization", "SCORE_FIELDS")
        require(isinstance(row["id"], str) and row["id"] in by_request, "SCORE_REQUEST_ID")
        record = by_request[row["id"]]
        item_id, request = record["itemId"], record["request"]
        require(item_id not in logits, "DUPLICATE_SCORE_ID")
        require(row["modelKey"] == model_key and row["pairSha256"] == record["binding"]["pairSha256"]
                and row["claimText"] == request["hypothesis"] and row["evidenceText"] == request["premise"]
                and same(row["scoreBinding"], dict(nliModelKey=model_key, claimText=request["hypothesis"], evidenceText=request["premise"])), "SCORE_TEXT_OR_MODEL_BINDING")
        require(row["status"] == "SCORED" and same(row["missing"], dict(nli=False)), "COMPLETE_SCORE_REQUIRED")
        tokens = row["tokenization"]
        fields(tokens, "originalPairTokens inputTokens removedTokens truncated", "TOKENIZATION_FIELDS")
        require(integer(tokens["originalPairTokens"], 1, 512) and integer(tokens["inputTokens"], 1, 512)
                and tokens["originalPairTokens"] == tokens["inputTokens"] and integer(tokens["removedTokens"], 0, 0)
                and tokens["truncated"] is False, "UNTRUNCATED_SCORE_REQUIRED")
        logits[item_id] = finite_logits(row["logits"])
    require(set(logits) == {r["itemId"] for r in records}, "SCORE_COVERAGE")
    return logits, dict(scoresSha256=scores_sha, reportSha256=report_sha, modelKey=model_key,
                        adapterSha256=report.get("adapterSha256"))


def prediction(logits):
    winners = [index for index, value in enumerate(logits) if value == max(logits)]
    return LABELS[winners[0]] if len(winners) == 1 else None


def fresh_directory(path):
    supplied = Path(path)
    require(supplied.is_absolute(), "ABSOLUTE_OUTPUT_REQUIRED")
    target = supplied.parent.resolve(strict=True) / supplied.name
    source = Path(__file__).resolve().parents[3]
    require(not target.exists() and not target.is_relative_to(source)
            and not any(part.lower().startswith("onedrive") for part in target.parts), "FRESH_EXTERNAL_OUTPUT_REQUIRED")
    target.mkdir()
    return target


def write_bytes(directory, name, raw):
    with (directory / name).open("xb") as stream:
        stream.write(raw)
    return checksum(raw)


def write_json(directory, name, value):
    return write_bytes(directory, name, (canonical(value) + "\n").encode("utf-8"))


def freeze_predictions(directory, records, arms, arm_pins, prepared_pins, labels_sha, index_sha):
    frozen = dict(version=VERSION, status="FROZEN", items=len(records), labelOrder=list(LABELS),
                  rule="UNIQUE_RAW_LOGIT_ARGMAX_TIES_MISSING", preparedSha256=prepared_pins,
                  unopenedAnalysisPins=dict(labelsSha256=sha(labels_sha), pairIndexSha256=sha(index_sha)), arms={})
    predictions = {}
    for arm in ARMS:
        predictions[arm] = {r["itemId"]: prediction(arms[arm][r["itemId"]]) for r in records}
        missing = [item_id for item_id, label in predictions[arm].items() if label is None]
        content = "".join(canonical(dict(itemId=item_id, label=label)) + "\n"
                          for item_id, label in predictions[arm].items() if label is not None).encode("utf-8")
        filename = arm + "-predictions.jsonl"
        digest = write_bytes(directory, filename, content)
        frozen["arms"][arm] = dict(arm_pins[arm], predictionsFile=filename, predictionsSha256=digest,
                                  predicted=len(records) - len(missing), missing=len(missing), missingIds=missing)
    frozen_sha = write_json(directory, "PREDICTIONS-FROZEN.json", frozen)
    return predictions, frozen, frozen_sha


def load_labels(spec, records):
    """Called only after the three prediction files and freeze marker are closed."""
    by_id, labels = {r["itemId"]: r for r in records}, {}
    for row in jsonl(pinned(*spec)):
        fields(row, "itemId familyId label split case", "LABEL_FIELDS")
        require(isinstance(row["itemId"], str), "LABEL_ITEM_ID")
        match = re.fullmatch(r"TL1-(F(?:0[1-9]|[1-5][0-9]|60))-([1-6])-(zh|en|ja)", row["itemId"])
        require(match is not None and row["itemId"] in by_id and row["itemId"] not in labels, "LABEL_MEMBERSHIP")
        case_index = int(match[2]) - 1
        require(row["split"] == "fit" and row["familyId"] == match[1] and row["case"] == CASES[case_index]
                and row["label"] == CASE_LABELS[case_index] and by_id[row["itemId"]]["visible"]["lang"] == match[3], "ORIGINAL_FIT_LABEL_CONTRACT")
        labels[row["itemId"]] = row
    require(set(labels) == set(by_id) and Counter(r["label"] for r in labels.values()) == dict.fromkeys(LABELS, 360), "LABEL_COVERAGE")
    return labels


def pair_module():
    path = Path(__file__).resolve().parents[1] / "temporal-pair" / "pairs.py"
    spec = importlib.util.spec_from_file_location("temporal_fit_visible_pairs", path)
    require(spec is not None and spec.loader is not None, "LOCAL_PAIR_MODULE_REQUIRED")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def terminal_ce(logits, gold):
    maximum = max(logits)
    return maximum - logits[LABELS.index(gold)] + math.log(math.fsum(math.exp(z - maximum) for z in logits))


def softplus(value):
    return max(value, 0.0) + math.log1p(math.exp(-abs(value)))


def metrics(ids, labels, logits, predictions):
    confusion, support, missing = [[0] * 3 for _ in LABELS], [0] * 3, [0] * 3
    for item_id in ids:
        gold_index = LABELS.index(labels[item_id]["label"])
        support[gold_index] += 1
        predicted = predictions[item_id]
        if predicted is None:
            missing[gold_index] += 1
        else:
            confusion[gold_index][LABELS.index(predicted)] += 1
    predicted_count = [sum(row[i] for row in confusion) for i in range(3)]
    f1 = [2 * confusion[i][i] / (support[i] + predicted_count[i]) if support[i] + predicted_count[i] else 0.0 for i in range(3)]
    correct = sum(confusion[i][i] for i in range(3))
    return dict(total=len(ids), labels=list(LABELS), goldSupport=dict(zip(LABELS, support)), confusion=confusion,
                correct=correct, missing=sum(missing), missingByGold=dict(zip(LABELS, missing)), accuracy=correct / len(ids),
                classF1=dict(zip(LABELS, f1)), macroF1=math.fsum(f1) / 3,
                terminalMeanCE=math.fsum(terminal_ce(logits[i], labels[i]["label"]) for i in ids) / len(ids))


def grouped_metrics(records, labels, logits, predictions):
    groups = {"case": defaultdict(list), "language": defaultdict(list), "family": defaultdict(list)}
    for row in records:
        item_id = row["itemId"]
        groups["case"][labels[item_id]["case"]].append(item_id)
        groups["language"][row["visible"]["lang"]].append(item_id)
        groups["family"][labels[item_id]["familyId"]].append(item_id)
    result = dict(overall=metrics([r["itemId"] for r in records], labels, logits, predictions))
    for kind, members in groups.items():
        result[kind] = {key: metrics(ids, labels, logits, predictions) for key, ids in sorted(members.items())}
    return result


def evidence_relation(a, b):
    left = Counter((e["recorded"], e["statement"]) for e in a["evidence"])
    right = Counter((e["recorded"], e["statement"]) for e in b["evidence"])
    if left == right:
        return "identical"
    require(not (left - right) and sum((right - left).values()) == 1, "UNEXPECTED_TIME_EVIDENCE_CHANGE")
    return "added"


def case_pairs(records, labels, index):
    by_id, grouped = {r["itemId"]: r for r in records}, defaultdict(dict)
    for item_id, label in labels.items():
        key = label["familyId"], by_id[item_id]["visible"]["lang"]
        require(label["case"] not in grouped[key], "DUPLICATE_CASE_IN_FAMILY_LANGUAGE")
        grouped[key][label["case"]] = item_id
    require(len(grouped) == 180 and all(set(group) == set(CASES) for group in grouped.values()), "CASE_PAIR_COVERAGE")
    indexed = {(p["a"]["itemId"], p["b"]["itemId"]): p["kind"] for p in index["pairs"]}
    result, found = [], set()
    for (family, lang), group in sorted(grouped.items()):
        for kind, ca, cb in (("subject", 4, 5), ("timeMatched", 1, 2), ("oldNew", 3, 4)):
            a, b = group[CASES[ca]], group[CASES[cb]]
            relation = evidence_relation(by_id[a]["visible"], by_id[b]["visible"]) if kind == "timeMatched" else None
            expected_kind = "subject" if kind == "subject" else "time" if kind == "timeMatched" and relation == "identical" else None
            require(indexed.get((a, b)) == expected_kind, "INDEX_CASE_PAIR_MISMATCH")
            if expected_kind:
                found.add((a, b))
            result.append(dict(kind=kind, familyId=family, language=lang, a=a, b=b,
                               evidenceRelation=relation, indexedKind=expected_kind))
    require(found == set(indexed) and len(found) == 300, "INDEX_CASE_PAIR_COVERAGE")
    require(Counter(p["evidenceRelation"] for p in result if p["kind"] == "timeMatched") == {"identical": 120, "added": 60}, "TIME_EVIDENCE_PARTITION")
    return result


def margin_metrics(kind, a_logits, b_logits, both_correct):
    require(kind in ("subject", "time"), "INDEX_PAIR_KIND")
    positive = 0 if kind == "subject" else 2
    gap_a, gap_b = a_logits[positive] - a_logits[1], b_logits[positive] - b_logits[1]
    delta = gap_a - gap_b
    return dict(kind=kind, gapLabels=[LABELS[positive], "neutral"], gapA=gap_a, gapB=gap_b, delta=delta,
                margin=1, deltaPositive=delta > 0, marginMet=delta >= 1, bothCorrect=both_correct,
                marginMetButNotBoth=delta >= 1 and not both_correct, softplus=softplus(1 - delta))


def pair_traces(pairs, labels, arms, predictions):
    traces = []
    for arm in ARMS:
        for pair in pairs:
            ends = {}
            for side in ("a", "b"):
                item_id = pair[side]
                gold, predicted = labels[item_id]["label"], predictions[arm][item_id]
                ends[side] = dict(itemId=item_id, gold=gold, prediction=predicted, logits=list(arms[arm][item_id]), correct=gold == predicted)
            both = ends["a"]["correct"] and ends["b"]["correct"]
            trace = dict(arm=arm, kind=pair["kind"], familyId=pair["familyId"], language=pair["language"],
                         **ends, bothCorrect=both, missingEndpoint=any(e["prediction"] is None for e in ends.values()),
                         evidenceRelation=pair["evidenceRelation"], indexedKind=pair["indexedKind"])
            if pair["indexedKind"]:
                trace["margin"] = margin_metrics(pair["indexedKind"], ends["a"]["logits"], ends["b"]["logits"], both)
            traces.append(trace)
    return traces


def pair_summary(rows):
    return dict(total=len(rows), bothCorrect=sum(r["bothCorrect"] for r in rows),
                bothCorrectRate=sum(r["bothCorrect"] for r in rows) / len(rows),
                missingEndpointPairs=sum(r["missingEndpoint"] for r in rows))


def indexed_summary(rows):
    result = dict(total=len(rows), meanSoftplus=math.fsum(r["margin"]["softplus"] for r in rows) / len(rows))
    for key in ("deltaPositive", "marginMet", "bothCorrect", "marginMetButNotBoth"):
        count = sum(r["margin"][key] for r in rows)
        result[key] = dict(count=count, rate=count / len(rows))
    return result


def analyze(records, labels, index, arms, predictions):
    pairs = case_pairs(records, labels, index)
    traces = pair_traces(pairs, labels, arms, predictions)
    summaries = {}
    for arm in ARMS:
        rows = [row for row in traces if row["arm"] == arm]
        by_kind = {kind: pair_summary([r for r in rows if r["kind"] == kind]) for kind in ("subject", "timeMatched", "oldNew")}
        by_kind["timeMatched"]["byEvidence"] = {relation: pair_summary([r for r in rows if r["kind"] == "timeMatched" and r["evidenceRelation"] == relation])
                                                    for relation in ("identical", "added")}
        indexed = [r for r in rows if r["indexedKind"]]
        by_index = dict(all=indexed_summary(indexed))
        by_index.update({kind: indexed_summary([r for r in indexed if r["indexedKind"] == kind]) for kind in ("subject", "time")})
        summaries[arm] = dict(classification=grouped_metrics(records, labels, arms[arm], predictions[arm]),
                              casePairs=by_kind, indexedPairs=by_index)
    return summaries, traces


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--prepared", nargs=2, action="append", required=True, metavar=("FILE", "SHA256"))
    parser.add_argument("--arm", nargs=5, action="append", required=True, metavar=("NAME", "SCORES", "SCORES_SHA", "REPORT", "REPORT_SHA"))
    parser.add_argument("--labels", nargs=2, required=True, metavar=("FILE", "SHA256"))
    parser.add_argument("--pair-index", nargs=2, required=True, metavar=("FILE", "SHA256"))
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    require(len(args.arm) == 3 and {spec[0] for spec in args.arm} == set(ARMS), "THREE_NAMED_ARMS_REQUIRED")
    directory = fresh_directory(args.out)
    report = dict(version=VERSION, status="STARTED", stage="prepared", labelOrder=list(LABELS),
                  interpretation="IN_SAMPLE_TERMINAL_FIT_DIAGNOSIS_ONLY")
    try:
        records = load_prepared(args.prepared)
        report["stage"] = "worker-results"
        arms, arm_pins = {}, {}
        for spec in args.arm:
            arms[spec[0]], arm_pins[spec[0]] = load_arm(spec, records)
        require(arm_pins["ce"]["adapterSha256"] != arm_pins["paired"]["adapterSha256"], "DISTINCT_FINAL_ADAPTER_PINS_REQUIRED")
        report["stage"] = "predictions-freeze"
        predictions, frozen, frozen_sha = freeze_predictions(directory, records, arms, arm_pins,
            [pin for _, pin in args.prepared], args.labels[1], args.pair_index[1])
        report["predictionsFrozenSha256"] = frozen_sha
        report["inputs"] = dict(preparedSha256=frozen["preparedSha256"], arms=arm_pins,
                                labelsSha256=args.labels[1], pairIndexSha256=args.pair_index[1])
        # This is the first possible open of labels, followed by the first index open.
        report["stage"] = "labels"
        labels = load_labels(args.labels, records)
        report["stage"] = "pair-index"
        index_text = pinned(*args.pair_index)
        pair_records = [dict(itemId=r["itemId"], label=labels[r["itemId"]]["label"], visible=r["visible"], inputSha256=r["inputSha256"]) for r in records]
        index, stats = pair_module().verify_index(index_text, pair_records, frozen["preparedSha256"] + [args.labels[1]])
        report["stage"] = "analysis"
        summaries, traces = analyze(records, labels, index, arms, predictions)
        trace_raw = "".join(canonical(row) + "\n" for row in traces).encode("utf-8")
        report.update(arms=summaries, pairIndex=stats, pairTraceRows=len(traces),
                      pairTraceSha256=write_bytes(directory, "pair-trace.jsonl", trace_raw), status="COMPLETE", stage="done")
    except Exception as error:
        report.update(status="FAILED", errorType=type(error).__name__, error=str(error)[:500])
    write_json(directory, "diagnostic.json", report)
    print(canonical({key: report[key] for key in ("status", "stage", "error") if key in report}))
    return 0 if report["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(canonical(dict(status="REFUSED", errorType=type(error).__name__, error=str(error)[:500])))
        raise SystemExit(1)
