"""Handwritten synthetic checks only. Root runs this separately from real diagnosis."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys


def analysis_module():
    path = Path(__file__).resolve().with_name("diagnose.py")
    spec = importlib.util.spec_from_file_location("temporal_fit_check_analysis", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def expect_failure(action, message):
    try:
        action()
    except ValueError as error:
        assert str(error) == message, (str(error), message)
    else:
        raise AssertionError("expected refusal: " + message)


def numeric_checks(d):
    ids = list("abcdef")
    gold = ["entails", "entails", "neutral", "neutral", "contradicts", "contradicts"]
    logits = dict(zip(ids, [(2, 0, 0), (0, 2, 0), (0, 2, 0), (2, 2, 0), (0, 0, 2), (2, 0, 0)]))
    labels = {item_id: dict(label=label) for item_id, label in zip(ids, gold)}
    predicted = {item_id: d.prediction(z) for item_id, z in logits.items()}
    result = d.metrics(ids, labels, logits, predicted)
    assert result["labels"] == ["entails", "neutral", "contradicts"]
    assert result["confusion"] == [[1, 1, 0], [0, 1, 0], [1, 0, 1]]
    assert (result["total"], result["correct"], result["missing"], result["accuracy"]) == (6, 3, 1, 0.5)
    assert result["goldSupport"] == dict.fromkeys(d.LABELS, 2)
    assert result["missingByGold"] == dict(entails=0, neutral=1, contradicts=0)
    assert math.isclose(result["macroF1"], 5 / 9, rel_tol=0, abs_tol=1e-15)
    expected_ce = (5 * math.log1p(2 * math.exp(-2)) + 4 + math.log(2 + math.exp(-2))) / 6
    assert math.isclose(result["terminalMeanCE"], expected_ce, rel_tol=0, abs_tol=1e-15)
    all_missing = d.metrics(ids, labels, dict.fromkeys(ids, (0, 0, 0)), dict.fromkeys(ids))
    assert all_missing["missing"] == 6 and all_missing["macroF1"] == 0
    assert math.isclose(all_missing["terminalMeanCE"], math.log(3), rel_tol=0, abs_tol=1e-15)
    assert d.terminal_ce((-1e6, 1e6, 0), "entails") == 2e6
    assert d.terminal_ce((-1e6, 1e6, 0), "neutral") == 0
    assert d.terminal_ce((1e6, 1e6, 1e6), "contradicts") == math.log(3)
    assert d.softplus(4e6) == 4e6 and d.softplus(-4e6) == 0 and d.softplus(0) == math.log(2)
    assert math.isclose(d.terminal_ce((0.2, -0.4, 0.7), "entails"),
                        d.terminal_ce((1000.2, 999.6, 1000.7), "entails"), rel_tol=0, abs_tol=1e-12)
    for kind, a, b, gold_a in (("subject", (2, 0, 3), (0, 0, 3), "entails"),
                               ("time", (3, 0, 2), (3, 0, 0), "contradicts")):
        assert d.prediction(a) != gold_a and d.prediction(b) != "neutral"
        result = d.margin_metrics(kind, a, b, False)
        assert result["delta"] == 2 and result["deltaPositive"] and result["marginMet"]
        assert result["marginMetButNotBoth"] and not result["bothCorrect"]
        assert result["softplus"] == math.log1p(math.exp(-1))
        reversed_result = d.margin_metrics(kind, b, a, False)
        assert reversed_result["delta"] == -2 and not reversed_result["marginMet"]
    extreme = d.margin_metrics("subject", (1e6, -1e6, 0), (-1e6, 1e6, 0), True)
    assert extreme["delta"] == 4e6 and extreme["softplus"] == 0
    negative = d.margin_metrics("subject", (-1e6, 1e6, 0), (1e6, -1e6, 0), False)
    assert negative["softplus"] == 4000001
    boundary = d.margin_metrics("subject", (1, 0, 0), (0, 0, 0), False)
    assert boundary["deltaPositive"] and boundary["marginMet"] and boundary["softplus"] == math.log(2)
    zero = d.margin_metrics("subject", (0, 0, 0), (0, 0, 0), False)
    assert not zero["deltaPositive"] and not zero["marginMet"]
    expect_failure(lambda: d.finite_logits([0, True, 1]), "FINITE_THREE_LOGITS_REQUIRED")
    expect_failure(lambda: d.finite_logits([0, float("inf"), 1]), "FINITE_THREE_LOGITS_REQUIRED")
    expect_failure(lambda: d.parse('{"a":1,"a":2}'), "DUPLICATE_JSON_KEY")
    expect_failure(lambda: d.parse('[NaN]'), "NONFINITE_JSON_NUMBER")
    expect_failure(lambda: d.parse('[1e309]'), "NONFINITE_JSON_NUMBER")


def evidence_checks(d):
    old = dict(memoryId="a", recorded="2030-01-01", statement="synthetic old")
    update = dict(memoryId="b", recorded="2030-02-01", statement="synthetic update")
    a = dict(evidence=[old, update])
    b = dict(evidence=[dict(update, memoryId="x"), dict(old, memoryId="y")])
    assert d.evidence_relation(a, b) == "identical"
    # Multisets retain repeated records; memory IDs and ordering do not matter.
    added = dict(evidence=b["evidence"] + [dict(old, memoryId="z")])
    assert d.evidence_relation(a, added) == "added"
    expect_failure(lambda: d.evidence_relation(a, dict(evidence=[old])), "UNEXPECTED_TIME_EVIDENCE_CHANGE")
    expect_failure(lambda: d.evidence_relation(a, dict(evidence=[old, dict(update, statement="changed")])), "UNEXPECTED_TIME_EVIDENCE_CHANGE")
    expect_failure(lambda: d.evidence_relation(a, dict(evidence=added["evidence"] + [old])), "UNEXPECTED_TIME_EVIDENCE_CHANGE")


def fixture_rows(d):
    """Handwritten names/dates/text, not the corpus generator or an expected-state oracle."""
    headers = {"en": ("As of ", ".\nEvidence in recorded-date order:\n", "Recorded: "),
               "zh": ("\u57fa\u51c6\u65e5\u671f\uff1a", "\u3002\n\u6309\u8bb0\u5f55\u65e5\u671f\u5217\u51fa\u7684\u8bc1\u636e\uff1a\n", "\u8bb0\u5f55\u65e5\u671f\uff1a"),
               "ja": ("\u57fa\u6e96\u65e5\uff1a", "\u3002\n\u8a18\u9332\u65e5\u9806\u306e\u8a3c\u62e0\uff1a\n", "\u8a18\u9332\u65e5\uff1a")}
    old_date, query_date, later = "2030-01-01", "2030-02-01", "2030-03-01"
    prefixes = {"en": "On " + query_date + ", ", "zh": "\u5728" + query_date + "\uff0c", "ja": query_date + "\u6642\u70b9\u3067\u3001"}
    rows, labels = [], []
    for family in range(1, 61):
        owner, other = f"SYN{family:02}", f"ALT{family:02}"
        body = owner + " has blue as its synthetic lamp value."

        def actual(name, value, when):
            return (name + " has exactly one synthetic lamp value at any instant. Actual observation confirms "
                    + value + " for the explicit validity interval " + when + " through " + when + ", inclusive, only.")

        old = actual(owner, "red", old_date)
        new = actual(owner, "blue", query_date)
        plan = owner + " has an unconfirmed blue synthetic plan."
        for lang in ("zh", "en", "ja"):
            future = prefixes[lang] + body
            time_evidence = [(old_date, old)] + ([(old_date, plan)] if family > 40 else [])
            cases = [(body, old_date, [(old_date, actual(owner, "blue", old_date))]),
                     (body, old_date, [(old_date, old)]), (future, later, time_evidence),
                     (prefixes[lang] + body.replace("blue", "red"), later, [(old_date, old), (query_date, new)]),
                     (future, later, [(old_date, old), (query_date, new)]),
                     (future, later, [(query_date, actual(other, "blue", query_date)), (old_date, old)])]
            for case, (claim, as_of, entries) in enumerate(cases, 1):
                item_id = f"TL1-F{family:02}-{case}-{lang}"
                item = dict(itemId=item_id, lang=lang, claim=claim, asOf=as_of,
                            evidence=[dict(memoryId=f"m-{case}-{i}", recorded=when, statement=statement)
                                      for i, (when, statement) in enumerate(entries)])
                head, middle, dated = headers[lang]
                premise, members = head + as_of + middle, []
                for i, entry in enumerate(sorted(item["evidence"], key=lambda e: (e["recorded"], e["memoryId"]))):
                    premise += ("\n\n" if i else "") + dated + entry["recorded"] + "\n"
                    start = len(premise.encode("utf-8"))
                    premise += entry["statement"]
                    members.append(dict(memoryId=entry["memoryId"], recorded=entry["recorded"], statementSha256=d.checksum(entry["statement"]),
                                        startInclusive=start, endExclusive=len(premise.encode("utf-8"))))
                input_sha, context_sha = d.checksum(d.canonical(item)), d.checksum(premise)
                request_id = "joint-" + d.checksum(d.canonical([item_id, input_sha, context_sha]))
                request = dict(id=request_id, premise=premise, hypothesis=claim)
                binding = dict(itemId=item_id, requestId=request_id, inputSha256=input_sha, claimSha256=d.checksum(claim),
                               contextSha256=context_sha, pairSha256=d.checksum(d.canonical([premise, claim])), members=members)
                rows.append(dict(itemId=item_id, visible=item, inputSha256=input_sha, request=request, binding=binding))
                labels.append(dict(itemId=item_id, familyId=f"F{family:02}", label=d.CASE_LABELS[case - 1], split="fit", case=d.CASES[case - 1]))
    return sorted(rows, key=lambda r: r["itemId"]), sorted(labels, key=lambda r: r["itemId"])


def save(d, directory, name, value, *, lines=False):
    content = ("".join(d.canonical(row) + "\n" for row in value) if lines else d.canonical(value) + "\n").encode("utf-8")
    digest = d.write_bytes(directory, name, content)
    return [str(directory / name), digest]


def fixture_files(d, directory):
    records, labels = fixture_rows(d)
    prepared = []
    for i in range(5):
        chunk = records[216 * i:216 * (i + 1)]
        value = dict(policy=d.POLICY, items=[r["visible"] for r in chunk], requests=[r["request"] for r in chunk], bindings=[r["binding"] for r in chunk])
        prepared.append(save(d, directory, f"prepared-{i}.json", value))
    label_spec = save(d, directory, "labels.jsonl", labels, lines=True)
    labeled = [dict(row, label=label["label"]) for row, label in zip(records, labels, strict=True)]
    index, stats = d.pair_module().build_index(labeled, [pin for _, pin in prepared] + [label_spec[1]])
    assert (stats["subjectPairs"], stats["timePairs"], stats["timeCandidates"], stats["excludedAddedEvidence"]) == (180, 120, 180, 60)
    index_spec = save(d, directory, "pair-index.json", index)
    arms, expected, raw_arms, reports = [], {}, {}, {}
    for arm in d.ARMS:
        key = d.BASE_ID + "@" + d.BASE_REVISION + ";assets=" + d.BASE_ASSETS + ";fp32;device=cpu;max=512;tokenizer=SyntheticTokenizer"
        adapter = None if arm == "base" else ("a" if arm == "ce" else "b") * 64
        if adapter:
            key += ";adapter=" + adapter
        report = dict(status="COMPLETE", stage="done", inputPairs=1080, tokenizedPairs=1080, writtenPairs=1080,
                      scoredPairs=1080, truncatedPairs=0, removedTokens=0, unwrittenPairs=0,
                      forwardBatchesAttempted=270, forwardBatchesCompleted=270, device="cpu", dtype="float32",
                      maxLength=512, batchSize=4, labelOrder=["entailment", "neutral", "contradiction"],
                      modelId=d.BASE_ID, revision=d.BASE_REVISION, assetsSha256=d.BASE_ASSETS, modelKey=key,
                      runtime=dict(torch="synthetic-not-loaded", transformers="synthetic-not-loaded",
                                   tokenizerClass="SyntheticTokenizer", modelClass="DebertaV2ForSequenceClassification"))
        if adapter:
            report["adapterSha256"] = adapter
        raw, expected[arm] = [], {}
        for i, (record, label) in enumerate(zip(records, labels, strict=True)):
            gold = d.LABELS.index(label["label"])
            predicted_index = gold if arm == "base" else (gold + 1) % 3 if arm == "ce" else 0
            z = [3 if j == predicted_index else 0 for j in range(3)]
            expected[arm][record["itemId"]] = d.LABELS[predicted_index]
            if arm == "base" and i == 0:
                z, expected[arm][record["itemId"]] = [0, 0, 0], None
            request = record["request"]
            raw.append(dict(id=request["id"], modelKey=key, pairSha256=record["binding"]["pairSha256"],
                            claimText=request["hypothesis"], evidenceText=request["premise"], logits=z,
                            scoreBinding=dict(nliModelKey=key, claimText=request["hypothesis"], evidenceText=request["premise"]),
                            missing=dict(nli=False), status="SCORED",
                            tokenization=dict(originalPairTokens=30, inputTokens=30, removedTokens=0, truncated=False)))
        score_spec = save(d, directory, arm + "-scores.jsonl", raw, lines=True)
        report_spec = save(d, directory, arm + "-report.json", report)
        arms.append([arm] + score_spec + report_spec)
        raw_arms[arm], reports[arm] = raw, report
    return records, prepared, label_spec, index_spec, arms, expected, raw_arms, reports


def binding_checks(d, directory, records, prepared, arms, raw_arms, reports):
    original = raw_arms["base"][0]
    variants = [(dict(original, pairSha256="f" * 64), "SCORE_TEXT_OR_MODEL_BINDING"),
                (dict(original, evidenceText="different synthetic text"), "SCORE_TEXT_OR_MODEL_BINDING"),
                (dict(original, scoreBinding=dict(original["scoreBinding"], nliModelKey="wrong")), "SCORE_TEXT_OR_MODEL_BINDING"),
                (dict(original, tokenization=dict(original["tokenization"], truncated=True)), "UNTRUNCATED_SCORE_REQUIRED"),
                (dict(original, logits=[0, 0]), "FINITE_THREE_LOGITS_REQUIRED"),
                (dict(original, missing=dict(nli=True)), "COMPLETE_SCORE_REQUIRED")]
    for i, (row, reason) in enumerate(variants):
        score_spec = save(d, directory, f"bad-score-{i}.jsonl", [row], lines=True)
        expect_failure(lambda: d.load_arm(["base"] + score_spec + arms[0][3:], records), reason)
    duplicate = save(d, directory, "duplicate-score.jsonl", [original, original], lines=True)
    expect_failure(lambda: d.load_arm(["base"] + duplicate + arms[0][3:], records), "DUPLICATE_SCORE_ID")
    incomplete = save(d, directory, "incomplete-score.jsonl", [original], lines=True)
    expect_failure(lambda: d.load_arm(["base"] + incomplete + arms[0][3:], records), "SCORE_COVERAGE")
    for report, reason in ((dict(reports["base"], status="FAILED"), "COMPLETE_WORKER_REQUIRED"),
                           (dict(reports["base"], scoredPairs=1079), "WORKER_COUNTS"),
                           (dict(reports["base"], labelOrder=["entailment", "contradiction", "neutral"]), "WORKER_SETTINGS"),
                           (dict(reports["ce"], modelKey=reports["paired"]["modelKey"]), "WORKER_MODEL_KEY")):
        arm = "ce" if "adapterSha256" in report else "base"
        expect_failure(lambda: d.validate_report(report, arm), reason)
    bad = json.loads(Path(prepared[0][0]).read_text(encoding="utf-8"))
    bad["bindings"][0]["pairSha256"] = "f" * 64
    bad_spec = save(d, directory, "bad-prepared.json", bad)
    expect_failure(lambda: d.load_prepared([bad_spec] + prepared[1:]), "PREPARED_RESULT_JOIN")


def run_cli(d, root, name, prepared, arms, labels, index):
    output = root / name
    command = [sys.executable, "-X", "utf8", "-I", "-B", str(Path(__file__).resolve().with_name("diagnose.py"))]
    for spec in prepared:
        command.extend(["--prepared"] + spec)
    for spec in arms:
        command.extend(["--arm"] + spec)
    command.extend(["--labels"] + labels + ["--pair-index"] + index + ["--out", str(output)])
    env = dict(os.environ, TEMP=str(root / "temp"), TMP=str(root / "temp"), TMPDIR=str(root / "temp"))
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", env=env, timeout=60, check=False)
    d.write_bytes(root, name + "-stdout.txt", result.stdout.encode("utf-8"))
    d.write_bytes(root, name + "-stderr.txt", result.stderr.encode("utf-8"))
    report = json.loads((output / "diagnostic.json").read_text(encoding="utf-8"))
    return output, result.returncode, report


def verify_frozen(output, expected):
    marker_raw = (output / "PREDICTIONS-FROZEN.json").read_bytes()
    marker = json.loads(marker_raw)
    assert marker["status"] == "FROZEN" and marker["items"] == 1080
    hashes = {}
    for arm, known in expected.items():
        raw = (output / (arm + "-predictions.jsonl")).read_bytes()
        hashes[arm] = hashlib.sha256(raw).hexdigest()
        assert marker["arms"][arm]["predictionsSha256"] == hashes[arm]
        rows = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
        assert rows == [dict(itemId=item_id, label=label) for item_id, label in known.items() if label is not None]
        assert marker["arms"][arm]["missingIds"] == [item_id for item_id, label in known.items() if label is None]
    return hashes, hashlib.sha256(marker_raw).hexdigest()


def cli_checks(d, root, prepared, arms, labels, index, expected):
    missing_labels = [str(root / "absent-labels.jsonl"), labels[1]]
    missing_index = [str(root / "absent-index.json"), index[1]]
    assert not Path(missing_labels[0]).exists() and not Path(missing_index[0]).exists()
    first, code, report = run_cli(d, root, "missing-labels", prepared, arms, missing_labels, missing_index)
    assert code == 1 and report["status"] == "FAILED" and report["stage"] == "labels"
    hashes, frozen_sha = verify_frozen(first, expected)
    assert report["predictionsFrozenSha256"] == frozen_sha
    second, code, report = run_cli(d, root, "missing-index", prepared, arms, labels, missing_index)
    assert code == 1 and report["status"] == "FAILED" and report["stage"] == "pair-index"
    assert verify_frozen(second, expected)[0] == hashes
    changed = [json.loads(line) for line in Path(labels[0]).read_text(encoding="utf-8").splitlines()]
    changed[0]["label"] = "neutral"
    changed_labels = save(d, root, "changed-labels.jsonl", changed, lines=True)
    third, code, report = run_cli(d, root, "changed-labels", prepared, arms, changed_labels, index)
    assert code == 1 and report["stage"] == "labels" and report["error"] == "ORIGINAL_FIT_LABEL_CONTRACT"
    assert verify_frozen(third, expected)[0] == hashes
    complete, code, report = run_cli(d, root, "complete", prepared, arms, labels, index)
    assert code == 0 and report["status"] == "COMPLETE" and report["stage"] == "done"
    complete_hashes, frozen_sha = verify_frozen(complete, expected)
    assert complete_hashes == hashes and report["predictionsFrozenSha256"] == frozen_sha
    base = report["arms"]["base"]["classification"]["overall"]
    assert (base["total"], base["correct"], base["missing"]) == (1080, 1079, 1)
    assert base["confusion"] == [[359, 0, 0], [0, 360, 0], [0, 0, 360]]
    assert base["goldSupport"] == dict.fromkeys(d.LABELS, 360)
    assert math.isclose(base["macroF1"], (718 / 719 + 2) / 3, rel_tol=0, abs_tol=1e-15)
    assert report["arms"]["ce"]["classification"]["overall"]["macroF1"] == 0
    assert report["arms"]["paired"]["classification"]["overall"]["macroF1"] == 1 / 6
    for arm in d.ARMS:
        summary = report["arms"][arm]
        assert set(summary["classification"]["case"]) == set(d.CASES)
        assert all(m["total"] == 180 for m in summary["classification"]["case"].values())
        assert all(m["total"] == 360 for m in summary["classification"]["language"].values())
        assert len(summary["classification"]["family"]) == 60
        assert all(m["total"] == 18 for m in summary["classification"]["family"].values())
        assert all(summary["casePairs"][kind]["total"] == 180 for kind in ("subject", "timeMatched", "oldNew"))
        assert {k: v["total"] for k, v in summary["casePairs"]["timeMatched"]["byEvidence"].items()} == {"identical": 120, "added": 60}
        assert {k: v["total"] for k, v in summary["indexedPairs"].items()} == {"all": 300, "subject": 180, "time": 120}
    raw = (complete / "pair-trace.jsonl").read_bytes()
    traces = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    assert report["pairTraceSha256"] == hashlib.sha256(raw).hexdigest()
    assert report["pairTraceRows"] == len(traces) == 1620
    assert sum("margin" in row for row in traces) == 900
    assert all("margin" not in row for row in traces if row["kind"] == "oldNew" or row["evidenceRelation"] == "added")
    # Failure directories and their frozen predictions remain intact after success.
    assert verify_frozen(first, expected)[0] == hashes
    return dict(subprocesses=4, missingLabelsAfterFreeze=True, missingIndexAfterFreeze=True,
                changedLabelsLeavePredictionsUnchanged=True, completeSyntheticDiagnosis=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    d = analysis_module()
    root = d.fresh_directory(args.out)
    (root / "temp").mkdir()
    (root / "fixtures").mkdir()
    d.write_json(root, "INDEX.json", dict(syntheticOnly=True, modelExecution=False,
                 note="Handwritten texts and fabricated worker metadata; no real model or original corpus evidence."))
    report = dict(status="STARTED", syntheticOnly=True)
    try:
        numeric_checks(d)
        evidence_checks(d)
        fixture = fixture_files(d, root / "fixtures")
        records, prepared, labels, index, arms, expected, raw_arms, reports = fixture
        binding_checks(d, root / "fixtures", records, prepared, arms, raw_arms, reports)
        report.update(cli_checks(d, root, prepared, arms, labels, index, expected))
        assert "torch" not in sys.modules and "transformers" not in sys.modules
        report.update(status="PASS", modelImports=False, numericalAndBindingChecks=True)
    except Exception as error:
        report.update(status="FAIL", errorType=type(error).__name__, error=str(error)[:500])
    d.write_json(root, "check.json", report)
    print(d.canonical(report))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
