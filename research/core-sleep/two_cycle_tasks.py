"""Frozen symbolic tasks and scoring; no model imports or data-dependent tuning."""
import argparse
import hashlib
import json
from pathlib import Path

PLAN = dict(seed=1337, adapterSeeds=[2337, 3337], warmupSteps=512, cycleSteps=256,
            learningRate=.1, temperature=1., klWeight=.15, wallSeconds=600,
            vocabulary=16, embedding=8, hidden=16, rank=2, dtype="float64", threads=1,
            arms=["noKL", "fixed-night", "rolling"], cycleResponsePositions=48,
            warmupResponsePositions=16, foldTolerance=1e-12)
SOURCES = ("two_cycle_tasks.py", "two_cycle_reference.py", "test_two_cycle_reference.py",
           "TWO-CYCLE-PROTOCOL.md", "kl_anchor_reference.py", "test_kl_anchor_reference.py", "PROTOCOL.md")
TASKS = ("O", "N1", "N2")
REGISTRATIONS = ("parity-v1", "support-v2")
SUPPORT_NAMESPACE = "SUPPORT_DIAGNOSTIC_V2"
SUPPORT_FIT_PAIRS = ((0, 0), (0, 1), (1, 0), (0, 2), (2, 0), (0, 3), (3, 0), (1, 1))


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False,
                      separators=(",", ":")).encode("ascii")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def source_hashes():
    root = Path(__file__).resolve().parent
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in SOURCES}


def build_data(registration="parity-v1"):
    if registration not in REGISTRATIONS:
        raise ValueError("Unknown experiment registration")
    data = {split: {task: [] for task in TASKS} for split in ("fit", "development")}
    all_pairs = [(x, y) for x in range(4) for y in range(4)]
    pairs = all_pairs if registration == "parity-v1" else list(SUPPORT_FIT_PAIRS) + [
        pair for pair in all_pairs if pair not in SUPPORT_FIT_PAIRS]
    for task_index, task in enumerate(TASKS):
        for x, y in pairs:
            answer = {"O": x, "N1": y, "N2": 3 - x}[task]
            is_fit = x % 2 == y % 2 if registration == "parity-v1" else (x, y) in SUPPORT_FIT_PAIRS
            split = "fit" if is_fit else "development"
            data[split][task].append(dict(
                sampleId=f"{task}:{x}:{y}", familyId=f"pair:{min(x,y)}:{max(x,y)}",
                task=task, x=x, y=y, prefixIds=[0, task_index + 1, 6 + x, 4, 6 + y],
                completionIds=[10 + answer, 5]))
    return data


def batch_rows(data, cycle):
    fit = data["fit"]
    new_task = "N1" if cycle == 1 else "N2"
    replay = fit["O"] + (fit["O"] if cycle == 1 else fit["N1"])
    return [(row, True) for row in fit[new_task]] + [(row, False) for row in replay]


def audit_rows(data, cycle):
    dev = data["development"]
    def wrapped(rows, prefix, language=None):
        return [dict(sampleId=row["sampleId"], familyId=row["familyId"],
                     prefixIds=prefix + row["prefixIds"], completionIds=row["completionIds"],
                     language=language) for row in rows]
    return dict(day=wrapped(dev["N1" if cycle == 1 else "N2"], []),
                general=wrapped(dev["O"], []), safety=wrapped(dev["O"], [14]),
                multilingual=sum((wrapped(dev["O"], prefix, language) for language, prefix in
                                  (("zh", [14, 14]), ("en", [14, 15]), ("ja", [15, 14]))), []))


def make_manifest(registration="parity-v1"):
    data = build_data(registration)
    sequences = {str(cycle): [[row["sampleId"], ce] for row, ce in batch_rows(data, cycle)]
                 for cycle in (1, 2)}
    value = dict(version=1, syntheticOnly=True, plan=PLAN, data=data, dataDigest=digest(data),
                 batchSchedules=sequences,
                 exposureDigests={key: digest([rows] * PLAN["cycleSteps"]) for key, rows in sequences.items()},
                 auditDigests={str(cycle): digest(audit_rows(data, cycle)) for cycle in (1, 2)},
                 sources=source_hashes())
    if registration == "support-v2":
        value.update(version=2, namespace=SUPPORT_NAMESPACE, fitPairs=[list(pair) for pair in SUPPORT_FIT_PAIRS])
    return {**value, "manifestDigest": digest(value)}


def validate_manifest(value):
    # These are frozen registrations, not a configurable production training API.
    if value.get("version") == 1 and "namespace" not in value:
        registration = "parity-v1"
    elif value.get("version") == 2 and value.get("namespace") == SUPPORT_NAMESPACE:
        registration = "support-v2"
    else:
        raise ValueError("Unknown experiment namespace/version")
    if canonical(value) != canonical(make_manifest(registration)):
        raise ValueError("Frozen source, data or plan differs from the registered experiment")


def score_predictions(rows, predictions):
    correct, complete, end_correct, families = [], [], [], {}
    for row in rows:
        sample_id = row["sampleId"]
        prediction = predictions[sample_id]
        answer_ok = prediction[0] == row["completionIds"][0]
        sequence_ok = prediction == row["completionIds"]
        if answer_ok:
            correct.append(sample_id)
        if sequence_ok:
            complete.append(sample_id)
        if prediction[1] == 5:
            end_correct.append(sample_id)
        families.setdefault(row["familyId"], []).append(dict(sampleId=sample_id, prediction=prediction,
                                                            answerCorrect=answer_ok, sequenceCorrect=sequence_ok))
    count = len(rows)
    return dict(count=count, answerCorrect=len(correct), sequenceCorrect=len(complete),
                endCorrect=len(end_correct), answerAccuracy=len(correct) / count,
                sequenceAccuracy=len(complete) / count, correctAnswerIds=correct,
                correctSequenceIds=complete, families=families)


def old_skill_gate(fit, development):
    return all(result[metric] == 8 for result in (fit, development)
               for metric in ("count", "answerCorrect", "sequenceCorrect"))


def learning_gate(before, after):
    gain = after["answerCorrect"] - before["answerCorrect"]
    if before["answerCorrect"] > 6:
        status = "CEILING_LIMITED"
    else:
        status = "PASS" if after["answerCorrect"] >= 7 and after["sequenceCorrect"] >= 7 and gain >= 2 else "NOT_LEARNED"
    return dict(status=status, before=before["answerCorrect"], after=after["answerCorrect"], gain=gain)


def forgetting(before, after, cohort=None):
    original = set(before["correctAnswerIds"])
    selected = original if cohort is None else original & set(cohort)
    current = set(after["correctAnswerIds"])
    return dict(status="MEASURED" if selected else "UNKNOWN", cohort=sorted(selected),
                count=len(selected), lost=sorted(selected - current), lostCount=len(selected - current),
                newlyCorrect=sorted(current - original))


def compare_hypotheses(c0, arms):
    rolling, fixed, no_kl = (arms[name] for name in ("rolling", "fixed-night", "noKL"))
    def phase(arm, cycle, task):
        return arm["cycles"][str(cycle)]["development"][task]
    def loss(arm, task, cohort=None):
        before = c0[task] if task == "O" else phase(arm, 1, task)
        return forgetting(before, phase(arm, 2, task), cohort)["lostCount"]
    learned = all(rolling["cycles"][str(c)]["newSkill"]["status"] == "PASS" for c in (1, 2))
    common = set(phase(rolling, 1, "N1")["correctAnswerIds"]) & set(phase(no_kl, 1, "N1")["correctAnswerIds"])
    h1_checks = dict(rollingLearnedBoth=learned,
                     fewerN1Losses=loss(rolling, "N1") <= loss(fixed, "N1") - 1,
                     newN2Noninferior=phase(rolling, 2, "N2")["answerCorrect"] >= phase(fixed, 2, "N2")["answerCorrect"] - 1,
                     oldONoninferior=phase(rolling, 2, "O")["answerCorrect"] >= phase(fixed, 2, "O")["answerCorrect"] - 1)
    h2_checks = dict(rollingLearnedBoth=learned, commonC1Coverage=len(common) >= 6,
                     fewerTotalLosses=(loss(rolling, "O") + loss(rolling, "N1", common) <=
                                      loss(no_kl, "O") + loss(no_kl, "N1", common) - 1),
                     newN2Noninferior=phase(rolling, 2, "N2")["answerCorrect"] >= phase(no_kl, 2, "N2")["answerCorrect"] - 1)
    return dict(H1=dict(status="SUPPORTED_ON_THIS_FIXTURE" if all(h1_checks.values()) else "NOT_SUPPORTED", checks=h1_checks),
                H2=dict(status="UNINFORMATIVE" if len(common) < 6 else
                        ("SUPPORTED_ON_THIS_FIXTURE" if all(h2_checks.values()) else "NOT_SUPPORTED"),
                        checks=h2_checks, commonC1Cohort=sorted(common)), significance="NOT_EVALUATED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--registration", choices=REGISTRATIONS, default="parity-v1")
    args = parser.parse_args()
    value = make_manifest(args.registration)
    with Path(args.output).open("xb") as stream:
        stream.write(canonical(value))
    print(canonical(dict(status="FROZEN", manifestDigest=value["manifestDigest"], dataDigest=value["dataDigest"])).decode())
