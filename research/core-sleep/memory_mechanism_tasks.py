"""Frozen synthetic memory experiment; stdlib only, no model execution."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

NAMESPACE = "MEMORY_MECHANISM_V1"
KINDS = ("dual_tanh", "fixed_carry", "learned_gate")
SUPPORTS = {"shortcut": (0, 1, 2, 3, 4, 5, 6, 7),
            "crossed": (0, 2, 1, 3, 4, 6, 5, 7)}
FAMILIES = {"gate": ((0, 4), (1, 5), (2, 6), (3, 7)),
            "calibration": ((0, 5), (1, 6), (2, 4), (3, 5), (4, 7)),
            "probe": ((0, 6), (1, 4), (1, 7), (2, 5), (2, 7), (3, 6))}
DONORS = ((4, 7, 1), (5, 7, 2), (0, 3, 6), (1, 2, 7))
PLAN = dict(seed=1337, vocabulary=24, embedding=8, hidden=16,
            registeredParameters=1400, unusedEmbeddingScalars=40,
            steps=512, batch=8, learningRate=.1, ridgeLambda=.001,
            delays=[1, 3], oodDelay=7, responseExposures=8192,
            inputPositions=28672, wallSeconds=600, flushReserveSeconds=5,
            dtype="float64", threads=1, momentum=0, weightDecay=0)
NEW_SOURCES = ("memory_mechanism_tasks.py", "memory_mechanism_reference.py",
               "test_memory_mechanism_reference.py", "MEMORY-MECHANISM-PROTOCOL.md")
OLD_SOURCES = ("kl_anchor_reference.py", "test_kl_anchor_reference.py", "PROTOCOL.md",
               "two_cycle_tasks.py", "two_cycle_reference.py", "test_two_cycle_reference.py",
               "TWO-CYCLE-PROTOCOL.md")


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False,
                      separators=(",", ":")).encode("ascii")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def source_hashes():
    root = Path(__file__).resolve().parent
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in NEW_SOURCES + OLD_SOURCES}


def row(x, y, delay):
    return dict(sampleId=f"pair:{x}:{y}:d{delay}", familyId=f"pair:{min(x,y)}:{max(x,y)}",
                x=x, y=y, delay=delay, prefixIds=[0, 22, 6 + x] + [4] * delay + [6 + y],
                completionIds=[14 + x, 5])


def build_data():
    fit = {}
    for name, cycle in SUPPORTS.items():
        batches = []
        for delay in PLAN["delays"]:
            for direction in (1, -1):
                neighbors = {x: cycle[(i + direction) % len(cycle)] for i, x in enumerate(cycle)}
                batches.append([row(x, neighbors[x], delay) for x in range(8)])
        fit[name] = dict(batches=batches, rows=sum(batches, []))
    result = dict(fit=fit)
    for role, families in FAMILIES.items():
        delays = [1, 3, 7] if role == "probe" else [1, 3]
        result[role] = {str(d): [row(x, y, d) for a, b in families for x, y in ((a, b), (b, a))]
                        for d in delays}
    return result


def cell_order():
    return [(kind, support) for kind in KINDS for support in SUPPORTS]


def make_manifest():
    data = build_data()
    schedules = {support: [[r["sampleId"] for r in batches["batches"][i % 4]]
                          for i in range(PLAN["steps"])] for support, batches in data["fit"].items()}
    value = dict(namespace=NAMESPACE, version=1, syntheticOnly=True,
                 plan=json.loads(canonical(PLAN)), data=data, dataDigest=digest(data),
                 cellOrder=cell_order(), donors=DONORS,
                 scheduleDigests={k: digest(v) for k, v in schedules.items()}, sources=source_hashes())
    return {**value, "manifestDigest": digest(value)}


def validate_manifest(value):
    if canonical(value) != canonical(make_manifest()):
        raise ValueError("Source, data or plan differs from MEMORY_MECHANISM_V1")


def score(rows, predictions):
    records = []
    for item in rows:
        predicted = predictions[item["sampleId"]]
        if len(predicted) != 2:
            raise ValueError("Exactly two free-running predictions required")
        shortcut = 14 + 2 * (item["x"] // 2) + (1 - item["y"] % 2)
        records.append(dict(sampleId=item["sampleId"], familyId=item["familyId"],
                            x=item["x"], y=item["y"], delay=item["delay"], prediction=predicted,
                            answerCorrect=predicted[0] == item["completionIds"][0],
                            sequenceCorrect=predicted == item["completionIds"],
                            shortcutAgreement=predicted[0] == shortcut,
                            firstTokenEnd=predicted[0] == 5))
    return dict(count=len(records), answerCorrect=sum(r["answerCorrect"] for r in records),
                sequenceCorrect=sum(r["sequenceCorrect"] for r in records),
                shortcutAgreement=sum(r["shortcutAgreement"] for r in records),
                firstTokenEnd=sum(r["firstTokenEnd"] for r in records), rows=records)


def old_skill_gate(fit, development):
    return (fit["count"] == fit["answerCorrect"] == fit["sequenceCorrect"] == 32
            and set(development) == {"1", "3"}
            and all(s["count"] == s["answerCorrect"] == s["sequenceCorrect"] == 8
                    for s in development.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    manifest = make_manifest()
    with Path(args.output).open("xb") as stream:
        stream.write(canonical(manifest))
    print(canonical(dict(status="FROZEN", manifestDigest=manifest["manifestDigest"],
                         dataDigest=manifest["dataDigest"])).decode())
