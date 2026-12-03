"""Frozen prefix-supervision registration and byte-only L0 evidence reader."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

import memory_mechanism_tasks as original

NAMESPACE = "MEMORY_PREFIX_SUPERVISION_V1"
ARMS = ("FINAL_WEIGHT", "PREFIX_CONTENT")
NEW_SOURCES = ("memory_prefix_tasks.py", "memory_prefix_reference.py",
               "test_memory_prefix_reference.py", "MEMORY-PREFIX-PROTOCOL.md")
canonical, digest = original.canonical, original.digest
BASELINE = {
    "manifestDigest": "e2027172138fc1908a2a33aab0753124594f0c34f7d228a8af49164b8f77005d",
    "dataDigest": "aa2e49633a7fe3083c621a4d454b0ad2b387bcb3af71d9fe7c67abc0f4fcbde2",
    "initialStateDigest": "00705f64ba9ebacca00c36df1d4ff5fc550471c38bc6f8bee937a149e0308aa1",
    "files": {
        "input.json": "5e153513b7c7886b6ad0f57e35067931a4b2426836513441ae6d7923a4e5126d",
        "matrix/initial-state.json": "f03835c39d58bef7073b0e57cee7aedd817e23ffb01576a04aa1b3beae106f2c",
        "matrix/result.json": "7c3929c505df2c6fec0e880489ea7fddbd4d141e706f9274f557656a29d3b5c9",
        "matrix/learned_gate/shortcut/C0.json": "839f9a613d5afa819150ad60446e22c386129d4ef8b04f30ada7b881ce3be1ce",
        "matrix/learned_gate/shortcut/evaluation.json": "17c9aa748f52afea4cb99eeacf535634964805ed4ec7a8b122a6b559f68682c1",
        "matrix/learned_gate/shortcut/observations.json": "c5c11a62ab50de05b1f4218fe4f9578b7c349cde3dface24bf5d2105ebb8d623",
        "matrix/learned_gate/crossed/C0.json": "abc81e2efc81f30424b1e3f72ca67cdb89b1fcab04b1df65e9908e42850a3b79",
        "matrix/learned_gate/crossed/evaluation.json": "67d2c54ad8f0eae6b713d384e0c2efc7720d1963fefa5b6968f03a803fff79e6",
        "matrix/learned_gate/crossed/observations.json": "b82e191130f0a0e069c361b6b9e4cedae0eb2294ce70c64a506c3805628c53fd",
    },
    "sourceHashes": {
        "kl_anchor_reference.py": "a307c7aae64ed0b97216ac64d328dd5d005f7a1912be663d6496a24fad1fed70",
        "test_kl_anchor_reference.py": "8e63235724dac13a5aee3a6935d1a7a2c5588d529a9e18731044fee3b8394c22",
        "PROTOCOL.md": "085476fc0a37fa5ed99b4d47868460dbd4ccf24e879ea3ff0a2a524b38aa3704",
        "two_cycle_tasks.py": "2fcbd5bde440053814fa665a2ba4a7e48c63403b353c3f023ad3519faf6d0ef3",
        "two_cycle_reference.py": "6c6ba8dde96590e06af5b0c97cb4da4fa4a4611a85d6abb380071969093e8a30",
        "test_two_cycle_reference.py": "c1451128f9250edb06f9da656445fac309ce95314afad880c981bdd9f0c91480",
        "TWO-CYCLE-PROTOCOL.md": "ee93c21a662284016f91611995091e38837f862ab46b0161f7137a15c6001578",
        "memory_mechanism_tasks.py": "58ccf087400863b13a4bcbc539c6047da0bbf7560a7ecf9e06bc788a2065df75",
        "memory_mechanism_reference.py": "d7728c6606d079844ee25f262739be66fca6fcfb356df23db0f84c25f38d4dac",
        "test_memory_mechanism_reference.py": "59e4a40181f64f70dba0084bd0985ef9884d0eb65d97737a5c4086da54ef0f3f",
        "MEMORY-MECHANISM-PROTOCOL.md": "1e78b4b4ae1a066434ac2a32d1193930ea5aca3126e085dfb6a0582535cb83f1",
    },
}
PLAN = {**original.PLAN, "modelKind": "learned_gate", "auxiliaryWeight": .5,
        "newCells": 4, "newUpdates": 2048,
        "additionalLossTerms": {"FINAL_WEIGHT": 4096, "PREFIX_CONTENT": 12288}}


def original_manifest():
    value = original.make_manifest()
    if (value["manifestDigest"] != BASELINE["manifestDigest"]
            or value["dataDigest"] != BASELINE["dataDigest"]
            or value["sources"] != BASELINE["sourceHashes"]):
        raise ValueError("Immutable baseline source/data registration differs")
    return value


def cell_order():
    return [(arm, support) for arm in ARMS for support in original.SUPPORTS]


def exposure_counts(arm, support, updates=512):
    if arm not in ARMS or support not in original.SUPPORTS or not 0 <= updates <= PLAN["steps"]:
        raise ValueError("Invalid new-cell exposure request")
    batches = original.build_data()["fit"][support]["batches"]
    rows = [r for step in range(updates) for r in batches[step % 4]]
    response = sum(len(r["completionIds"]) for r in rows)
    extra = sum(1 if arm == "FINAL_WEIGHT" else r["delay"] + 1 for r in rows)
    return dict(responseExposures=response, inputPositions=sum(len(r["prefixIds"]) + 1 for r in rows),
                additionalLossTerms=extra, totalLossTerms=response + extra)


def make_manifest():
    prior = original_manifest()
    root = Path(__file__).resolve().parent
    sources = {**prior["sources"], **{name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                                     for name in NEW_SOURCES}}
    value = dict(namespace=NAMESPACE, version=1, syntheticOnly=True,
                 plan=json.loads(canonical(PLAN)), baseline=json.loads(canonical(BASELINE)),
                 data=prior["data"], dataDigest=prior["dataDigest"],
                 scheduleDigests=prior["scheduleDigests"], cellOrder=cell_order(), sources=sources)
    return {**value, "manifestDigest": digest(value)}


def validate_manifest(value):
    if canonical(value) != canonical(make_manifest()):
        raise ValueError("Source, baseline, data or plan differs from MEMORY_PREFIX_SUPERVISION_V1")


def read_pinned_json(root, relative, expected_hash):
    path = PurePosixPath(relative)
    if path.is_absolute() or ".." in path.parts or ":" in relative or "\\" in relative:
        raise ValueError("Baseline artifacts must be relative children")
    raw = (Path(root) / Path(*path.parts)).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError("Baseline artifact hash differs: " + relative)
    return json.loads(raw)


def load_baseline(root):
    """Byte/hash/JSON only; never imports or instantiates a trained model."""
    prior = original_manifest()
    documents = {name: read_pinned_json(root, name, sha) for name, sha in BASELINE["files"].items()}
    if canonical(documents["input.json"]) != canonical(prior):
        raise ValueError("Baseline input does not equal its frozen registration")
    initial, result = documents["matrix/initial-state.json"], documents["matrix/result.json"]
    expected_initial, expected_manifest = BASELINE["initialStateDigest"], BASELINE["manifestDigest"]
    if (initial["initialStateDigest"] != expected_initial or digest(initial["model"]) != expected_initial
            or initial["manifestDigest"] != expected_manifest):
        raise ValueError("Baseline initial model-state binding differs")
    if (result["namespace"] != original.NAMESPACE or result["manifestDigest"] != expected_manifest
            or result["status"] != "COMPLETED"):
        raise ValueError("Baseline result is not the frozen completed result")
    cells = {}
    for support in original.SUPPORTS:
        stem = f"matrix/learned_gate/{support}/"
        saved, evaluation, observations = (documents[stem + name] for name in
                                           ("C0.json", "evaluation.json", "observations.json"))
        cell = result["cells"]["learned_gate/" + support]
        if (saved["namespace"] != original.NAMESPACE or saved["kind"] != "learned_gate"
                or saved["cursor"] != 512 or saved["manifestDigest"] != expected_manifest
                or saved["initialStateDigest"] != expected_initial or cell["status"] != "COMPLETED"
                or cell["updates"] != 512 or cell["initialStateDigest"] != expected_initial
                or cell["checkpointDigest"] != digest(saved) or observations["status"] != "COMPLETED"):
            raise ValueError("Baseline learned_gate artifact binding differs: " + support)
        gate = "ESTABLISHED" if original.old_skill_gate(evaluation["fit"], evaluation["development"]) else "OLD_SKILL_NOT_ESTABLISHED"
        if evaluation["oldSkillGate"] != gate or cell["oldSkillGate"] != gate:
            raise ValueError("Baseline quality evidence disagrees")
        cells[support] = dict(status="REUSED_FROZEN_EVIDENCE", zeroNewUpdates=0, zeroNewInference=0,
                              sourceCell=cell, checkpointArtifact=stem + "C0.json",
                              evaluation=evaluation, observations=observations)
    return dict(status="REUSED_FROZEN_EVIDENCE", zeroNewUpdates=0, zeroNewInference=0,
                manifestDigest=expected_manifest, initialStateDigest=expected_initial,
                files=BASELINE["files"], resultArtifact="matrix/result.json", cells=cells, initial=initial)


def paired_scores(reference, candidate):
    left = {r["sampleId"]: r for r in reference["rows"]}
    right = {r["sampleId"]: r for r in candidate["rows"]}
    if (len(left) != reference["count"] or len(right) != candidate["count"] or set(left) != set(right)):
        raise ValueError("Paired evaluation rows differ")
    rows = []
    for key, before in left.items():
        after = right[key]
        if any(before[k] != after[k] for k in ("familyId", "x", "y", "delay")):
            raise ValueError("Paired evaluation family/context differs")
        rows.append(dict(sampleId=key, familyId=before["familyId"],
                         referencePrediction=before["prediction"], candidatePrediction=after["prediction"],
                         **{field: dict(reference=before[field], candidate=after[field])
                            for field in ("answerCorrect", "sequenceCorrect")}))
    metrics = {}
    for field in ("answerCorrect", "sequenceCorrect"):
        metrics[field] = dict(reference=reference[field], candidate=candidate[field],
            gained=[r["sampleId"] for r in rows if not r[field]["reference"] and r[field]["candidate"]],
            lost=[r["sampleId"] for r in rows if r[field]["reference"] and not r[field]["candidate"]],
            gainedCount=sum(not r[field]["reference"] and r[field]["candidate"] for r in rows),
            lostCount=sum(r[field]["reference"] and not r[field]["candidate"] for r in rows),
            bothCorrect=sum(r[field]["reference"] and r[field]["candidate"] for r in rows),
            bothWrong=sum(not r[field]["reference"] and not r[field]["candidate"] for r in rows))
    return dict(count=len(rows), metrics=metrics, rows=rows)


def paired_comparison(reference, candidate):
    if reference is None or candidate is None:
        return dict(status="UNAVAILABLE", reason="A registered evaluation is absent")
    if set(reference["development"]) != {"1", "3"} or set(candidate["development"]) != {"1", "3"}:
        raise ValueError("Comparison requires both registered gate delays")
    return dict(status="RECORDED_NO_WINNER_THRESHOLD", fit=paired_scores(reference["fit"], candidate["fit"]),
                development={d: paired_scores(reference["development"][d], candidate["development"][d])
                             for d in ("1", "3")},
                oldSkillGate=dict(reference=reference["oldSkillGate"], candidate=candidate["oldSkillGate"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    manifest = make_manifest()
    with Path(args.output).open("xb") as stream:
        stream.write(canonical(manifest))
    print(canonical(dict(status="FROZEN", manifestDigest=manifest["manifestDigest"],
                         dataDigest=manifest["dataDigest"])).decode())
