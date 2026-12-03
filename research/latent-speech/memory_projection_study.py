"""Score a frozen association key against original synthetic source references on CPU."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from memory_projection import BANK_SHA256, WIDTH, digest, frozen_rows, load_projection, memory_key


SOURCE_SHA256 = "33d88ad3b62dc28d073347eb3ee648c85ffbddb49b2c451d6aca07a09bd3a227"
PRIMARY = {3: 6, 6: 3, 4: 7, 7: 4}
# The two existing same-anchor cycles in memory_geometry.py.
ALL_WORDINGS = {0: 2, 2: 3, 3: 5, 5: 6, 6: 0, 1: 4, 4: 7, 7: 1}
HELD = (6, 7, 8, 9)
MODES = ("same_foil_wording", "balanced_foil_wording", "missing_positive")
ARMS = ("raw", "projected", "shuffled", "lexical")


def queries():
    cases = []
    for split, partners in (("joint_holdout", PRIMARY), ("all_eight_descriptive", ALL_WORDINGS)):
        for family in HELD:
            for pattern, partner in sorted(partners.items()):
                q = family * 8 + pattern
                for mode in (MODES if split == "joint_holdout" else MODES[:2]):
                    pool = [other * 8 + (partner if other == family or mode == "balanced_foil_wording" else pattern)
                            for other in HELD if other != family or mode != "missing_positive"]
                    shift = q % len(pool)
                    pool = pool[shift:] + pool[:shift]
                    positive = family * 8 + partner if mode != "missing_positive" else None
                    if q in pool or len(set(pool)) != len(pool):
                        raise ValueError("self-match or duplicate document")
                    cases.append((split, mode, q, pool, positive))
    return cases


def exact_ref(rows, ordinal):
    text_hash = hashlib.sha256(rows[ordinal]["heard"].encode("utf8")).hexdigest()
    return {"bank": BANK_SHA256, "ordinal": ordinal, "text_sha256": text_hash}


def resolve_source(rows, ref, eligible):
    if not isinstance(ref, dict) or ref.get("bank") != BANK_SHA256:
        return None
    n = ref.get("ordinal")
    if type(n) is not int or not 0 <= n < len(rows) or n not in eligible:
        return None
    return rows[n]["heard"] if ref == exact_ref(rows, n) else None


def choose(scores, pool, lexical=False):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (len(pool),) or not np.isfinite(scores).all():
        raise ValueError("invalid score row")
    best, runner = np.sort(scores)[-2:][::-1]
    tie = best - runner <= 1e-9
    winner = None if tie or (lexical and best <= 0) else pool[int(np.argmax(scores))]
    eligible = winner is not None and (lexical or (best >= .70 and best - runner >= .10))
    return {"winner": winner, "accepted": winner if eligible else None, "tie": bool(tie),
            "top": float(best), "gap": float(best - runner)}


def score(bank, artifact):
    source_file = Path(__file__).with_name("samples.py")
    canonical = source_file.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(canonical).hexdigest() != SOURCE_SHA256:
        raise ValueError("synthetic source text recipe changed")
    rows, hidden = frozen_rows(bank)
    projections = {name: load_projection(artifact, name) for name in ("projected", "shuffled")}
    matrices = {}
    for name in ARMS[:3]:
        projected = [memory_key(row, projections.get(name)) for row in hidden]
        if any(key is None for key in projected):
            raise ValueError("an original source row has no usable key")
        matrices[name] = np.stack(projected)

    cases = queries()
    text_queries = [{"query": rows[q]["heard"], "documents": [rows[i]["heard"] for i in pool]}
                    for _, _, q, pool, _ in cases]
    lexical_source = Path(__file__).with_name("memory_projection_lexical.mjs")
    lexical = json.loads(subprocess.run(["node", str(lexical_source)], input=json.dumps(text_queries),
                                        text=True, encoding="utf8", stdout=subprocess.PIPE, check=True).stdout)
    if len(lexical["scores"]) != len(cases):
        raise ValueError("missing comparator result")

    def bucket():
        return dict(n=0, correct_top1=0, ties=0, accepted_correct=0, accepted_wrong=0,
                    rejected=0, exact_bindings=0)

    counts = defaultdict(bucket)
    audit = []
    for i, (split, mode, q, pool, positive) in enumerate(cases):
        fused = {name: matrix[pool] @ matrix[q] for name, matrix in matrices.items()}
        fused["lexical"] = lexical["scores"][i]
        read = {}
        for arm, values in fused.items():
            selected = choose(values, pool, arm == "lexical")
            agg = counts[(split, mode, arm)]
            agg["n"] += 1
            agg["ties"] += int(selected["tie"])
            agg["correct_top1"] += int(positive is not None and selected["winner"] == positive)
            accepted = selected["accepted"]
            if accepted is None:
                agg["rejected"] += 1
            else:
                ref = exact_ref(rows, accepted)
                if resolve_source(rows, ref, set(pool)) != rows[accepted]["heard"]:
                    raise ValueError("ranked source binding did not resolve")
                agg["exact_bindings"] += 1
                agg["accepted_correct" if accepted == positive else "accepted_wrong"] += 1
                selected["accepted_ref"] = ref
            read[arm] = selected
        audit.append(dict(split=split, mode=mode, query=q, options=pool, positive=positive, decisions=read))

    n = HELD[0] * 8 + 3
    ref = exact_ref(rows, n)
    checks = {
        "intact": resolve_source(rows, ref, {n}) == rows[n]["heard"],
        "fabricated_identity": resolve_source(rows, {**ref, "ordinal": 9999}, {n}) is None,
        "stale_digest": resolve_source(rows, {**ref, "text_sha256": "0"*64}, {n}) is None,
        "withdrawn": resolve_source(rows, ref, set()) is None,
        "missing_binding": resolve_source(rows, None, {n}) is None,
        "missing_vector": all(memory_key(None, p) is None and memory_key(np.zeros(WIDTH), p) is None
                              for p in (None, *projections.values())),
    }
    rows_out = {}
    for (split, mode, arm), values in counts.items():
        rows_out.setdefault(split, {}).setdefault(mode, {})[arm] = values
    primary = rows_out["joint_holdout"]
    hard, balanced, missing = (primary[mode] for mode in MODES)
    ranked = (hard["projected"]["correct_top1"] > max(4, hard["raw"]["correct_top1"], hard["shuffled"]["correct_top1"])
              and balanced["projected"]["correct_top1"] >= balanced["raw"]["correct_top1"]
              and balanced["projected"]["correct_top1"] > 4)
    reliable = (all(a["projected"]["correct_top1"] >= 12 and a["projected"]["accepted_correct"] >= 8
                    for a in (hard, balanced)) and missing["projected"]["accepted_wrong"] <= 1
                and all(checks.values()))
    return {"bank_sha256": BANK_SHA256, "samples_source_sha256": SOURCE_SHA256, "projection_sha256": digest(artifact),
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "node": lexical["node"], "icu": lexical["icu"]},
            "gates": {"ranking_improvement": bool(ranked), "reliability": bool(reliable)},
            "source_checks": checks, "counts": rows_out, "records": audit}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bank", type=Path)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = score(args.bank, args.artifact)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps({"gates": result["gates"], "primary": result["counts"]["joint_holdout"]}))