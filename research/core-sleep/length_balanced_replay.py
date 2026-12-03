"""Fixed-row loss weighting, consumed by the real TinyCausal reference worker.

No source selection, model ownership, training lifecycle or permission is added.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math

import torch

from kl_anchor_reference import completion_logits


ARMS = ("A", "B", "C")
LANGUAGES = ("zh", "en", "ja")
LENGTHS = (4, 8, 16)
KINDS = ("NEW", "REPLAY")
BETA = .15
EOS = 15
ROW_KEYS = {"sampleId", "family", "split", "kind", "language", "bucket", "prefixIds",
            "completionIds", "responseMask", "ceMask", "klMask"}


def require(value, code):
    if not value:
        raise ValueError(code)


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False,
                      separators=(",", ":")).encode("ascii")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def validate_rows(rows):
    require(type(rows) in (list, tuple) and 0 < len(rows) <= 128, "ROWS")
    seen = set()
    for row in rows:
        require(type(row) is dict and set(row) == ROW_KEYS, "ROW_KEYS")
        for key in ("sampleId", "family"):
            require(type(row[key]) is str and 0 < len(row[key]) <= 128, "ROW_ID")
        require(row["sampleId"] not in seen, "DUPLICATE_ROW")
        seen.add(row["sampleId"])
        require(row["kind"] in KINDS and row["language"] in LANGUAGES
                and row["split"] in ("train", "dev") and type(row["bucket"]) is int
                and row["bucket"] in LENGTHS, "ROW_STRATUM")
        for key in ("prefixIds", "completionIds"):
            require(type(row[key]) is list and 0 < len(row[key]) <= 256
                    and all(type(x) is int and 0 <= x < 16 for x in row[key]), "TOKEN_IDS")
        require(EOS not in row["prefixIds"], "PREFIX_EOS")
        n = len(row["completionIds"])
        for key in ("responseMask", "ceMask", "klMask"):
            require(type(row[key]) is list and len(row[key]) == n
                    and all(type(x) is int and x in (0, 1) for x in row[key]), "MASK")
        response = row["responseMask"]
        length = sum(response)
        require(length == row["bucket"] and response == [1] * length + [0] * (n - length), "RESPONSE_LENGTH")
        active = row["completionIds"][:length]
        require(active[-1] == EOS and EOS not in active[:-1], "RESPONSE_EOS")
        require(all(c <= r and k <= r for r, c, k in zip(response, row["ceMask"], row["klMask"])), "MASK_SUBSET")
        require(row["kind"] == "NEW" or sum(row["ceMask"]) == 0, "REPLAY_CE")


def cell(row):
    return (row["kind"], row["language"], row["bucket"])


@dataclass(frozen=True)
class LossPlan:
    arm: str
    rows: tuple
    rows_digest: str
    ce_weights: tuple
    kl_weights: tuple


def make_plan(rows, arm):
    require(arm in ARMS, "ARM")
    # Capture data before the caller's tensors/models are invoked.
    captured = tuple(json.loads(canonical(rows)))
    validate_rows(captured)
    counts = {name: [sum(row[name]) for row in captured]
              for name in ("responseMask", "ceMask", "klMask")}
    require(sum(counts["ceMask"]) > 0 and sum(counts["klMask"]) > 0, "EMPTY_LOSS")
    weights = []
    for mask in ("ceMask", "klMask"):
        active = counts[mask]
        if arm in ("A", "B"):
            denominator = sum(counts["responseMask"] if arm == "A" else active)
            weights.append(tuple(1. / denominator if n else 0. for n in active))
            continue
        expected = {(kind, language, length) for kind in (("NEW",) if mask == "ceMask" else KINDS)
                    for language in LANGUAGES for length in LENGTHS}
        populations = Counter(cell(row) for row, n in zip(captured, active) if n)
        require(set(populations) == expected, "MISSING_STRATUM")
        pi = 1. / len(expected)
        weights.append(tuple(pi / (populations[cell(row)] * n) if n else 0.
                             for row, n in zip(captured, active)))
    return LossPlan(arm, captured, digest(captured), weights[0], weights[1])


def candidate_to_teacher_kl(candidate_logits, teacher_logits):
    require(candidate_logits.shape == teacher_logits.shape and candidate_logits.ndim == 2
            and bool(torch.isfinite(candidate_logits).all()) and bool(torch.isfinite(teacher_logits).all()), "KL_LOGITS")
    logq = torch.log_softmax(candidate_logits, -1)
    logp = torch.log_softmax(teacher_logits.detach(), -1)
    # Both q and logq retain candidate gradients. Old forward_kl detaches arg 1.
    return (logq.exp() * (logq - logp)).sum(-1)


def objective(student, teacher, plan, check=None):
    require(isinstance(plan, LossPlan) and digest(plan.rows) == plan.rows_digest, "PLAN_ROWS_CHANGED")
    ce_terms, kl_terms = [], []
    for row, cw, kw in zip(plan.rows, plan.ce_weights, plan.kl_weights):
        if check is not None:
            check()
        q = completion_logits(student, row["prefixIds"], row["completionIds"])
        with torch.no_grad():
            p = completion_logits(teacher, row["prefixIds"], row["completionIds"], False)
        require(bool(torch.isfinite(q).all()), "NONFINITE_FORWARD")
        targets = torch.tensor(row["completionIds"], dtype=torch.long, device=q.device)
        ce = -torch.log_softmax(q, -1).gather(1, targets[:, None]).squeeze(1)
        kl = candidate_to_teacher_kl(q, p)
        ce_active = torch.tensor(row["ceMask"], dtype=torch.bool, device=q.device)
        kl_active = torch.tensor(row["klMask"], dtype=torch.bool, device=q.device)
        # Select active positions before reduction, so tail padding cannot even
        # change the floating-point reduction order of the supervised terms.
        ce_terms.append(ce[ce_active].sum() * cw)
        kl_terms.append(kl[kl_active].sum() * kw)
    ce_total, kl_total = torch.stack(ce_terms).sum(), torch.stack(kl_terms).sum()
    loss = ce_total + BETA * kl_total
    require(bool(torch.isfinite(loss)), "NONFINITE_LOSS")
    return loss, {"ce": float(ce_total.detach()), "kl": float(kl_total.detach()),
                  "loss": float(loss.detach()), "direction": "CANDIDATE_TO_FIXED_CYCLE",
                  "weightMass": {"ce": math.fsum(w * sum(r["ceMask"]) for w, r in zip(plan.ce_weights, plan.rows)),
                                 "kl": math.fsum(w * sum(r["klMask"]) for w, r in zip(plan.kl_weights, plan.rows))}}


def make_rows(split):
    require(split in ("train", "dev"), "SPLIT")
    rows = []
    for role, kind in enumerate(KINDS):
        for lang, language in enumerate(LANGUAGES):
            for bucket, length in enumerate(LENGTHS):
                for variant in range(1 if split == "train" else 2):
                    family_code = 5 + bucket if split == "train" else 8 + 3 * variant + bucket
                    rule = "ascending" if split == "train" else ("descending" if variant == 0 else "interleaved")
                    family = f"{rule}:{kind}:{language}:{length}"
                    body = []
                    for j in range(length - 1):
                        offset = j if rule == "ascending" else (-j if rule == "descending" else j // 2 + 3 * (j % 2))
                        body.append(6 + (lang + role + bucket + offset) % 6)
                    rows.append({"sampleId": family, "family": family, "split": split,
                                 "kind": kind, "language": language, "bucket": length,
                                 "prefixIds": [lang, 3 + role, family_code], "completionIds": body + [EOS],
                                 "responseMask": [1] * length, "ceMask": [int(kind == "NEW")] * length,
                                 "klMask": [1] * length})
    validate_rows(rows)
    return rows


def usage(rows):
    validate_rows(rows)
    attended = sum(len(r["prefixIds"]) + len(r["completionIds"]) for r in rows)
    old = sum(len(r["prefixIds"]) + len(r["completionIds"]) for r in rows if r["kind"] == "REPLAY")
    return {"rows": len(rows), "attendedTokens": attended, "oldAttendedTokens": old,
            "newAttendedTokens": attended - old, "oldAttendedFraction": old / attended,
            "responseTokens": sum(sum(r["responseMask"]) for r in rows),
            "ceTokens": sum(sum(r["ceMask"]) for r in rows),
            "klTokens": sum(sum(r["klMask"]) for r in rows),
            "forwardPositionsPerModel": attended - len(rows)}
