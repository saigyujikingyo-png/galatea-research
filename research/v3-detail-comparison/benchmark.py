"""Finite quality or scheduled-load entry. Control/identity/voice use existing helpers."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import time
from detail import Backend, read_crop


def normalized(text):
    return " ".join(text.casefold().split())


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        nxt = [i]
        for j, cb in enumerate(b, 1):
            nxt.append(min(nxt[-1] + 1, row[j] + 1, row[j-1] + (ca != cb)))
        row = nxt
    return row[-1]


def score(result, gold):
    # Failed, partial and late outputs do not gain a successful answer score.
    if result["status"] != "complete":
        return {"eligible": False, "reason": result["status"]}
    text = normalized(result["text"])
    out = {"eligible": True}
    if "text" in gold:
        expected = normalized(gold["text"])
        actual = "" if text == "none" else text
        out.update(ocr_exact=actual == expected, ocr_edits=edit_distance(actual, expected),
                   ocr_characters=len(expected))
    if "aliases" in gold:
        out["target_mentioned"] = any(re.search(r"(?<!\w)" + re.escape(normalized(a)) + r"(?!\w)", text)
                                      for a in gold["aliases"])
    if "attribute_aliases" in gold:
        out["attribute_mentioned"] = any(re.search(r"(?<!\w)" + re.escape(normalized(a)) + r"(?!\w)", text)
                                         for a in gold["attribute_aliases"])
    if "forbidden" in gold:
        out["forbidden_mentions"] = [a for a in gold["forbidden"]
            if re.search(r"(?<!\w)" + re.escape(normalized(a)) + r"(?!\w)", text)]
    return out


def validate_rows(rows):
    if len(rows) != 24 or len({r["id"] for r in rows}) != 24:
        raise ValueError("exactly 24 distinct frozen task pairs required")
    if sorted(r["group"] for r in rows) != sorted(["object"]*8 + ["ocr"]*8 + ["negative"]*8):
        raise ValueError("frozen three groups")
    if any(r["task"] not in ("describe", "ocr") for r in rows):
        raise ValueError("task")


def run_quality(backend, rows, root, emit):
    for row in rows:
        crop = read_crop(root, row)
        result = backend.infer(crop, row["task"])
        result.update(id=row["id"], group=row["group"], score=score(result, row["gold"]))
        emit(result)
        # A slow request does not create a replacement attempt; remaining cases
        # are separate frozen inputs. Exceptions stop the process at its owner.


def run_load(backend, rows, root, emit, *, start, duration=60.0, hz=2.0,
             clock=time.perf_counter, sleep=time.sleep):
    if duration != 60.0 or hz != 2.0:
        raise ValueError("frozen load duration/cap")
    crops = [(row, read_crop(root, row)) for row in rows]
    i, completed, missed = 0, 0, 0
    end = start + duration
    while i < 120:
        due = start + i / hz
        now = clock()
        if now < due:
            sleep(due-now)
            now = clock()
        if now >= end:
            missed += 120-i
            break
        slot = min(119, max(i, int(math.floor((now-start)*hz))))
        missed += slot-i
        i = slot
        due = start + i / hz
        row, crop = crops[i % len(crops)]
        remaining = end-clock()
        if remaining <= 0:
            missed += 120-i
            break
        result = backend.infer(crop, row["task"], timeout=min(5.0, remaining))
        result.update(id=row["id"], slot=i, due_s=due, start_s=now)
        emit(result)
        completed += 1
        i += 1
    return {"attempted": completed, "missed": missed, "scheduled": 120,
            "requested_hz": hz, "elapsed_s": clock()-start}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=("florence", "smol"), required=True)
    p.add_argument("--snapshot", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--dataset-sha256", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--phase", choices=("quality", "load"), default="quality")
    p.add_argument("--start-at", type=float)
    args = p.parse_args()
    manifest = Path(args.dataset)
    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.dataset_sha256:
        raise ValueError("dataset manifest changed")
    rows = json.loads(raw)["cases"]
    validate_rows(rows)
    output = Path(args.output)
    # Refuse overwriting an earlier run; the owner gives each phase a new path.
    with output.open("x", encoding="utf8") as f:
        def emit(row):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
        backend = Backend(args.model, args.snapshot, report=emit)
        emit({"kind": "loaded", "seconds": backend.load_seconds, "loading_info": backend.loading_info, "parameters": backend.parameters})
        if args.phase == "quality":
            run_quality(backend, rows, manifest.parent, emit)
        else:
            if args.start_at is None:
                raise ValueError("coordinated monotonic start required")
            emit({"kind": "load_summary", **run_load(backend, rows, manifest.parent, emit, start=args.start_at)})


if __name__ == "__main__":
    main()
