"""Compare the proposed panel with the two registered public source archives."""
import argparse
import hashlib
import json
import unicodedata
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRAIN = "948668c09c4cf91d3b14fbf76ea20a81f61b1e09e4788526a61ae2833948c59f"
ANCHORS = "a8b360a8900caf6bc6d08bc1253a31859f50d383ba5fe8d41e3e56ff0bc98b2f"
BOARD = "89fdf57fb963847d1c19ad6fb05a06c729dd5dc5ec5bceb793e0f7ee7b50e7df"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def norm(s):
    return "".join(c for c in unicodedata.normalize("NFKC", s).casefold() if c.isalnum())


def rows(data):
    return [json.loads(line) for line in data.splitlines()]


def check(train, board):
    for path, expected in ((train, TRAIN), (board, BOARD)):
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError("different exclusion archive")
    with zipfile.ZipFile(train) as z:
        data = z.read("anchors.json")
        if sha(data) != ANCHORS:
            raise ValueError("different training anchor member")
        anchors = json.loads(data)
    members = {}
    with zipfile.ZipFile(board) as z:
        for name in ("events", "probes", "questions"):
            members[name] = z.read(f"device/{name}.jsonl")
    events = [e for r in rows(members["events"]) for e in r["events"]]
    probes, questions = rows(members["probes"]), rows(members["questions"])
    options = [d[k] for r in questions for d in r["displays"] for k in ("A", "B")]
    groups = dict(training_anchors=[r["prompt"] for r in anchors], events=[r["text"] for r in events],
                  probes=[r["text"] for r in probes], questions=[r["text"] for r in questions], options=options)
    prompts = rows((ROOT/"prompts.jsonl").read_bytes())
    public = [norm(r["prompt"]) for r in prompts]
    ids = {r["anchor"] for r in anchors} | {r["qid"] for r in questions} | {r["pid"] for r in probes}
    ids.update(r["id"] for r in events)
    if len(set(public)) != 20 or any(r["qid"] in ids or r["name"] in ids for r in prompts):
        raise ValueError("name or prompt collides")
    comparisons = {}
    for key, texts in groups.items():
        old = list(map(norm, texts))
        overlaps = sum(1 for text in public for other in old
                       if text == other or text in other or (len(other) >= 4 and other in text))
        comparisons[key] = dict(compared=len(old), matches=overlaps)
        if overlaps:
            raise ValueError("overlapping prompt in " + key)
    return dict(panel_size=len(public), panel_source_sha256=sha((ROOT/"prompts.jsonl").read_bytes()),
                archive_sha256={"train":TRAIN,"old_board":BOARD},
                members_sha256={"anchors.json":ANCHORS, **{k+".jsonl":sha(v) for k,v in members.items()}},
                normalized_comparison=comparisons, id_collisions=0,
                normalization="NFKC, casefold, alphanumeric; full match, full prompt in source, or full source (length >= 4) in prompt",
                scope="public input texts, displayed options and identifiers; no result or sealed material accessed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("train", type=Path)
    p.add_argument("board", type=Path)
    a = p.parse_args()
    print(json.dumps(check(a.train, a.board), ensure_ascii=False, sort_keys=True, indent=2))
