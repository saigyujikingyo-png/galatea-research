"""Apply a control layer to the frozen corpus v1 text layer: each line gets the teacher reference of its anchor.

The text layer stays as it is (fish_control = text, no tags). The output adds one field per line, teacher_ref, taken
from the control map's anchor_to_reference; nothing else changes and the line order is kept. A manifest records the
input, map and script hashes, the per-reference counts and the output hash. Check the result with
check_seed.py --controls refs --control-map <map>.

usage: python apply_control.py --corpus corpus-v1.jsonl --expect-sha256 HEX --control-map control-c1.json --out DIR
"""
import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_lf(p):
    """Source hash with LF line ends, equal to the git blob content on a core.autocrlf=true checkout."""
    return sha_bytes(Path(p).read_bytes().replace(b"\r\n", b"\n"))


def apply(records, cmap):
    a2r, refs = cmap["anchor_to_reference"], cmap["references"]
    bad = sorted({r for r in a2r.values() if r not in refs})
    if bad:
        raise ValueError(f"control map names unknown references: {bad}")
    out = []
    for rec in records:
        anchor = rec.get("anchor")
        if anchor not in a2r:
            raise ValueError(f"{rec.get('id')}: anchor {anchor!r} has no reference in the control map")
        if rec.get("fish_control") != rec.get("text"):
            raise ValueError(f"{rec.get('id')}: fish_control differs from text; the control layer needs the bare text layer")
        if "teacher_ref" in rec:
            raise ValueError(f"{rec.get('id')}: already has teacher_ref")
        out.append({**rec, "teacher_ref": a2r[anchor]})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("--corpus", "--expect-sha256", "--control-map", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args(argv)
    raw = Path(a.corpus).read_bytes()
    if sha_bytes(raw) != a.expect_sha256:
        raise SystemExit(f"corpus sha256 {sha_bytes(raw)} differs from the expected {a.expect_sha256}")
    cmap_bytes = Path(a.control_map).read_bytes()
    cmap = json.loads(cmap_bytes)
    records = [json.loads(l) for l in raw.decode("utf-8").splitlines() if l.strip()]
    rows = apply(records, cmap)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = Path(a.corpus).stem + f".ctl-{cmap['id']}.jsonl"
    if (out / name).exists():
        raise SystemExit(f"{out / name} exists; never overwritten")
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    (out / name).write_bytes(body)
    per_ref = collections.Counter(r["teacher_ref"] for r in rows)
    per_anchor_ref = collections.Counter(f"{r['anchor']}->{r['teacher_ref']}" for r in rows)
    manifest = {"schema": "galatea.voice-distill.corpus-control/1", "control_id": cmap["id"],
                "inputs": {"corpus": Path(a.corpus).name, "corpus_sha256": sha_bytes(raw),
                           "control_map": Path(a.control_map).name, "control_map_sha256_lf": sha_lf(a.control_map),
                           "script_sha256_lf": sha_lf(__file__)},
                "lines": len(rows), "per_reference": dict(sorted(per_ref.items())),
                "per_anchor_reference": dict(sorted(per_anchor_ref.items())),
                "output": name, "output_sha256": sha_bytes(body)}
    (out / (Path(name).stem + ".manifest.json")).write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
