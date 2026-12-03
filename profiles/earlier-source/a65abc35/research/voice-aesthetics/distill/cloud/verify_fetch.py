"""Check a fetched run folder against its SHA256SUMS (stdlib only).

Every listed file must be present and match, except the files of the checkpoint folders that fetch-results.sh leaves
on the machine on purpose (all but the last --keep-epochs epochs) and the files under a --skip-prefix (folders a
key-files fetch leaves behind, such as render/audio). A missing file anywhere else is a failure, so a truncated
transfer cannot pass. Prints one JSON line; exit 0 only when nothing is missing or different.

usage: python verify_fetch.py RUN_DIR [--keep-epochs 2] [--skip-prefix render/audio ...]
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

LINE = re.compile(r"^([0-9a-f]{64}) [ *](.+)$")
EPOCH = re.compile(r"^\./sft/checkpoint-epoch-(\d+)/")


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check(run_dir, keep_epochs, skip_prefixes=()):
    root = Path(run_dir)
    entries, bad_lines = [], 0
    for raw in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        m = LINE.match(raw)
        if not m:
            bad_lines += 1
            continue
        entries.append((m.group(1), m.group(2)))
    epochs = sorted({int(EPOCH.match(n).group(1)) for _, n in entries if EPOCH.match(n)})
    kept = set(epochs[-keep_epochs:]) if keep_epochs > 0 else set()
    skips = tuple("./" + p.strip("/").lstrip("./") + "/" for p in skip_prefixes)
    res = {"listed": len(entries), "checked": 0, "skipped_old_checkpoints": 0, "skipped_by_prefix": 0, "missing": [], "mismatch": [],
           "unparsed_lines": bad_lines, "epochs_listed": epochs, "epochs_kept": sorted(kept)}
    for digest, name in entries:
        m = EPOCH.match(name)
        if m and int(m.group(1)) not in kept:
            res["skipped_old_checkpoints"] += 1
            continue
        if skips and name.startswith(skips):
            res["skipped_by_prefix"] += 1
            continue
        p = root / name
        if not p.is_file():
            res["missing"].append(name)
            continue
        res["checked"] += 1
        if sha_file(p) != digest:
            res["mismatch"].append(name)
    res["ok"] = not res["missing"] and not res["mismatch"] and not bad_lines and res["checked"] > 0
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description="verify a fetched run against SHA256SUMS")
    ap.add_argument("run_dir")
    ap.add_argument("--keep-epochs", type=int, default=2)
    ap.add_argument("--skip-prefix", action="append", default=[])
    a = ap.parse_args(argv)
    res = check(a.run_dir, a.keep_epochs, a.skip_prefix)
    short = dict(res, missing=res["missing"][:20], mismatch=res["mismatch"][:20])
    print(json.dumps(short, ensure_ascii=False))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
