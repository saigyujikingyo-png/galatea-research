#!/usr/bin/env python3
"""Build a public archive bundle (for Zenodo) from files already committed on GitHub.

Each source names a commit and the paths to take from it. Files are copied byte for byte
from git, then a redaction pass replaces private network addresses, local user paths and
non-placeholder e-mail addresses in text files. The build stops if anything that looks like
a key or token is found. Outputs: a staging directory, a deterministic zip and its sha256.

Usage:
  python3 build_archive.py --repo <git dir with the source commits> --sources <sources.json> \
      --out <output dir> [--extra name=<dir> ...]

Standard library only. See docs/disclosure/README.md for the workflow.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import zipfile

PRIVATE_IPV4 = re.compile(
    rb"(?<![\d.])(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    rb"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
    rb"|192\.168\.\d{1,3}\.\d{1,3}"
    rb"|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3})(?![\d.])"
)
REDACTIONS = [
    ("private-ipv4", PRIVATE_IPV4, b"<node-ip>"),
    ("windows-user-dir", re.compile(rb"([A-Za-z]:(?:\\\\|\\|/)Users(?:\\\\|\\|/))(?!<user>)[^\\/\s\"'<>|]+"), rb"\1<user>"),
    ("mac-user-dir", re.compile(rb"(?<![\w.])(/Users/)(?!<user>|Shared\b)[A-Za-z0-9._-]+"), rb"\1<user>"),
    ("linux-home-dir", re.compile(rb"(?<![\w.$])/home/(?!user\b)[A-Za-z0-9._-]+"), rb"$HOME"),
    ("email", re.compile(rb"(?<![\w.+-])[A-Za-z0-9._%+-]+@(?!example\.|anthropic\.com|openai\.com|users\.noreply\.github\.com|noreply\.github\.com)[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![\w-])"), rb"<email>"),
]
# Anything matching these stops the build: it must be fixed at the source, not hidden here.
STOP_PATTERNS = [
    ("private-key", re.compile(rb"-----BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY-----")),
    ("openai-style-key", re.compile(rb"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}")),
    ("github-token", re.compile(rb"\b(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}")),
    ("aws-access-key", re.compile(rb"\bAKIA[0-9A-Z]{16}\b")),
    ("slack-token", re.compile(rb"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    ("hf-token", re.compile(rb"\bhf_[A-Za-z0-9]{30,}")),
    ("bearer-token", re.compile(rb"Bearer\s+[A-Za-z0-9._~+/-]{24,}")),
]


def git(repo, *args):
    return subprocess.run(["git", "-C", repo, *args], check=True, capture_output=True).stdout


def list_files(repo, commit, path):
    out = git(repo, "ls-tree", "-r", "-z", "--full-tree", commit, "--", path)
    files = []
    for rec in out.split(b"\0"):
        if not rec:
            continue
        meta, name = rec.split(b"\t", 1)
        mode, typ, blob = meta.split()
        if typ == b"blob":
            files.append((name.decode("utf-8"), blob.decode()))
    return files


def is_text(data):
    if b"\0" in data[:8192]:
        return False
    try:
        data.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--sources", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", action="append", default=[], help="name=<dir>: copy a prepared directory into the bundle")
    a = ap.parse_args()

    spec = json.load(open(a.sources, encoding="utf-8"))
    name = f"{spec['archive']}-{spec['version']}"
    root = os.path.join(a.out, name)
    if os.path.exists(root):
        sys.exit(f"output exists, remove it first: {root}")
    os.makedirs(root)

    rows, red_rows, stops, entries = [], [], [], {}

    def add(rel, data, origin):
        if rel in entries:
            sys.exit(f"duplicate path in bundle: {rel}")
        before = hashlib.sha256(data).hexdigest()
        redacted = False
        if is_text(data):
            for stop_name, pat in STOP_PATTERNS:
                for m in pat.finditer(data):
                    stops.append((rel, stop_name, m.group(0)[:16].decode("utf-8", "replace")))
            for rule, pat, repl in REDACTIONS:
                data, n = pat.subn(repl, data)
                if n:
                    redacted = True
                    red_rows.append((rel, rule, n, origin.get("blob", ""), before))
        entries[rel] = data
        rows.append({**origin, "path": rel, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                     "redacted": "yes" if redacted else "no"})

    for src in spec["sources"]:
        commit = src["commit"]
        git(a.repo, "cat-file", "-e", commit + "^{commit}")
        for p in src["paths"]:
            files = list_files(a.repo, commit, p)
            if not files:
                sys.exit(f"{src['label']}: nothing at {p} in {commit}")
            for path, blob in files:
                data = git(a.repo, "cat-file", "blob", blob)
                add(f"{src['label']}/{path}", data,
                    {"label": src["label"], "pr": str(src.get("pr", "")), "commit": commit, "source_path": path, "blob": blob})

    for item in a.extra:
        label, d = item.split("=", 1)
        for dirpath, _, names in os.walk(d):
            for n in sorted(names):
                full = os.path.join(dirpath, n)
                rel = os.path.relpath(full, d).replace(os.sep, "/")
                add(f"{label}/{rel}", open(full, "rb").read(), {"label": label, "pr": "", "commit": "", "source_path": rel, "blob": ""})

    if "readme" in spec:
        add("README.md", open(os.path.join(os.path.dirname(a.sources), spec["readme"]), "rb").read(),
            {"label": "", "pr": "", "commit": "", "source_path": spec["readme"], "blob": ""})

    if stops:
        for s in stops:
            print("STOP", *s, file=sys.stderr)
        sys.exit("possible secrets found; fix the source and rebuild")

    cols = ["path", "label", "pr", "commit", "source_path", "blob", "bytes", "sha256", "redacted"]
    sources_tsv = "\t".join(cols) + "\n" + "".join("\t".join(str(r[c]) for c in cols) + "\n" for r in sorted(rows, key=lambda r: r["path"]))
    red_tsv = "path\trule\tcount\tgit_blob\tsha256_before\n" + "".join("\t".join(map(str, r)) + "\n" for r in sorted(red_rows))
    entries["SOURCES.tsv"] = sources_tsv.encode()
    entries["REDACTIONS.tsv"] = red_tsv.encode()
    manifest = "".join(f"{hashlib.sha256(d).hexdigest()}  {p}\n" for p, d in sorted(entries.items()))
    entries["MANIFEST.sha256"] = manifest.encode()

    for rel, data in entries.items():
        full = os.path.join(root, rel)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "wb") as f:
            f.write(data)

    y, m, d = (int(x) for x in spec["version"].split("-"))
    zpath = os.path.join(a.out, name + ".zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for rel in sorted(entries):
            zi = zipfile.ZipInfo(f"{name}/{rel}", date_time=(y, m, d, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            z.writestr(zi, entries[rel])
    zsha = hashlib.sha256(open(zpath, "rb").read()).hexdigest()
    with open(zpath + ".sha256", "w") as f:
        f.write(f"{zsha}  {name}.zip\n")
    total = sum(len(v) for v in entries.values())
    print(f"{len(entries)} files, {total / 1e6:.1f} MB, {len(red_rows)} redaction rows -> {zpath} ({os.path.getsize(zpath) / 1e6:.1f} MB) sha256 {zsha}")


if __name__ == "__main__":
    main()
