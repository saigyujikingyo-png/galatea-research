#!/usr/bin/env python3
"""Export selected pull request comments for the public archive.

Input: one or more JSON files, each holding comments as the GitHub REST API returns them
(GET /repos/{owner}/{repo}/issues/{number}/comments, per_page=100, one file per page; a file
made with `gh api --paginate --slurp`, which nests the pages, also works), and a selection TSV
whose first two columns are id and topic.

Output, in --out:
  <name>.jsonl  one comment per line, oldest first: id, created_at, updated_at, html_url, author,
                topic, body (the body exactly as the API returned it at export time)
  INDEX.tsv     id, created_at, edited, quotes_user, topic, title, html_url

Every selected id must be in the input. Standard library only. See docs/disclosure/README.md.
"""
import argparse
import json
import os
import sys


def load(paths):
    found = {}
    for path in paths:
        data = json.load(open(path, encoding="utf-8"))
        if data and isinstance(data[0], list):
            data = [c for page in data for c in page]
        for c in data:
            found[int(c["id"])] = c
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comments", nargs="+", required=True, help="API JSON files")
    ap.add_argument("--select", required=True, help="TSV with columns id, topic")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="pr41-experiment-reports")
    a = ap.parse_args()

    found = load(a.comments)
    sel = []
    with open(a.select, encoding="utf-8") as f:
        header = f.readline().rstrip("\n").split("\t")
        if header[:2] != ["id", "topic"]:
            sys.exit(f"selection header must start with id, topic: {header}")
        for line in f:
            if line.strip():
                cid, topic = line.rstrip("\n").split("\t")[:2]
                sel.append((int(cid), topic))
    ids = [cid for cid, _ in sel]
    if len(set(ids)) != len(ids):
        sys.exit("duplicate ids in the selection")
    missing = [cid for cid in ids if cid not in found]
    if missing:
        sys.exit(f"not in the input: {missing}")

    rows = sorted(sel, key=lambda r: (found[r[0]]["created_at"], r[0]))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, a.name + ".jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for cid, topic in rows:
            c = found[cid]
            user = c.get("user") or {}
            rec = {"id": cid, "created_at": c["created_at"], "updated_at": c["updated_at"],
                   "html_url": c["html_url"], "author": user.get("login", ""), "topic": topic,
                   "body": c["body"]}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(os.path.join(a.out, "INDEX.tsv"), "w", encoding="utf-8", newline="\n") as f:
        f.write("id\tcreated_at\tedited\tquotes_user\ttopic\ttitle\thtml_url\n")
        for cid, topic in rows:
            c = found[cid]
            title = c["body"].strip().split("\n", 1)[0].replace("**", "").replace("\t", " ").strip()
            edited = "yes" if c["updated_at"] != c["created_at"] else "no"
            quotes = "yes" if "原话" in c["body"] else "no"
            f.write("\t".join([str(cid), c["created_at"], edited, quotes, topic, title, c["html_url"]]) + "\n")
    first, last = found[rows[0][0]]["created_at"], found[rows[-1][0]]["created_at"]
    print(f"{len(rows)} comments, {first} .. {last} -> {a.out}")


if __name__ == "__main__":
    main()
