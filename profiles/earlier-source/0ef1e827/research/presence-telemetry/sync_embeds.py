#!/usr/bin/env python3
"""Copy presence-core.js, presence-transitions-v0.json and sim/s0_tour.ndjson into the
marked blocks of acg.html and scope.html, so each page stays a single self-contained
file that opens from disk with no network. Standard library only.

Usage: python -I sync_embeds.py [--check]
  --check  report whether the pages are in sync, change nothing (exit 1 if not).
"""
import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PAGES = ["acg.html", "scope.html"]
BLOCKS = {
    "presence-core": ("presence-core.js", '<script id="presence-core">'),
    "presence-transitions": ("presence-transitions-v0.json", '<script id="presence-transitions" type="application/json">'),
    "default-scenario": (os.path.join("sim", "s0_tour.ndjson"), '<script id="default-scenario" type="application/x-ndjson">'),
}


def read(rel):
    with open(os.path.join(HERE, rel), "r", encoding="utf-8", newline="") as f:
        return f.read()


def render(name):
    src, opening = BLOCKS[name]
    body = read(src)
    if "</script" in body.lower() or "<!--" in body:
        raise SystemExit("refusing to embed %s: it contains a script terminator or comment opener" % src)
    return "<!--BEGIN:%s-->\n%s\n%s\n</script>\n<!--END:%s-->" % (name, opening, body.strip("\n"), name)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    stale = 0
    for page in PAGES:
        path = os.path.join(HERE, page)
        html = read(page)
        out = html
        for name in BLOCKS:
            pat = re.compile(r"<!--BEGIN:%s-->.*?<!--END:%s-->" % (re.escape(name), re.escape(name)), re.S)
            if not pat.search(out):
                raise SystemExit("%s: marker for %s not found" % (page, name))
            block = render(name)
            out = pat.sub(lambda _m: block, out, count=1)
        if out == html:
            print("in sync  %s" % page)
            continue
        stale += 1
        if a.check:
            print("STALE    %s" % page)
        else:
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(out)
            print("updated  %s" % page)
    return 1 if (a.check and stale) else 0


if __name__ == "__main__":
    sys.exit(main())
