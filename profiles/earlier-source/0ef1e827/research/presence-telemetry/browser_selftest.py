#!/usr/bin/env python3
"""Headless-browser self-test of scope.html and acg.html over every sim scenario. Standard library only.

Each run loads a page with ?selftest=external inside an iframe wrapper. The wrapper hands one
scenario's ndjson text to the page's __presenceSelftest(): the page itself never reads files or
the network. The page then plays the whole scenario at 30 fps of virtual time and measures
box-filtered screen luminance every frame, both whole-screen and per tile on a 6x6 grid.

The browser is a local headless Chrome, Chromium or Edge: GPU off, every network request pointed
at a dead local proxy, a throwaway profile. Runs:
  - every scenario, dark and light, at desktop width (1100 px frame);
  - the default tour at 375 px.
Nothing is installed and no device is used.

Usage: python -I browser_selftest.py [--browser PATH] [--tmp DIR] [--out FILE] [--only NAME]

Pass criteria per run:
  - no script error, no NaN, no horizontal overflow;
  - whole screen: zero WCAG 2.3.1 flashes (opposing changes >= 0.1 relative luminance) and at most 2 strict
    pairs per second (opposing changes >= 20% of the mean);
  - every 6x6 tile, which is far smaller than WCAG's safe-area allowance:
    - dark theme (the edge display, a dark room): zero WCAG-threshold pairs;
    - light theme (daytime review): at most 2 per second, i.e. under 3 Hz (WCAG itself allows 3);
    - both themes: at most 2 strict pairs (>= 0.03 absolute) per second.
"""
import argparse
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
PAGES = ["scope.html", "acg.html"]
WRAP = """<!doctype html><html><head><meta charset="utf-8"></head><body style="margin:0">
<iframe id="f" src="{src}" style="width:{width}px;height:1300px;border:0;display:block"></iframe>
<pre id="out">waiting</pre>
<script type="application/x-ndjson" id="scn">
{scenario}
</script>
<script>
var f = document.getElementById('f'), started = false, n = 0;
function poll() {{
  try {{
    var w = f.contentWindow, d = f.contentDocument;
    if (!started && w && w.__presenceSelftest) {{ started = true; w.__presenceSelftest(document.getElementById('scn').textContent); }}
    var s = d && d.getElementById('selftest');
    if (started && s && s.textContent.indexOf('SELFTEST') === 0) {{
      document.getElementById('out').textContent = s.textContent + ' FRAME ' +
        JSON.stringify({{scrollW: d.documentElement.scrollWidth, clientW: d.documentElement.clientWidth}});
      return;
    }}
  }} catch (e) {{ document.getElementById('out').textContent = 'ERR ' + e; return; }}
  if (++n < 20000) setTimeout(poll, 50);
}}
poll();
</script></body></html>
"""


def find_browser():
    fixed = [r"site-data/Program Files\Google\Chrome\Application\chrome.exe",
             r"site-data/Program Files (x86)\Google\Chrome\Application\chrome.exe",
             os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"),
             r"site-data/Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
             r"site-data/Program Files\Microsoft\Edge\Application\msedge.exe"]
    for p in fixed:
        if os.path.isfile(p):
            return p
    for n in ("chrome", "google-chrome", "chromium", "chromium-browser", "msedge"):
        p = shutil.which(n)
        if p:
            return p
    return None


def dump_dom(browser, url, scheme, profile):
    args = [browser, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
            "--disable-background-networking", "--disable-component-update", "--disable-sync",
            "--metrics-recording-only", "--disable-default-apps", "--disable-extensions",
            "--proxy-server=http://127.0.0.1:9", "--proxy-bypass-list=<-loopback>", "--allow-file-access-from-files",
            "--user-data-dir=" + profile, "--virtual-time-budget=900000", "--window-size=1200,1400",
            "--blink-settings=preferredColorScheme=%d" % (0 if scheme == "dark" else 1), "--dump-dom", url]
    res = subprocess.run(args, capture_output=True, timeout=900)
    return res.stdout.decode("utf-8", "replace")


def judge(res, frame, tour, scheme):
    bad = []
    if res.get("errors"):
        bad.append("script errors")
    if res.get("nan_values"):
        bad.append("NaN")
    if res.get("overflow_x") or (frame and frame["scrollW"] > frame["clientW"]):
        bad.append("horizontal overflow")
    if res.get("wcag_flashes_per_s_max", 1) != 0:
        bad.append("WCAG flash (screen)")
    local = res.get("local_wcag_pairs_per_s_max", 9)
    if local > (0 if scheme == "dark" else 2):
        bad.append("WCAG-threshold pairs in a tile")
    if res.get("rel20_pairs_per_s_max", 9) > 2:
        bad.append("> 2 strict pairs/s (screen)")
    if res.get("local_abs3_pairs_per_s_max", 9) > 2:
        bad.append("> 2 strict pairs/s (tile)")
    if tour and len(res.get("states", [])) < 7:
        bad.append("states missing")
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--browser")
    ap.add_argument("--tmp", help="directory for the throwaway profile and wrappers")
    ap.add_argument("--out")
    ap.add_argument("--only", help="run one scenario only")
    a = ap.parse_args(argv)
    browser = a.browser or find_browser()
    if not browser:
        print("NOT_RUN: no Chrome, Chromium or Edge found")
        return 2
    scenarios = sorted(p for p in (HERE / "sim").glob("*.ndjson") if not a.only or p.stem == a.only)
    runs = [(page, scn, scheme, 1100) for page in PAGES for scn in scenarios for scheme in ("dark", "light")]
    runs += [(page, scn, scheme, 375) for page in PAGES for scn in scenarios if scn.stem == "s0_tour"
             for scheme in ("dark", "light")]
    tmp_ctx = tempfile.TemporaryDirectory(dir=a.tmp) if a.tmp else tempfile.TemporaryDirectory()
    lines, failed = [], 0
    keys = ("frames", "mean_rel_luminance", "max_frame_delta", "wcag_flashes_per_s_max", "rel20_pairs_per_s_max",
            "local_wcag_pairs_per_s_max", "local_wcag_where", "local_abs3_pairs_per_s_max", "local_max_frame_delta",
            "viewport", "overflow_x", "errors", "nan_values")
    with tmp_ctx as tmp:
        profile = os.path.join(tmp, "profile")
        for page, scn, scheme, width in runs:
            text = scn.read_text(encoding="utf-8")
            if "</script" in text.lower():
                raise SystemExit("refusing to wrap %s" % scn.name)
            wrap = os.path.join(tmp, "wrap.html")
            with open(wrap, "w", encoding="utf-8", newline="\n") as f:
                f.write(WRAP.format(src=(HERE / page).as_uri() + "?selftest=external", width=width, scenario=text.strip("\n")))
            out = dump_dom(browser, pathlib.Path(wrap).as_uri(), scheme, profile)
            m = re.search(r"SELFTEST (\{.*?\}) FRAME (\{.*?\})", out, re.S)
            tag = "%s %s %s %dpx" % (page, scn.stem, scheme, width)
            if not m:
                failed += 1
                err = re.search(r'<pre id="out">([^<]*)', out)
                lines.append("FAIL %s: no result (%s)" % (tag, err.group(1)[:200] if err else "no output"))
                print(lines[-1], flush=True)
                continue
            res, frame = json.loads(m.group(1)), json.loads(m.group(2))
            bad = judge(res, frame, scn.stem == "s0_tour", scheme)
            failed += 1 if bad else 0
            summary = {k: res.get(k) for k in keys}
            lines.append("%s %s: %s%s" % ("FAIL" if bad else "PASS", tag, json.dumps(summary, separators=(",", ":")),
                                          ("  <-- " + ", ".join(bad)) if bad else ""))
            print(lines[-1], flush=True)
    head = "browser %s; %d runs, %d failed" % (os.path.basename(browser), len(lines), failed)
    print(head)
    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            f.write(head + "\n" + "\n".join(lines) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
