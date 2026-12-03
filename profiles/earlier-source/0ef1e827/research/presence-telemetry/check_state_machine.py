#!/usr/bin/env python3
"""Replay every sim scenario through the shared transition table and check it.

Standard library only. Reads presence-transitions-v0.json (the same table acg.html and
scope.html embed), sim/*.ndjson and presence-telemetry-v0.schema.json. It
  1. validates every replay line against the schema (a small built-in validator),
  2. replays each scenario through an independent Python interpreter of the table and
     asserts the expected state sequence, modifiers, overlays and timing windows,
  3. checks invariants (speaking only on actual playback, release only after L88, ...),
  4. checks the declared dynamics (overshoot, settling, saccade main sequence, flash limits),
  5. if node is on PATH: runs presence-core.js (the page code) on every scenario, requires
     its log to equal the Python log line for line, and checks motion statistics,
  6. checks that both pages embed byte-identical copies of the core, table and default scenario.
Nothing here touches a device, a network or a model.

Usage: python -I check_state_machine.py [--out FILE] [--no-node]
"""
import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE_PATH = os.path.join(HERE, "presence-transitions-v0.json")
SCHEMA_PATH = os.path.join(HERE, "presence-telemetry-v0.schema.json")
CORE_PATH = os.path.join(HERE, "presence-core.js")
SIM = os.path.join(HERE, "sim")
PAGES = ["acg.html", "scope.html"]

OUT = []
COUNTS = {"PASS": 0, "FAIL": 0, "NOT_RUN": 0}


def say(line=""):
    OUT.append(line)
    print(line)


def check(ok, what, detail=""):
    tag = "PASS" if ok else "FAIL"
    COUNTS[tag] += 1
    say("  [%s] %s%s" % (tag, what, (" -- " + detail) if detail else ""))
    return ok


def not_run(what, why):
    COUNTS["NOT_RUN"] += 1
    say("  [NOT_RUN] %s -- %s" % (what, why))


# ======================================================================== schema
def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def is_int(x):
    return is_num(x) and float(x) == math.floor(x)


class Validator:
    """Subset of JSON Schema 2020-12: $ref (local), oneOf, anyOf, const, enum, type,
    required, properties, additionalProperties, items, minItems, maxItems, minimum,
    maximum, exclusiveMinimum, pattern, maxLength."""

    def __init__(self, schema):
        self.root = schema

    def ref(self, r):
        node = self.root
        for part in r.lstrip("#/").split("/"):
            node = node[part]
        return node

    def type_ok(self, v, t):
        if isinstance(t, list):
            return any(self.type_ok(v, x) for x in t)
        return {"object": isinstance(v, dict), "array": isinstance(v, list), "string": isinstance(v, str),
                "number": is_num(v), "integer": is_int(v), "boolean": isinstance(v, bool),
                "null": v is None}[t]

    def errors(self, v, s, path="$"):
        if "$ref" in s:
            return self.errors(v, self.ref(s["$ref"]), path)
        errs = []
        if "type" in s and not self.type_ok(v, s["type"]):
            return ["%s: type %s" % (path, s["type"])]
        if "const" in s and not (v == s["const"] and type(v) is type(s["const"]) or (v is None and s["const"] is None)):
            return ["%s: const %r" % (path, s["const"])]
        if "enum" in s and not any(v == e and (type(v) is type(e) or (is_num(v) and is_num(e))) for e in s["enum"]):
            return ["%s: enum" % path]
        if "oneOf" in s:
            n = sum(1 for sub in s["oneOf"] if not self.errors(v, sub, path))
            if n != 1:
                errs.append("%s: oneOf matched %d" % (path, n))
        if "anyOf" in s and not any(not self.errors(v, sub, path) for sub in s["anyOf"]):
            errs.append("%s: anyOf" % path)
        if isinstance(v, dict):
            for k in s.get("required", []):
                if k not in v:
                    errs.append("%s: missing %s" % (path, k))
            props = s.get("properties", {})
            for k, x in v.items():
                if k in props:
                    errs += self.errors(x, props[k], path + "." + k)
                elif "additionalProperties" in s:
                    ap = s["additionalProperties"]
                    if ap is False:
                        errs.append("%s: extra key %s" % (path, k))
                    elif isinstance(ap, dict):
                        errs += self.errors(x, ap, path + "." + k)
        if isinstance(v, list):
            if "minItems" in s and len(v) < s["minItems"]:
                errs.append("%s: minItems" % path)
            if "maxItems" in s and len(v) > s["maxItems"]:
                errs.append("%s: maxItems" % path)
            if "items" in s:
                for i, x in enumerate(v):
                    errs += self.errors(x, s["items"], "%s[%d]" % (path, i))
        if is_num(v):
            if "minimum" in s and v < s["minimum"]:
                errs.append("%s: minimum" % path)
            if "maximum" in s and v > s["maximum"]:
                errs.append("%s: maximum" % path)
            if "exclusiveMinimum" in s and not v > s["exclusiveMinimum"]:
                errs.append("%s: exclusiveMinimum" % path)
        if isinstance(v, str):
            if "pattern" in s and not re.search(s["pattern"], v):
                errs.append("%s: pattern" % path)
            if "maxLength" in s and len(v) > s["maxLength"]:
                errs.append("%s: maxLength" % path)
        return errs


# ================================================================ the interpreter
# Independent port of createEngine() in presence-core.js. Same tick, same order:
# apply records -> update -> modifiers -> overlays -> transitions.
READOUT_STATUS = ["fresh", "stale", "empty", "offline"]


def clamp(x, a, b):
    return a if x < a else b if x > b else x


def known_value(x):
    return x["value"] if isinstance(x, dict) and is_num(x.get("value")) else None


def softmax_at(scores, idx):
    m = -math.inf
    for s in scores:
        if s > m:
            m = s
    e, tot = [], 0.0
    for s in scores:
        e.append(math.exp(s - m))
        tot += e[-1]
    return e[idx] / tot


def valid_scores(r):
    sc, lb = r.get("scores"), r.get("labels")
    if not isinstance(sc, list) or not isinstance(lb, list) or len(sc) != len(lb) or len(sc) < 2:
        return False
    return all(is_num(x) for x in sc)


def js_string(r, key):
    if key not in r:
        return "undefined"
    v = r[key]
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    return v if isinstance(v, str) else json.dumps(v)


class Engine:
    def __init__(self, table, records):
        self.t = table
        self.P = table["params"]
        self.S = table["sources"]
        self.TICK = table["tick_ms"]
        self.recs = records
        self.ri = 0
        self.k = -1
        self.log = []
        self.trace = []          # (T, kind, info) for invariant checks
        self.st = dict(linkT=None,
                       lv=dict(t=None, mic=None, ref=None, lag=None, pl=False, plZeroSince=None),
                       levels=dict(t=None, mic=None, ref=None, playing=False),
                       userOn=None, userHeard=False, herPlaying=False, playStartT=None,
                       ev={}, consumed={},
                       l17=dict(t=None, status=None, p=None),
                       l88=dict(t=None, status=None, verdict=None, margin=None),
                       B=dict(t=None, status=None, value=None, threshold=None, glance=None),
                       cam=dict(t=None, state=None, frameReady=False),
                       look=dict(t=None, status=None, gaze=None),
                       body=dict(t=None, f=None, margin=None, thr=None), lastTurnShort=False)
        self.sm = dict(state=table["initial"], entryT=0,
                       mods=dict(eyes_closed=False, blind=False, deaf=False, fatigue=False),
                       lastOrientT=None, glanceArmed=True, suppressedLogged=False)

    def mark(self, name, t):
        self.st["ev"][name] = t

    def apply(self, r, att, wake):
        st, P = self.st, self.P
        t = r["t_ms"]
        st["linkT"] = t
        if r["rec"] == "edge":
            ev = r.get("ev")
            if ev == "lv":
                lv = st["lv"]
                lv["t"] = t
                lv["mic"] = r.get("mic_db") if is_num(r.get("mic_db")) else None
                lv["ref"] = r.get("ref_db") if is_num(r.get("ref_db")) else None
                lv["lag"] = r.get("lag_ms") if is_num(r.get("lag_ms")) else None
                pl = r.get("pl")
                pl = pl is True or (is_num(pl) and pl == 1)
                if pl:
                    lv["plZeroSince"] = None
                elif lv["plZeroSince"] is None:
                    lv["plZeroSince"] = t
                lv["pl"] = pl
            elif ev == "levels":
                lv = st["levels"]
                lv["t"] = t
                lv["mic"] = r.get("clean_db") if is_num(r.get("clean_db")) else None
                lv["ref"] = r.get("ref_db") if is_num(r.get("ref_db")) else None
                lv["playing"] = r.get("playing") is True
            elif ev == "speech_start":
                st["userOn"] = t
                st["userHeard"] = r.get("playing") is not True
                self.mark("speech_start", t)
            elif ev == "speech_sustained":
                if st["userOn"] is None:
                    st["userOn"] = t
                st["userHeard"] = True
            elif ev == "verdict":
                st["userOn"] = None
                st["userHeard"] = False
                if r.get("kind") in ("turn_end", "short_end"):
                    self.mark("verdict_turn", t)
                    st["lastTurnShort"] = r.get("kind") == "short_end"
                else:
                    self.mark("verdict_other", t)
            elif ev == "play_start":
                if is_int(r.get("utt")) and r["utt"] >= 0:
                    st["herPlaying"] = True
                    st["playStartT"] = t
                    self.mark("play_start", t)
                else:
                    self.mark("reflex_start", t)
            elif ev == "play_end":
                if is_int(r.get("utt")) and r["utt"] >= 0:
                    st["herPlaying"] = False
                    self.mark("play_end", t)
            elif ev == "act":
                if r.get("act") == "interrupt":
                    self.mark("interrupt", t)
            elif ev == "playback":
                if r.get("interrupted_by") == "speech_to_her":
                    self.mark("playback_cut", t)
            elif ev == "sensory_status":
                if r.get("state") in ("open", "closed", "opening", "failed", "unknown"):
                    st["cam"] = dict(t=t, state=r["state"], frameReady=r.get("frame_ready") is True)
            elif ev == "reflex_open":
                if r.get("outcome") == "opened" and r.get("frame_ready") is True:
                    st["cam"] = dict(t=t, state="open", frameReady=True)
            elif ev == "look_result":
                g = r.get("gaze")
                ok = r.get("status") in ("seen", "gaze_set") and isinstance(g, dict) and is_num(g.get("x")) \
                    and is_num(g.get("y")) and is_num(g.get("zoom"))
                st["look"] = dict(t=t, status=r.get("status"), gaze=dict(x=g["x"], y=g["y"], zoom=g["zoom"]) if ok else None)
            elif ev == "visual_attention":
                att.append(r)
                self.mark("attention", t)
            elif ev == "wake_request":
                wake.append(r)
                self.mark("wake_request", t)
            elif ev == "body_summary":
                v = r.get("values") or {}
                m, th, f = known_value(v.get("thermal_margin_c")), known_value(v.get("throttled_s")), None
                if m is not None:
                    f = clamp((P["fatigue_margin_zero_c"] - m) / (P["fatigue_margin_zero_c"] - P["fatigue_margin_full_c"]), 0, 1)
                if th is not None:
                    ft = clamp(th / P["fatigue_throttle_full_s"], 0, 1)
                    f = ft if f is None else max(f, ft)
                lim = v["thermal_margin_c"].get("limiting") if m is not None else None
                st["body"] = dict(t=t, f=f, margin=m, thr=th, limiting=lim if isinstance(lim, str) else None)
        elif r["rec"] == "readout":
            status = r.get("status") if r.get("status") in READOUT_STATUS else "offline"
            live = status in ("fresh", "stale")
            name = r.get("name")
            if name == "L17":
                p = None
                if live and valid_scores(r) and "respond" in r["labels"]:
                    p = softmax_at(r["scores"], r["labels"].index("respond"))
                st["l17"] = dict(t=t, status=status, p=p)
            elif name == "L88":
                verdict = margin = None
                if live and valid_scores(r):
                    sc = r["scores"]
                    top = 0
                    for i in range(1, len(sc)):
                        if sc[i] > sc[top]:
                            top = i
                    second = -math.inf
                    for i in range(len(sc)):
                        if i != top and sc[i] > second:
                            second = sc[i]
                    margin = sc[top] - second
                    verdict = r["labels"][top] if margin >= P["l88_margin"] else "uncertain"
                st["l88"] = dict(t=t, status=status, verdict=verdict, margin=margin)
                if status == "fresh":
                    if verdict == "respond":
                        self.mark("l88_respond", t)
                    elif verdict in ("silent", "listen"):
                        self.mark("l88_hold", t)
            elif name == "B":
                gl = r.get("glance")
                gl = dict(x=gl["x"], y=gl["y"]) if isinstance(gl, dict) and is_num(gl.get("x")) and is_num(gl.get("y")) else None
                st["B"] = dict(t=t, status=status, value=r.get("value") if live and is_num(r.get("value")) else None,
                               threshold=r.get("threshold") if is_num(r.get("threshold")) else None, glance=gl)

    def update(self, T):
        st, P, S = self.st, self.P, self.S
        if st["userOn"] is not None and T - st["userOn"] > P["speech_max_ms"]:
            st["userOn"] = None
            st["userHeard"] = False
        if self.flag("user_speaking"):
            self.mark("user_speech", T)
        lv = st["lv"]
        if st["herPlaying"] and lv["t"] is not None and T - lv["t"] <= S["lv"]["fresh_ms"] and lv["plZeroSince"] is not None \
                and st["playStartT"] is not None and T - max(lv["plZeroSince"], st["playStartT"]) >= P["play_stuck_ms"]:
            st["herPlaying"] = False
            self.mark("play_end", T)
            self.mark("play_stuck", T)

    def lv_avail(self, T):
        lv, S = self.st["lv"], self.S["lv"]
        if lv["t"] is None:
            return "offline"
        age = T - lv["t"]
        if age <= S["fresh_ms"] and (lv["lag"] is None or lv["lag"] <= S["max_lag_ms"]):
            return "fresh"
        return "stale" if age <= S["stale_ms"] else "offline"

    def levels_avail(self, T):
        lv, S = self.st["levels"], self.S["levels"]
        if lv["t"] is None:
            return "offline"
        age = T - lv["t"]
        return "fresh" if age <= S["fresh_ms"] else "stale" if age <= S["stale_ms"] else "offline"

    @staticmethod
    def readout_avail(x, spec, T):
        if x["t"] is None or x["status"] is None or x["status"] == "offline":
            return "offline"
        if x["status"] == "empty":
            return "empty"
        age = T - x["t"]
        if age > spec["stale_ms"]:
            return "offline"
        if x["status"] == "stale" or age > spec["fresh_ms"]:
            return "stale"
        return "fresh"

    def avail(self, name, T):
        st, S = self.st, self.S
        if name == "mic":
            a = self.lv_avail(T)
            if a == "fresh":
                return "fresh"
            b = self.levels_avail(T)
            if b == "fresh":
                return "fresh_lo"
            return "stale" if (a == "stale" or b == "stale") else "offline"
        if name in ("l17", "l88", "B"):
            return self.readout_avail(st[name], S[name], T)
        if name == "body":
            if st["body"]["t"] is None:
                return "offline"
            age = T - st["body"]["t"]
            return "fresh" if age <= S["body"]["fresh_ms"] else "stale" if age <= S["body"]["stale_ms"] else "offline"
        if name == "cam":
            return "offline" if st["cam"]["state"] is None else "fresh"
        raise ValueError(name)

    def link_state(self, T):
        lt = self.st["linkT"]
        return "up" if lt is not None and T - lt <= self.P["link_timeout_ms"] else "down"

    def flag(self, name):
        if name == "user_speaking":
            return self.st["userOn"] is not None and self.st["userHeard"]
        if name == "her_playing":
            return self.st["herPlaying"]
        if name == "last_turn_short":
            return self.st["lastTurnShort"]
        raise ValueError(name)

    def get(self, path, T):
        if path == "l17.p":
            a = self.avail("l17", T)
            return self.st["l17"]["p"] if a in ("fresh", "stale") else None
        raise ValueError(path)

    def value(self, x):
        if isinstance(x, str) and x.startswith("$"):
            v = self.P.get(x[1:])
            return v if is_num(v) else None
        return x if is_num(x) else None

    def pending(self, name, max_age, T):
        t = self.st["ev"].get(name)
        if t is None:
            return False
        c = self.st["consumed"].get(name)
        if c is not None and t <= c:
            return False
        for inv in self.t.get("invalidated_by", {}).get(name, []):
            ti = self.st["ev"].get(inv)
            if ti is not None and ti >= t:
                return False
        return T - t <= max_age

    def cond(self, c, T):
        if "all" in c:
            return all(self.cond(x, T) for x in c["all"])
        if "any" in c:
            return any(self.cond(x, T) for x in c["any"])
        if "not" in c:
            return not self.cond(c["not"], T)
        if "link" in c:
            return self.link_state(T) == c["link"]
        if "flag" in c:
            return self.flag(c["flag"])
        if "pending" in c:
            return self.pending(c["pending"][0], c["pending"][1], T)
        if "since_ge" in c:
            te = self.st["ev"].get(c["since_ge"][0])
            return te is not None and T - te >= c["since_ge"][1]
        if "dwell_ge" in c:
            dv = self.value(c["dwell_ge"])
            return dv is not None and T - self.sm["entryT"] >= dv
        if "avail" in c:
            return self.avail(c["avail"][0], T) in c["avail"][1]
        if "pred" in c:
            return self.cond(self.t["predicates"][c["pred"]], T)
        for op in ("ge", "gt", "le", "lt"):
            if op in c:
                x, y = self.get(c[op][0], T), self.value(c[op][1])
                if x is None or y is None:
                    return False
                return {"ge": x >= y, "gt": x > y, "le": x <= y, "lt": x < y}[op]
        raise ValueError("bad condition %r" % c)

    def emit(self, e):
        self.log.append(e)

    def set_mod(self, name, on, T, reason):
        if self.sm["mods"][name] == on:
            return
        self.sm["mods"][name] = on
        self.emit(dict(T=T, kind="mod", name=name, on=on, reason=reason))

    def eval_mods(self, T):
        cam = self.st["cam"]["state"]
        closed = cam in ("closed", "opening")
        self.set_mod("eyes_closed", closed, T, None)
        self.set_mod("blind", (not closed) and cam != "open", T, None)
        self.set_mod("deaf", self.avail("mic", T) == "offline", T, None)
        bA, f = self.avail("body", T), self.st["body"]["f"]
        if self.sm["mods"]["fatigue"]:
            if f is None or bA == "offline":
                self.set_mod("fatigue", False, T, "absent")
            elif f <= self.P["fatigue_off"]:
                self.set_mod("fatigue", False, T, "recovered")
        elif bA == "fresh" and f is not None and f >= self.P["fatigue_on"]:
            self.set_mod("fatigue", True, T, None)

    def admit_orient(self, r, T):
        P, sm = self.P, self.sm
        if r.get("cause") not in ("motion", "light"):
            return "cause"
        pt = r.get("point")
        if not isinstance(pt, dict) or not is_num(pt.get("x")) or not is_num(pt.get("y")):
            return "no_point"
        if r.get("selfCaused") is True:
            return "self"
        if r.get("cameraMotion") is True:
            return "camera_motion"
        if is_num(r.get("edge_elapsed_ms")) and r["edge_elapsed_ms"] > P["attention_max_age_ms"]:
            return "stale"
        if sm["mods"]["eyes_closed"] or sm["mods"]["blind"]:
            return "not_seeing"
        th = P["orient_threshold"].get(sm["state"])
        if th is None:
            return "state"
        if not (is_num(r.get("strength")) and r["strength"] >= th):
            return "weak"
        if sm["lastOrientT"] is not None and T - sm["lastOrientT"] < P["orient_refractory_ms"]:
            return "refractory"
        return None

    def overlays(self, att, wake, T):
        P, sm, st = self.P, self.sm, self.st
        for r in att:
            why = self.admit_orient(r, T)
            if why is None:
                sm["lastOrientT"] = T
                self.emit(dict(T=T, kind="overlay", name="orient", x=r["point"]["x"], y=r["point"]["y"], strength=r["strength"]))
                self.trace.append((T, "orient", r))
            else:
                self.emit(dict(T=T, kind="overlay", name="orient_rejected", reason=why))
        for r in wake:
            if sm["mods"]["eyes_closed"]:
                self.emit(dict(T=T, kind="overlay", name="stir", cause=js_string(r, "cause")))
        if self.avail("B", T) != "fresh":
            return
        b = st["B"]
        if b["value"] is None or b["threshold"] is None:
            return
        if b["value"] < P["b_rearm_fraction"] * b["threshold"]:
            sm["glanceArmed"] = True
            sm["suppressedLogged"] = False
        if not sm["glanceArmed"] or b["value"] < b["threshold"] or not b["glance"]:
            return
        reason = None
        if sm["state"] != "rest":
            reason = "state"
        elif sm["mods"]["fatigue"]:
            reason = "fatigue"
        elif sm["mods"]["eyes_closed"] or sm["mods"]["blind"]:
            reason = "not_seeing"
        elif sm["lastOrientT"] is not None and T - sm["lastOrientT"] < P["glance_gap_after_orient_ms"]:
            reason = "recent_orient"
        if reason is None:
            sm["glanceArmed"] = False
            self.emit(dict(T=T, kind="overlay", name="glance", x=b["glance"]["x"], y=b["glance"]["y"]))
            self.trace.append((T, "glance", dict(B=b["value"], fatigue=sm["mods"]["fatigue"])))
        elif not sm["suppressedLogged"]:
            sm["suppressedLogged"] = True
            self.emit(dict(T=T, kind="overlay", name="glance_suppressed", reason=reason))

    def transitions(self, T):
        sm, st = self.sm, self.st
        for tr in self.t["transitions"]:
            if tr["from"] == "*":
                if sm["state"] in tr.get("except", []):
                    continue
            elif sm["state"] not in tr["from"]:
                continue
            if not self.cond(tr["when"], T):
                continue
            snap = dict(her_playing=st["herPlaying"], l17=self.get("l17.p", T), l17_avail=self.avail("l17", T),
                        ev=dict(st["ev"]), consumed=dict(st["consumed"]), user_speaking=self.flag("user_speaking"))
            for e in tr.get("consume", []):
                st["consumed"][e] = T
            self.emit(dict(T=T, kind="state", **{"from": sm["state"]}, to=tr["to"], id=tr["id"]))
            self.trace.append((T, "enter", dict(state=tr["to"], frm=sm["state"], id=tr["id"], snap=snap)))
            sm["state"] = tr["to"]
            sm["entryT"] = T
            return

    def tick(self, T):
        att, wake = [], []
        while self.ri < len(self.recs) and self.recs[self.ri]["t_ms"] <= T:
            self.apply(self.recs[self.ri], att, wake)
            self.ri += 1
        self.update(T)
        self.eval_mods(T)
        self.overlays(att, wake, T)
        self.transitions(T)

    def step_to(self, t_end):
        while (self.k + 1) * self.TICK <= t_end:
            self.k += 1
            self.tick(self.k * self.TICK)


def log_line(e):
    if e["kind"] == "state":
        return "%d state %s>%s %s" % (e["T"], e["from"], e["to"], e["id"])
    if e["kind"] == "mod":
        return "%d mod %s %s %s" % (e["T"], e["name"], "on" if e["on"] else "off", e["reason"] or "-")
    if e["name"] == "orient":
        return "%d overlay orient %.4f,%.4f s=%.3f" % (e["T"], e["x"], e["y"], e["strength"])
    if e["name"] == "glance":
        return "%d overlay glance %.4f,%.4f" % (e["T"], e["x"], e["y"])
    if e["name"] == "stir":
        return "%d overlay stir %s" % (e["T"], e["cause"])
    return "%d overlay %s %s" % (e["T"], e["name"], e.get("reason") or "-")


# ------------------------------------------------------------- allow-list
# Independent port of okType/sanitize/specFor in presence-core.js, driven by table["renderable"].
def ok_type(v, t, R):
    for a in t.split(" "):
        if a == "num":
            ok = is_num(v)
        elif a == "int":
            ok = is_int(v)
        elif a == "bool":
            ok = isinstance(v, bool)
        elif a == "null":
            ok = v is None
        elif a.startswith("enum:"):
            ok = isinstance(v, str) and v in a[5:].split("|")
        elif a.startswith("pat:"):
            ok = isinstance(v, str) and re.fullmatch(R["patterns"][a[4:]], v) is not None
        elif a.startswith("obj:"):
            ok = isinstance(v, dict)
        elif a.startswith("list:"):
            ok = isinstance(v, list) and len(v) <= 16 and all(ok_type(x, a[5:], R) for x in v)
        else:
            ok = False
        if ok:
            return True
    return False


def sanitize(o, spec, R):
    removed = 0
    for k in list(o.keys()):
        v = o[k]
        t = spec[k] if k in spec else spec.get("*")
        if t is None or not ok_type(v, t, R):
            del o[k]
            removed += 1
            continue
        for a in t.split(" "):
            if a.startswith("obj:") and isinstance(v, dict):
                removed += sanitize(v, R["objects"][a[4:]], R)
                break
            if a.startswith("list:obj:") and isinstance(v, list):
                for item in v:
                    removed += sanitize(item, R["objects"][a[9:]], R)
                break
    return removed


def spec_for(o, R):
    rec = o.get("rec")
    if rec == "probe":
        return R["probe"]
    base = R["edge"] if rec == "edge" else R["readout"] if rec == "readout" else None
    if base is None:
        return None
    key = o.get("ev") if rec == "edge" else o.get("name")
    spec = dict(base["*"])
    if isinstance(key, str) and key != "*" and key in base:
        spec.update(base[key])
    return spec


def parse_lines(text, R):
    """Same contract as parseNdjson(): (header, records, removed_fields, dropped_records)."""
    header, recs, removed, dropped = None, [], 0, 0
    for line in text.split("\n"):
        if not line.strip():
            continue
        o = json.loads(line)
        if o.get("rec") == "header":
            sanitize(o, R["header"], R)
            header = o
            continue
        spec = spec_for(o, R)
        if spec is None:
            dropped += 1
            continue
        removed += sanitize(o, spec, R)
        recs.append(o)
    return header, recs, removed, dropped


def load_stream(path, R):
    with open(path, "rb") as f:
        text = f.read().decode("utf-8")
    raw = [json.loads(line) for line in text.split("\n") if line.strip()]
    header, recs, removed, _dropped = parse_lines(text, R)
    return header, recs, raw, text, removed


# Hostile lines for the allow-list: every one carries words that must never survive.
HOSTILE = [
    {"rec": "edge", "t_ms": 1, "ev": "verdict", "kind": "turn_end", "text": "hello there"},
    {"rec": "edge", "t_ms": 2, "ev": "look_result", "status": "seen", "why": None,
     "gaze": {"x": 0.5, "y": 0.5, "zoom": 2, "caption": "a person by the window"}},
    {"rec": "readout", "t_ms": 3, "name": "L88", "binding": "UNBOUND", "status": "fresh", "depth": 88,
     "labels": ["listen", "silent", "I will say yes"], "scores": [0, 0, 1]},
    {"rec": "edge", "t_ms": 4, "ev": "sensory_status", "state": "open", "frame_ready": True, "why": "she said something private"},
    {"rec": "edge", "t_ms": 5, "ev": "body_summary", "window_s": 30,
     "values": {"thermal_margin_c": {"value": 5, "n": 30, "limiting": "gpu", "note": "words"}, "mood": {"value": 1, "n": 1}}},
    {"rec": "edge", "t_ms": 6, "ev": "heard", "content": "secret words", "confidence": 0.9, "speaker_hyp": {"label": "a name"}},
    {"rec": "edge", "t_ms": 7, "ev": "lv", "mic_db": -40, "ref_db": -90, "pl": 0, "src_clock": "a sentence with spaces"},
    {"rec": "probe", "t_ms": 8, "probe_id": "turn.p_end", "channel": "turn", "adapter": 3, "clock_domain": "7311", "seq": "1",
     "turn": "1", "revision": "0", "status": "fresh", "edge_elapsed_ms": 1, "score": 0.2, "comment": "words"},
    {"rec": "memory", "t_ms": 9, "text": "a memory"},
    {"rec": "edge", "t_ms": 10, "ev": "__proto__", "kind": "turn_end"},
]
SAFE_STRING = re.compile(r"[A-Za-z0-9_.:/|-]{1,48}")


def strings_in(o):
    if isinstance(o, str):
        yield o
    elif isinstance(o, dict):
        for k, v in o.items():
            yield k
            yield from strings_in(v)
    elif isinstance(o, list):
        for v in o:
            yield from strings_in(v)


# ================================================================== expectations
# Hand-written from DESIGN.zh-CN.md and the scenario scripts; independent of the generator.
# Each state step is (from, to, lo_ms, hi_ms): the entry tick must fall inside [lo, hi].
EXPECT = {
    "s0_tour": dict(
        states=[("absent", "rest", 0, 0), ("rest", "listening", 2500, 2510), ("listening", "brewing", 7300, 7310),
                ("brewing", "releasing", 7900, 7910), ("releasing", "speaking", 8200, 8210),
                ("speaking", "interrupted", 12200, 12210), ("interrupted", "listening", 12900, 12910),
                ("listening", "thinking", 16100, 16110), ("thinking", "rest", 18600, 18610)],
        overlays=[("orient", 21500, 21510)], rejected=[], mods=[]),
    "s1_quiet_copresence": dict(states=[("absent", "rest", 0, 0)], overlays=[], rejected=[], mods=[]),
    "s2_user_talks_she_listens": dict(
        states=[("absent", "rest", 0, 0), ("rest", "listening", 4000, 4010), ("listening", "thinking", 13100, 13110),
                ("thinking", "rest", 16500, 16510)], overlays=[], rejected=[], mods=[]),
    "s3_l17_brew_l88_release": dict(
        states=[("absent", "rest", 0, 0), ("rest", "listening", 3000, 3010), ("listening", "brewing", 9700, 9710),
                ("brewing", "releasing", 10400, 10410), ("releasing", "speaking", 10750, 10760),
                ("speaking", "rest", 17350, 17370)], overlays=[], rejected=[], mods=[]),
    "s4_interrupted_mid_sentence": dict(
        states=[("absent", "rest", 0, 0), ("rest", "listening", 1000, 1010), ("listening", "brewing", 2900, 2910),
                ("brewing", "releasing", 3300, 3310), ("releasing", "speaking", 3600, 3610),
                ("speaking", "interrupted", 6220, 6230), ("interrupted", "listening", 6920, 6940),
                ("listening", "thinking", 11000, 11010), ("thinking", "rest", 13000, 13010)],
        overlays=[], rejected=[], mods=[]),
    "s5_peripheral_motion": dict(
        states=[("absent", "rest", 0, 0)],
        overlays=[("orient", 8000, 8010), ("stir", 40000, 40010), ("orient", 41600, 41610)],
        rejected=[("weak", 20000, 20010), ("self", 26000, 26010), ("no_point", 30000, 30010)],
        mods=[("eyes_closed", True, 34000, 34010), ("eyes_closed", False, 41400, 41410)]),
    "s6_heat_fatigue": dict(
        states=[("absent", "rest", 0, 0)], overlays=[("glance_suppressed:fatigue", 103000, 103010)], rejected=[],
        mods=[("fatigue", True, 61000, 61010), ("fatigue", False, 151000, 151010)]),
    "s7_boredom_glance": dict(states=[("absent", "rest", 0, 0)], overlays=[("glance", 57000, 57010)], rejected=[], mods=[]),
    "s8_stale_offline": dict(
        states=[("absent", "rest", 0, 0), ("rest", "absent", 44500, 45500), ("absent", "rest", 52000, 52010)],
        overlays=[], rejected=[],
        mods=[("blind", True, 20000, 20010), ("deaf", True, 22000, 23600), ("blind", False, 52000, 52010),
              ("deaf", False, 52000, 52010)]),
    # Stale events must not act: the L88 verdict made at 4 s while the person still spoke is void after
    # their turn ends (no release at 6.5 s); the late duplicate interrupt at 11.7 s predates the playback
    # that starts at 12 s (no cut); a short turn thinks for at most 5 s (the bridge's SHORT_THINK_S).
    "s9_stale_events": dict(
        states=[("absent", "rest", 0, 0), ("rest", "listening", 2000, 2010), ("listening", "brewing", 6500, 6510),
                ("brewing", "rest", 8000, 8010), ("rest", "releasing", 9000, 9010), ("releasing", "speaking", 9300, 9310),
                ("speaking", "rest", 11450, 11470), ("rest", "releasing", 11800, 11810),
                ("releasing", "speaking", 12000, 12010), ("speaking", "rest", 14950, 14970),
                ("rest", "listening", 15500, 15510), ("listening", "thinking", 16300, 16310),
                ("thinking", "rest", 21300, 21310)],
        overlays=[], rejected=[], mods=[]),
}


def user_segments(recs, speech_max_ms):
    """Intervals in which the person is heard speaking, from the records alone (not from the engine):
    from speech_start (when she is not sounding) or speech_sustained, to the next verdict."""
    segs, start, open_ = [], None, False
    for r in recs:
        if r["rec"] != "edge":
            continue
        ev, t = r.get("ev"), r["t_ms"]
        if ev == "speech_start":
            open_, start = True, (t if r.get("playing") is not True else None)
        elif ev == "speech_sustained":
            if not open_:
                open_ = True
            if start is None:
                start = t
        elif ev == "verdict" and open_:
            if start is not None:
                segs.append((start, min(t, start + speech_max_ms)))
            open_, start = False, None
    if open_ and start is not None:
        segs.append((start, start + speech_max_ms))
    return segs


def l88_says(r, margin_min):
    sc, lb = r.get("scores"), r.get("labels")
    if not isinstance(sc, list) or not isinstance(lb, list) or len(sc) != len(lb) or len(sc) < 2:
        return None
    top = max(range(len(sc)), key=lambda i: (sc[i], -i))
    second = max(sc[i] for i in range(len(sc)) if i != top)
    return lb[top] if sc[top] - second >= margin_min else "uncertain"


def record_evidence_violations(states, recs, P):
    """Checks every releasing and interrupted entry against the records, independently of the engine:
    a release needs an L88 'respond' made after the person's last speech and within 3 s; a cut needs an
    interrupt (or a cut playback receipt) within 500 ms that is newer than the latest play_start."""
    segs = user_segments(recs, P["speech_max_ms"])
    bad = []
    for e in states:
        T = e["T"]
        if e["to"] == "releasing":
            ok = False
            for r in recs:
                if r["rec"] == "readout" and r.get("name") == "L88" and r.get("status") == "fresh" \
                        and T - 3000 <= r["t_ms"] <= T and l88_says(r, P["l88_margin"]) == "respond":
                    inside = any(a <= r["t_ms"] < b for a, b in segs)
                    later = any(r["t_ms"] < a <= T for a, _b in segs)
                    ok = ok or not (inside or later)
            if not ok:
                bad.append("releasing@%d without an L88 respond newer than the person's speech" % T)
        if e["to"] == "interrupted":
            starts = [r["t_ms"] for r in recs if r["rec"] == "edge" and r.get("ev") == "play_start"
                      and is_int(r.get("utt")) and r["utt"] >= 0 and r["t_ms"] <= T]
            last_start = max(starts) if starts else -math.inf
            cuts = [r["t_ms"] for r in recs if r["rec"] == "edge" and T - 500 <= r["t_ms"] <= T and (
                (r.get("ev") == "act" and r.get("act") == "interrupt")
                or (r.get("ev") == "playback" and r.get("interrupted_by") == "speech_to_her"))]
            if not any(c > last_start for c in cuts):
                bad.append("interrupted@%d without an interrupt newer than the playback it cut" % T)
    return bad


def check_expectations(name, eng):
    exp = EXPECT[name]
    states = [e for e in eng.log if e["kind"] == "state"]
    seq = [(e["from"], e["to"]) for e in states]
    want = [(a, b) for a, b, _lo, _hi in exp["states"]]
    check(seq == want, "state sequence", " > ".join([want[0][0]] + [b for _a, b in want]) if seq == want
          else "got " + " > ".join([s[0] for s in seq[:1]] + [s[1] for s in seq]))
    if seq == want:
        bad = [(e["to"], e["T"], lo, hi) for e, (_a, _b, lo, hi) in zip(states, exp["states"]) if not lo <= e["T"] <= hi]
        check(not bad, "state entry times inside their windows", "; ".join("%s@%d not in [%d,%d]" % x for x in bad))
    ovs = [e for e in eng.log if e["kind"] == "overlay" and e["name"] != "orient_rejected"]
    got = [(e["name"] + (":" + e["reason"] if e.get("reason") else ""), e["T"]) for e in ovs]
    ok = len(got) == len(exp["overlays"]) and all(g[0] == w[0] and w[1] <= g[1] <= w[2] for g, w in zip(got, exp["overlays"]))
    check(ok, "overlays (orient/glance/stir/suppressed)", ", ".join("%s@%d" % g for g in got) or "none")
    rej = [(e["reason"], e["T"]) for e in eng.log if e["kind"] == "overlay" and e["name"] == "orient_rejected"]
    ok = len(rej) == len(exp["rejected"]) and all(g[0] == w[0] and w[1] <= g[1] <= w[2] for g, w in zip(rej, exp["rejected"]))
    check(ok, "rejected orienting events with their reasons", ", ".join("%s@%d" % g for g in rej) or "none")
    mods = [(e["name"], e["on"], e["T"]) for e in eng.log if e["kind"] == "mod"]
    ok = len(mods) == len(exp["mods"]) and all(g[0] == w[0] and g[1] == w[1] and w[2] <= g[2] <= w[3] for g, w in zip(mods, exp["mods"]))
    check(ok, "modifier switches", ", ".join("%s %s@%d" % (n, "on" if o else "off", t) for n, o, t in mods) or "none")


def check_regression_sensitivity(table, R):
    """The table as it was before the review fixes (no invalidation, no T11 guard, no short-think timeout)
    must fail s9 and its record checks; otherwise s9 tests nothing."""
    old = json.loads(json.dumps(table))
    old.pop("invalidated_by", None)
    old["transitions"] = [t for t in old["transitions"] if t["id"] != "T22a_short_think_timeout"]
    for t in old["transitions"]:
        if t["id"] == "T11_release":
            t["when"] = {"pending": ["l88_respond", 3000]}
    header, recs, _raw, _text, _rm = load_stream(os.path.join(SIM, "s9_stale_events.ndjson"), R)
    eng = Engine(old, recs)
    eng.step_to(header["duration_ms"])
    states = [e for e in eng.log if e["kind"] == "state"]
    seq = [(e["from"], e["to"]) for e in states]
    want = [(a, b) for a, b, _lo, _hi in EXPECT["s9_stale_events"]["states"]]
    rv = record_evidence_violations(states, recs, old["params"])
    check(seq != want and len(rv) >= 2, "s9 and the record checks catch the pre-fix table",
          "pre-fix run: " + "; ".join(rv))


def check_allowlist(table, schema, js_hostile):
    R, D = table["renderable"], schema["$defs"]
    say("allow-list of renderable fields (presence-transitions-v0.json: renderable)")
    check(set(R["probe"]) == set(D["probe"]["properties"]), "probe allow-list equals the schema's probe fields")
    dropped = sorted(set(D["header"]["properties"]) - set(R["header"]))
    check(set(R["header"]) <= set(D["header"]["properties"]), "header allow-list is inside the schema",
          "never rendered, dropped on parse: " + ", ".join(dropped))
    bad = []
    for branch in D["edge"]["oneOf"]:
        evp = branch["properties"]["ev"]
        for ev in ([evp["const"]] if "const" in evp else evp["enum"]):
            keys = set(R["edge"]["*"]) | set(R["edge"].get(ev, {}))
            if ev not in R["edge"] or keys != set(branch["properties"]):
                bad.append(ev)
    for branch in D["readout"]["oneOf"]:
        np = branch["properties"]["name"]
        for nm in ([np["const"]] if "const" in np else np["enum"]):
            if set(R["readout"]["*"]) | set(R["readout"].get(nm, {})) != set(branch["properties"]):
                bad.append(nm)
    body = set()
    for k in ("body_margin", "body_throttled", "body_unknown"):
        for v in D[k].get("oneOf", [D[k]]):
            body |= set(D[v["$ref"].split("/")[-1]]["properties"]) if "$ref" in v else set(v["properties"])
    if set(R["objects"]["body_value"]) != body:
        bad.append("body_value")
    check(not bad, "every edge event, readout and body value: allow-list fields equal the schema's", ", ".join(bad))
    survivors, removed, dropped_recs = [], 0, 0
    for o in HOSTILE:
        c = json.loads(json.dumps(o))
        spec = spec_for(c, R)
        if spec is None:
            dropped_recs += 1
            continue
        removed += sanitize(c, spec, R)
        survivors.append(c)
    unsafe = [s for s in strings_in(survivors) if not SAFE_STRING.fullmatch(s)]
    check(not unsafe and dropped_recs == 1 and removed >= 9,
          "hostile lines: every word-bearing field stripped, unknown record kinds dropped",
          "%d fields stripped, %d record dropped; unsafe left: %s" % (removed, dropped_recs, unsafe or "none"))
    if js_hostile is None:
        not_run("allow-list parity with presence-core.js", "node not run")
    else:
        same = json.dumps(js_hostile["records"], sort_keys=True) == json.dumps(survivors, sort_keys=True)
        check(same and js_hostile["guarded"] == removed and js_hostile["dropped"] == dropped_recs,
              "presence-core.js strips exactly the same fields from the hostile lines",
              "js stripped %d, dropped %d" % (js_hostile["guarded"], js_hostile["dropped"]))


def check_invariants(name, eng, recs, duration):
    P = eng.P
    enters = [x for x in eng.trace if x[1] == "enter"]
    bad = []
    for T, _k, info in enters:
        s, snap = info["state"], info["snap"]
        if s == "speaking":
            ps = snap["ev"].get("play_start")
            if not (snap["her_playing"] and ps is not None and T - ps <= 1000):
                bad.append("speaking@%d without actual playback" % T)
        if s == "brewing":
            if snap["l17_avail"] not in ("fresh", "stale") or snap["l17"] is None or snap["l17"] < P["l17_on"]:
                bad.append("brewing@%d without a high L17" % T)
    check(not bad, "speaking only on actual playback, brewing only with a high L17", "; ".join(bad))
    states = [e for e in eng.log if e["kind"] == "state"]
    rv = record_evidence_violations(states, recs, P)
    check(not rv, "every release has an L88 newer than the person's speech, every cut an interrupt newer than its playback "
          "(checked from the records, not the engine)", "; ".join(rv))
    # Self-caused, camera-motion and pointless events never orient.
    leaked = [T for T, k, r in eng.trace if k == "orient" and (r.get("selfCaused") is True or r.get("cameraMotion") is True or not r.get("point"))]
    check(not leaked, "no orienting from self-caused, camera-motion or point-free events")
    glances = [x for x in eng.trace if x[1] == "glance"]
    check(len(glances) <= 1 and all(not g[2]["fatigue"] for g in glances),
          "at most one exploratory glance, never under heat pressure", "%d glance(s)" % len(glances))
    # Zero input returns to rest (ADR-0002 Phase 2.5: bounded, returns to rest, perturbations decay).
    final = eng.sm["state"]
    check(final == "rest", "final state is rest once input stops", final)
    # Dwell floor: no state other than absent is left within 10 ms of entry.
    times = [x[0] for x in enters]
    short = [(enters[i][2]["state"], times[i + 1] - times[i]) for i in range(len(times) - 1)
             if times[i + 1] - times[i] < 10 and enters[i + 1][2]["state"] != "absent"]
    check(not short, "no zero-dwell flicker between states", str(short))


# ============================================================ the 44 action units
# Edge avatar v0 at a8a80a5 (docs/edge-avatar-v0-20261112.md): 44 channels by region. The design
# must drive exactly these and invent none.
EDGE_AUS = ("AU1_L AU1_R AU2_L AU2_R AU4_L AU4_R AU5_L AU5_R AU6_L AU6_R AU7_L AU7_R AU41_L AU41_R AU43_L AU43_R "
            "AU9 AU10 AU12_L AU12_R AU14_L AU14_R AU15_L AU15_R AU16 AU17 AU18 AU20_L AU20_R AU22 AU23 AU24 AU25 "
            "AU26 AU27 AU34 H_TURN H_UPDN H_TILT E_X E_Y BLUSH SWEAT PRESENCE").split()


def check_au_mapping(table):
    say("mapping onto the edge avatar's 44 action units")
    grouped = [a for g in table["dynamics"]["groups"].values() for a in g["aus"]]
    check(len(EDGE_AUS) == 44 and len(set(EDGE_AUS)) == 44, "reference list has 44 distinct AUs")
    check(sorted(grouped + ["E_X", "E_Y"]) == sorted(EDGE_AUS) and len(grouped) == len(set(grouped)),
          "dynamics groups + gaze cover exactly the 44 edge AUs, each once", "%d grouped + E_X, E_Y" % len(grouped))
    used = set()
    for s in table["states"].values():
        used |= set(s.get("au", {}))
    used |= set(table["modifiers"]["fatigue"]["au_per_f"]) | set(table["modifiers"]["eyes_closed"]["au_set"])
    for o in table["overlays"].values():
        used |= set(o.get("au_add", {}))
    for k in table["programs"]["swallow"]["keys"]:
        used |= set(k["au"])
    stray = sorted(used - set(EDGE_AUS))
    check(not stray, "every AU the design drives exists on the edge avatar", ", ".join(stray) or "%d used" % len(used))


# ===================================================================== dynamics
def spring_step(hz, zeta, h, seconds=3.0):
    w = 2 * math.pi * hz
    x = v = 0.0
    xs = []
    for _ in range(int(seconds / h)):
        v += (w * w * (1.0 - x) - 2 * zeta * w * v) * h
        x += v * h
        xs.append(x)
    return xs


def settle_ms(xs, h, band=0.02):
    last = 0
    for i, x in enumerate(xs):
        if abs(x - 1.0) > band:
            last = i + 1
    return last * h * 1000


def check_dynamics(table):
    D = table["dynamics"]
    h = D["integrator"]["h_s"]
    say("dynamics (the same semi-implicit Euler step the pages use, h = %.4f s)" % h)
    for g, spec in D["groups"].items():
        xs = spring_step(spec["hz"], spec["zeta"], h)
        ov = max(0.0, max(xs) - 1.0)
        st = settle_ms(xs, h)
        check(ov <= spec["max_overshoot"] + 1e-9 and st <= spec["max_settle_ms"],
              "AU group %-5s %.1f Hz zeta %.2f" % (g, spec["hz"], spec["zeta"]),
              "overshoot %.2f%% (max %.1f%%), 2%% settling %.0f ms (max %d)" % (100 * ov, 100 * spec["max_overshoot"], st, spec["max_settle_ms"]))
    if "interrupt_hz" in D["groups"]["jaw"]:
        xs = spring_step(D["groups"]["jaw"]["interrupt_hz"], 1.0, h, 1.0)
        t90 = next(i for i, x in enumerate(xs) if x >= 0.9) * h * 1000
        check(t90 <= 80, "jaw closes 90% within 80 ms when she is cut off", "%.0f ms" % t90)
    gl, orl = D["glance"]["latency_ms"], D["orient"]["latency_ms"]
    check(gl[0] >= orl[0] and gl[1] >= orl[1], "voluntary glance launches no earlier than reflexive orienting",
          "glance %d-%d ms, orient %d-%d ms" % (gl[0], gl[1], orl[0], orl[1]))
    S = D["saccade"]
    rows, ok = [], True
    for A in (0.3, 1, 2, 5, 10, 20, 30, 40):
        Dms = S["main_seq_ms_per_deg"] * A + S["main_seq_ms_offset"]
        w = S["tau90"] / (Dms / 1000.0)
        z = S["zeta"]
        x = v = 0.0
        peak = 0.0
        t90 = None
        xmax = 0.0
        hh = 1 / 4000.0
        for i in range(int(0.6 / hh)):
            v += (w * w * (A - x) - 2 * z * w * v) * hh
            x += v * hh
            peak = max(peak, v)
            xmax = max(xmax, x)
            if t90 is None and x >= 0.9 * A:
                t90 = (i + 1) * hh * 1000
        over = (xmax - A) / A
        rows.append("%4.1f deg: D %.0f ms, t90 %.0f ms, peak %.0f deg/s, overshoot %.1f%%" % (A, Dms, t90, peak, 100 * over))
        ok &= abs(t90 - Dms) <= 0.15 * Dms and 0.03 <= over <= 0.06
        if 5 <= A <= 40:
            ok &= 150 <= peak <= 700
    check(ok, "saccade model: t90 matches the main sequence D = 2.2*A + 21 ms, 3-6% glissade, peak 150-700 deg/s")
    for r in rows:
        say("      " + r)
    lum = D["luminance"]
    fc = 1 / (2 * math.pi * lum["frame_follow_tau_s"])
    check(fc < lum["max_flash_hz"] and lum["presence_fade_hz"] < lum["max_flash_hz"],
          "luminance-carrying parameters stay below 3 Hz", "frame follow -3 dB at %.2f Hz, presence fade %.2f Hz" % (fc, lum["presence_fade_hz"]))
    bands = table["scope"]["tremor_bands_hz"]
    check(max(bands) < lum["max_flash_hz"], "scope micro-tremor bands below 3 Hz", str(bands))
    # beam brightness follows beam speed; a ringing orbit centre modulates speed at twice its frequency
    check(2 * table["scope"]["orbit_hz"] <= lum["max_flash_hz"], "scope orbit-centre spring cannot modulate beam brightness above 3 Hz",
          "%.1f Hz natural frequency" % table["scope"]["orbit_hz"])
    glow = min(s["glow_tau_s"] for s in table["scope"]["states"].values())
    check(glow >= 0.2, "phosphor afterglow time constants >= 0.2 s (no strobing trails)", "min %.2f s" % glow)
    B = D["blink"]
    total = B["close_ms"] + B["hold_ms"] + B["open_ms"]
    check(100 <= total <= 400 and B["close_ms"] < B["open_ms"], "blink kinematics in the human range, closing faster than opening",
          "%d+%d+%d = %d ms" % (B["close_ms"], B["hold_ms"], B["open_ms"], total))


# ===================================================================== node part
NODE_DRIVER = r"""
const fs = require('fs'), path = require('path'), vm = require('vm');
const [coreText, tablePath, simDir, hostilePath] = [fs.readFileSync(process.argv[2], 'utf8'), process.argv[3], process.argv[4], process.argv[5]];
vm.runInThisContext(coreText, { filename: 'presence-core.js' });
const core = globalThis.PresenceCore, table = JSON.parse(fs.readFileSync(tablePath, 'utf8'));
const out = { scenarios: {}, soak: {} };
const hp = core.parseNdjson(fs.readFileSync(hostilePath, 'utf8'), table.renderable);
out.hostile = { records: hp.records, guarded: hp.guarded, dropped: hp.dropped };
for (const f of fs.readdirSync(simDir).filter(x => x.endsWith('.ndjson')).sort()) {
  const p = core.parseNdjson(fs.readFileSync(path.join(simDir, f), 'utf8'), table.renderable);
  const name = f.replace(/\.ndjson$/, '');
  const plain = core.simulate(table, p.records, { end_ms: p.header.duration_ms });
  const mot = core.simulate(table, p.records, { end_ms: p.header.duration_ms, motion: true, seed: 7, sample_hz: 60 });
  out.scenarios[name] = { log: plain.log, motion_log: mot.log, events: mot.events, samples: mot.samples,
    au_raw_range: mot.au_raw_range, errors: p.errors, guarded: p.guarded };
}
const cfgs = { rest: {state:'rest'}, listening: {state:'listening', mic:'speech'}, thinking: {state:'thinking'},
  speaking: {state:'speaking', ref:'speech'}, fatigue: {state:'rest', f: 1.0}, brewing: {state:'brewing'} };
for (const k of Object.keys(cfgs)) {
  const r = core.soak(table, 11, Object.assign({ seconds: 600 }, cfgs[k]));
  out.soak[k] = { events: r.events.filter(e => e.type === 'blink' || e.type === 'saccade' || e.type === 'saccade_end'), seconds: r.seconds, au_raw_range: r.au_raw_range };
}
process.stdout.write(JSON.stringify(out));
"""


def run_node(node):
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        drv = os.path.join(tmp, "drive.cjs")
        with open(drv, "w", encoding="utf-8") as f:
            f.write(NODE_DRIVER)
        hostile = os.path.join(tmp, "hostile.ndjson")
        with open(hostile, "w", encoding="utf-8", newline="\n") as f:
            f.write("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in HOSTILE))
        res = subprocess.run([node, drv, CORE_PATH, TABLE_PATH, SIM, hostile], capture_output=True, timeout=900)
    if res.returncode != 0:
        raise RuntimeError(res.stderr.decode("utf-8", "replace")[-2000:])
    return json.loads(res.stdout.decode("utf-8"))


def blink_window_max(ts):
    best = 0
    j = 0
    for i in range(len(ts)):
        while ts[i] - ts[j] >= 1.0:
            j += 1
        best = max(best, i - j + 1)
    return best


def check_motion(name, data, table):
    ev, samples = data["events"], data["samples"]
    lo, hi = data["au_raw_range"]
    check(lo >= -0.05 and hi <= 1.05, "AU amplitudes bounded (raw spring range)", "[%.4f, %.4f]" % (lo, hi))
    blinks = [e["t"] for e in ev if e["type"] == "blink"]
    check(blink_window_max(blinks) <= 2, "never more than 2 blinks in any 1 s window", "%d blinks" % len(blinks))
    starts = [e for e in ev if e["type"] == "overlay_start"]
    for e in starts:
        if e["name"] == "orient":
            lat = e["t"] * 1000 - (e["logT"] - e["age"])
            check(170 <= lat <= 265, "orienting saccade %.0f ms after the motion's detection-support start" % lat,
                  "design 180-240 ms + tick and step quantization")
    entered = {}
    for e in ev:
        if e["type"] == "enter":
            entered.setdefault(e["state"], []).append(e["t"])
    if name in ("s4_interrupted_mid_sentence", "s0_tour"):
        t0 = entered.get("interrupted", [None])[0]
        if check(t0 is not None, "motion layer entered the cut-off transient"):
            closed = next((s["t"] for s in samples if s["t"] >= t0 and s["AU25"] < 0.06), None)
            check(closed is not None and closed - t0 <= 0.15, "jaw closed (AU25 < 0.06) within 150 ms of the cut",
                  "%.0f ms" % ((closed - t0) * 1000) if closed is not None else "never")
            catch = [e for e in ev if e["type"] == "breath" and e["name"] == "catch"]
            check(bool(catch) and abs(catch[0]["t"] - t0) < 0.02, "catch-breath program starts with the cut")
            press = max((s["AU24"] for s in samples if t0 <= s["t"] <= t0 + 0.6), default=0)
            check(press >= 0.35, "lips press (AU24) while the half sentence is swallowed", "peak %.2f" % press)
            contact = next((e for e in ev if e["type"] == "saccade" and e["kind"] == "contact" and e["t"] >= t0), None)
            if contact is not None:
                d = (contact["t"] - t0) * 1000
                check(140 <= d <= 240, "gaze returns to the interrupter %.0f ms after the cut" % d, "design 150-220 ms")
            else:
                check(True, "gaze already on the interrupter at the cut (no contact saccade needed)")
            rel = [s for s in samples if t0 + 0.7 <= s["t"] <= t0 + 1.4]
            if rel:
                check(max(s["breath"] for s in rel[:5]) > min(s["breath"] for s in rel), "held breath is released after the hold")
    if name == "s3_l17_brew_l88_release":
        tr = entered.get("releasing", [None])[0]
        inh = [e for e in ev if e["type"] == "breath" and e["name"] == "pre_speech_inhale"]
        check(tr is not None and bool(inh) and abs(inh[0]["t"] - tr) < 0.02, "pre-speech inhale starts with the L88 release")
        sp = [s for s in samples if s["state"] == "speaking"]
        if len(sp) > 30:
            xs, ys = [s["AU25"] for s in sp], [s["env_ref"] for s in sp]
            mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
            cov = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
            vx = math.sqrt(sum((a - mx) ** 2 for a in xs))
            vy = math.sqrt(sum((b - my) ** 2 for b in ys))
            r = cov / (vx * vy) if vx > 0 and vy > 0 else 0
            check(r > 0.7, "jaw follows her own voice envelope while speaking", "r = %.2f" % r)
        before = [s for s in samples if s["state"] != "speaking" and s["t"] < 10.74]
        check(max((s["AU26"] for s in before), default=0) < 0.06, "no speaking mouth before the actual playback starts")
    if name == "s5_peripheral_motion":
        closed = [e for e in ev if e["type"] == "blink" and 34.05 <= e["t"] <= 41.40]
        check(not closed, "no blinks while her eyes are closed", "%d" % len(closed))
        sac = [e for e in ev if e["type"] == "saccade" and 34.6 <= e["t"] <= 41.40]
        check(not sac, "no saccades while her eyes are closed", "%d" % len(sac))
        lids = [s["AU43_L"] for s in samples if 35.5 <= s["t"] <= 41.3]
        check(bool(lids) and min(lids) > 0.95, "lids stay shut during the closed-eye stir")
    if name == "s7_boredom_glance":
        g = [e for e in starts if e["name"] == "glance"]
        check(len(g) == 1, "exactly one exploratory glance is executed", "%d" % len(g))
    if name == "s8_stale_offline":
        ta = entered.get("absent", [])
        ta = [t for t in ta if t > 1]
        if check(bool(ta), "motion layer saw the link loss"):
            after = [s["presence"] for s in samples if ta[0] + 3.0 <= s["t"] <= ta[0] + 6.0]
            check(bool(after) and max(after) < 0.05, "face fades to the flat line (PRESENCE < 0.05) within 3 s of absence")
        back = [s["presence"] for s in samples if 55.5 <= s["t"] <= 58]
        check(bool(back) and min(back) > 0.95, "face returns within 3.5 s of the link coming back")


def check_soak(soak):
    say("motion statistics from 10-minute fixed-state runs of presence-core.js")
    stats = {}
    for k, d in soak.items():
        ev, sec = d["events"], d["seconds"]
        bl = [e for e in ev if e["type"] == "blink"]
        micro = [e for e in ev if e["type"] == "saccade" and e["kind"] == "micro"]
        sacs = sorted(e["t"] for e in ev if e["type"] == "saccade")
        iv = sorted(sacs[i] - sacs[i - 1] for i in range(1, len(sacs)))
        stats[k] = dict(bpm=len(bl) / sec * 60, dur=sum(e["dur"] for e in bl) / max(1, len(bl)) * 1000,
                        micro=len(micro) / sec, med_iv=iv[len(iv) // 2] * 1000 if iv else None,
                        win=blink_window_max([e["t"] for e in bl]),
                        pv=[(e["A"], e["peakV"]) for e in ev if e["type"] == "saccade_end" and e["kind"] != "micro" and 4 <= e["A"] <= 40],
                        raw=d["au_raw_range"])
        s = stats[k]
        say("      %-9s blinks %.1f/min, mean blink %.0f ms, microsaccades %.2f/s, median inter-saccade %s ms, max blinks/1 s %d"
            % (k, s["bpm"], s["dur"], s["micro"], "%.0f" % s["med_iv"] if s["med_iv"] else "-", s["win"]))
    r, li, th, sp, fa = stats["rest"], stats["listening"], stats["thinking"], stats["speaking"], stats["fatigue"]
    check(12 <= r["bpm"] <= 22, "rest blink rate 12-22/min (Bentivoglio 1997: ~17/min at rest)", "%.1f" % r["bpm"])
    check(5 <= li["bpm"] <= 14 and li["bpm"] < r["bpm"], "listening to speech lowers the blink rate", "%.1f" % li["bpm"])
    check(15 <= th["bpm"] <= 30 and th["bpm"] > r["bpm"], "thinking silence raises it", "%.1f" % th["bpm"])
    check(18 <= sp["bpm"] <= 34 and sp["bpm"] > r["bpm"], "speaking raises it (~26/min in conversation)", "%.1f" % sp["bpm"])
    check(fa["bpm"] > r["bpm"] and fa["dur"] >= 1.3 * r["dur"], "heat fatigue: more and longer blinks",
          "%.1f/min, %.0f ms vs %.0f ms" % (fa["bpm"], fa["dur"], r["dur"]))
    check(200 <= r["dur"] <= 350, "spontaneous blink lasts 200-350 ms", "%.0f ms" % r["dur"])
    check(1.0 <= r["micro"] <= 2.0 and li["micro"] < r["micro"],
          "microsaccades 1-2/s at rest (Martinez-Conde 2004), fewer in focused listening",
          "%.2f vs %.2f /s" % (r["micro"], li["micro"]))
    check(r["med_iv"] is not None and 250 <= r["med_iv"] <= 700, "rest fixation intervals 250-700 ms", "%.0f ms" % (r["med_iv"] or -1))
    check(all(s["win"] <= 2 for s in stats.values()), "never more than 2 blinks in any second (all states)")
    pv = [p for k, s in stats.items() if k != "fatigue" for p in s["pv"] if p[0] >= 5]
    okv = bool(pv) and all(150 <= v <= 700 for _a, v in pv)
    small_r = [v / a for a, v in stats["rest"]["pv"] if 4 <= a <= 8]
    small_f = [v / a for a, v in stats["fatigue"]["pv"] if 4 <= a <= 8]
    if small_r and small_f:
        ratio = (sum(small_f) / len(small_f)) / (sum(small_r) / len(small_r))
        check(ratio <= 0.9, "heat fatigue slows saccades (peak velocity per degree, 4-8 deg)", "ratio %.2f" % ratio)
    else:
        check(False, "heat fatigue slows saccades", "no 4-8 deg saccades to compare")
    if len(pv) > 3:
        xs, ys = [a for a, _v in pv], [v for _a, v in pv]
        mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
        cov = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
        rr = cov / math.sqrt(sum((a - mx) ** 2 for a in xs) * sum((b - my) ** 2 for b in ys))
    else:
        rr = 0
    check(okv and rr > 0.7, "peak gaze velocity 150-700 deg/s and rising with amplitude (main sequence)",
          "%d saccades, r = %.2f" % (len(pv), rr))
    check(all(-0.05 <= s["raw"][0] and s["raw"][1] <= 1.05 for s in stats.values()), "AU springs stay inside [-0.05, 1.05]")


# ===================================================================== embeds
MARK = re.compile(r"<!--BEGIN:(?P<name>[a-z-]+)-->\s*<script[^>]*>(?P<body>.*?)</script>\s*<!--END:(?P=name)-->", re.S)


def check_embeds(table_text):
    with open(CORE_PATH, "r", encoding="utf-8", newline="") as f:
        core = f.read()
    with open(os.path.join(SIM, "s0_tour.ndjson"), "r", encoding="utf-8", newline="") as f:
        tour = f.read()
    for page in PAGES:
        path = os.path.join(HERE, page)
        if not os.path.exists(path):
            check(False, "%s exists" % page)
            continue
        with open(path, "r", encoding="utf-8", newline="") as f:
            html = f.read()
        blocks = {m.group("name"): m.group("body") for m in MARK.finditer(html)}
        check(blocks.get("presence-core", "").strip("\n") == core.strip("\n"), "%s embeds presence-core.js verbatim" % page)
        try:
            same = json.loads(blocks.get("presence-transitions", "null")) == json.loads(table_text)
        except ValueError:
            same = False
        check(same, "%s embeds the same transition table" % page)
        check(blocks.get("default-scenario", "").strip("\n") == tour.strip("\n"), "%s embeds sim/s0_tour.ndjson byte for byte" % page)
        net = re.findall(r"(?:https?:)?//[A-Za-z0-9.-]+\.[A-Za-z]{2,}", html)
        check(not net, "%s loads nothing from the network" % page, ", ".join(sorted(set(net))[:5]))
        check("description_zh" not in html.replace(blocks.get("default-scenario", ""), ""),
              "%s never renders the scenario description" % page)


# ======================================================================= main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="also write this report to a UTF-8 file")
    ap.add_argument("--no-node", action="store_true")
    a = ap.parse_args(argv)
    with open(TABLE_PATH, "r", encoding="utf-8") as f:
        table_text = f.read()
    table = json.loads(table_text)
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        schema = json.load(f)
    val = Validator(schema)
    R = table["renderable"]
    say("presence-telemetry check: table %s, tick %d ms" % (table["version"], table["tick_ms"]))
    gen = subprocess.run([sys.executable, "-I", os.path.join(HERE, "gen_sim_stream.py"), "--check"], capture_output=True)
    out = gen.stdout.decode("utf-8", "replace")
    check(gen.returncode == 0 and "DIFF" not in out, "generator is deterministic (regenerated streams equal the files)",
          "%d files" % out.count("SAME"))
    names = sorted(n[:-7] for n in os.listdir(SIM) if n.endswith(".ndjson"))
    check(set(names) == set(EXPECT), "every scenario has expectations", ", ".join(names))
    py_logs = {}
    for name in names:
        say("")
        say("scenario %s" % name)
        header, recs, raw, _text, removed = load_stream(os.path.join(SIM, name + ".ndjson"), R)
        errs = []
        for i, o in enumerate(raw):
            e = val.errors(o, val.root)
            if e:
                errs.append("line %d: %s" % (i + 1, e[0]))
        check(not errs, "all %d lines valid against presence-telemetry-v0.schema.json" % len(raw), "; ".join(errs[:3]))
        check(raw and raw[0].get("rec") == "header" and header.get("synthetic") is True, "header first, marked synthetic")
        order = all(raw[i]["t_ms"] <= raw[i + 1]["t_ms"] for i in range(1, len(raw) - 1))
        check(order, "t_ms never decreases")
        check(removed == 0, "every field of every record is on the allow-list (nothing stripped)", "%d stripped" % removed)
        unb = {r.get("name") for r in recs if r["rec"] == "readout"}
        check(all(r.get("binding") == "UNBOUND" for r in recs if r["rec"] == "readout"),
              "L17/L88/B readouts flagged UNBOUND", ",".join(sorted(x for x in unb if x)) or "none present")
        eng = Engine(table, recs)
        eng.step_to(header["duration_ms"])
        py_logs[name] = [log_line(e) for e in eng.log]
        for line in py_logs[name]:
            say("      " + line)
        check_expectations(name, eng)
        check_invariants(name, eng, recs, header["duration_ms"])
    say("")
    say("regression sensitivity")
    check_regression_sensitivity(table, R)
    say("")
    check_dynamics(table)
    say("")
    check_au_mapping(table)
    say("")
    node = None if a.no_node else shutil.which("node")
    data = None
    if node is None:
        not_run("presence-core.js parity and motion checks", "node not found on PATH" if not a.no_node else "--no-node")
    else:
        ver = subprocess.run([node, "--version"], capture_output=True).stdout.decode().strip()
        say("node %s: running presence-core.js (the code both pages embed)" % ver)
        try:
            data = run_node(node)
        except Exception as e:  # noqa: BLE001 - report and continue
            check(False, "node run", str(e)[:300])
            data = None
        if data:
            for name in names:
                js = data["scenarios"][name]
                same = js["log"] == py_logs[name] and js["motion_log"] == py_logs[name]
                if not same:
                    diff = next((i for i, (x, y) in enumerate(zip(js["log"], py_logs[name])) if x != y), min(len(js["log"]), len(py_logs[name])))
                    detail = "first difference at entry %d: js %r py %r" % (diff, js["log"][diff:diff + 1], py_logs[name][diff:diff + 1])
                else:
                    detail = "%d entries" % len(js["log"])
                say("")
                say("scenario %s (presence-core.js)" % name)
                check(same, "JS engine log equals the Python interpreter's, with and without the motion layer", detail)
                check(not js["errors"] and js["guarded"] == 0, "page parser accepts every line, strips nothing")
                check_motion(name, js, table)
            say("")
            check_soak(data["soak"])
    say("")
    check_allowlist(table, schema, data["hostile"] if data else None)
    say("")
    check_embeds(table_text)
    say("")
    say("RESULT: %s  (%d passed, %d failed, %d not run)" % ("PASS" if COUNTS["FAIL"] == 0 else "FAIL",
                                                             COUNTS["PASS"], COUNTS["FAIL"], COUNTS["NOT_RUN"]))
    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(OUT) + "\n")
    return 0 if COUNTS["FAIL"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
