#!/usr/bin/env python3
"""Deterministic synthetic replay streams for presence-telemetry/0 (sim/*.ndjson).

Standard library only. Fixed seed. No device, network, model or real-session data.
Every stream is synthetic: THL1 probe weights, L17, L88 and B(t) are placeholders
(UNBOUND / SIMULATED) and must never be read as measurements of her.

Usage:  python -I gen_sim_stream.py [--out DIR] [--seed N] [--check]
  --check  regenerate in memory and compare with the files on disk (no writes).
"""
import argparse
import hashlib
import json
import math
import os
import random
import sys
import zlib

SCHEMA = "presence-telemetry/0"
GENERATOR = "gen_sim_stream.py"
GEN_VERSION = "0.1"
SEED = 20261121
CLOCK_DOMAIN = "7311"          # synthetic THL1 session clock-domain id (u64 as a decimal string)
EDGE_CLOCK = "edge-mono"
LABELS = ["listen", "silent", "respond"]   # research-branch action head order (hint only, UNBOUND)

PROBES = [
    {"id": "turn.p_end", "channel": "turn", "adapter": 3, "period_ms": 100, "weights": "SIMULATED",
     "meaning_zh": "模拟的话轮通道线性读出（权重未定义）"},
    {"id": "body.load", "channel": "body", "adapter": 2, "period_ms": 1000, "weights": "SIMULATED",
     "meaning_zh": "模拟的身体通道线性读出（权重未定义）"},
    {"id": "ambient.texture", "channel": "ambient", "adapter": 5, "period_ms": 256, "weights": "SIMULATED",
     "meaning_zh": "模拟的环境声纹理线性读出（权重未定义）"},
]
BINDINGS = {
    "lv": "BOUND", "edge_events": "BOUND", "body_summary": "BOUND", "visual": "BOUND",
    "thl1_probe": "BOUND_FORMAT_SIMULATED_WEIGHTS", "L17": "UNBOUND", "L88": "UNBOUND", "B": "UNBOUND",
}


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def smooth(u):
    u = clamp(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def frange(t0, t1, step):
    k = 0
    while True:
        t = t0 + k * step
        if t >= t1:
            return
        yield t
        k += 1


def in_ranges(t, ranges):
    return any(a <= t < b for a, b in ranges)


def scores_for(p_respond, split=0.7):
    """Logits whose softmax gives p_respond for 'respond' (listen/silent share the rest)."""
    p = clamp(p_respond, 1e-4, 1 - 1e-4)
    rest = 1 - p
    return [round(math.log(rest * split), 4), round(math.log(rest * (1 - split)), 4), round(math.log(p), 4)]


L88_SCORES = {"respond": [-1.2, -0.9, 1.6], "silent": [0.4, 1.5, -1.0], "listen": [1.4, 0.2, -0.8]}


class Scenario:
    def __init__(self, name, duration_ms, description_zh, seed):
        self.name = name
        self.dur = duration_ms
        self.desc = description_zh
        self.rng = random.Random((seed ^ zlib.crc32(name.encode("utf-8"))) & 0xFFFFFFFF)
        self.rows = []
        self.order = 0
        self.user = []        # (t0, t1, pauses)
        self.her = []         # (t0, t1_planned, pauses, cut_or_None)
        self.lv_off = []
        self.levels_off = []
        self.link_off = []
        self.l17 = None       # function t -> (status, p) or None
        self.b = None         # function t -> (status, value, glance) or None
        self.probe_status = {}   # probe id -> function t -> status
        self.probe_score = {}    # probe id -> function t -> score
        self.verdict_times = []  # a THL1 turn id advances after each ear verdict (synthetic)

    # ---------------------------------------------------------------- records
    def add(self, t, rec):
        rec = dict(rec)
        rec["t_ms"] = round(float(t), 1)
        self.rows.append((rec["t_ms"], self.order, rec))
        self.order += 1

    def edge(self, t, ev, **fields):
        rec = {"rec": "edge", "t_ms": 0, "ev": ev}
        rec.update(fields)
        self.add(t, rec)

    def readout(self, t, name, status, **fields):
        rec = {"rec": "readout", "t_ms": 0, "name": name, "binding": "UNBOUND", "status": status}
        rec.update(fields)
        self.add(t, rec)

    # ------------------------------------------------------------- scripting
    def user_speech(self, t0, t1, pauses=(), barge_in=False):
        self.user.append((t0, t1, list(pauses)))
        self.edge(t0, "speech_start", playing=bool(barge_in))
        self.edge(t0 + (180 if barge_in else 350), "speech_sustained")

    def her_speech(self, t0, t1, pauses=(), utt=1, cut=None, total_units=40):
        self.her.append((t0, t1, list(pauses), cut))
        self.edge(t0, "play_start", utt=utt)
        end = cut if cut is not None else t1
        self.edge(end, "play_end", utt=utt)
        played = total_units if cut is None else max(1, int(round(total_units * (cut - t0) / (t1 - t0))))
        self.edge(end + 20, "playback", played_units=played, total_units=total_units,
                  complete=cut is None, interrupted_by=None if cut is None else "speech_to_her")

    def verdict(self, t, kind):
        self.edge(t, "verdict", kind=kind)
        self.verdict_times.append(t)

    def l88(self, t, verdict):
        self.readout(t, "L88", "fresh", depth=88, labels=LABELS, scores=list(L88_SCORES[verdict]))

    def look(self, t, x, y, zoom, status="seen", why=None):
        self.edge(t, "look_result", status=status, why=why, gaze={"x": x, "y": y, "zoom": zoom})

    def sensory(self, t, state, frame_ready, why=None):
        self.edge(t, "sensory_status", state=state, frame_ready=frame_ready, why=why)

    def attention(self, t, cause, strength, point, self_caused=False, camera_motion=False, elapsed=100.0,
                  dynamics=False):
        f = {"cause": cause, "strength": strength, "point": point, "selfCaused": self_caused,
             "cameraMotion": camera_motion, "edge_elapsed_ms": elapsed}
        if dynamics:
            f["dynamicsVersion"] = "visual-dynamics/1"
        self.edge(t, "visual_attention", **f)

    def body(self, t, margin, throttled, cpu, gpu, cooling, limiting="cpu"):
        """Rows shaped like edge intero.py at a8a80a5: thermal_margin_c carries its limiting class,
        throttled_s its sources; '?reason' gives {"unknown": reason}."""
        def v(x, **extra):
            if isinstance(x, str) and x.startswith("?"):
                return {"unknown": x[1:]}
            out = {"value": x, "n": 30}
            out.update(extra)
            return out
        self.edge(t, "body_summary", window_s=30, values={
            "thermal_margin_c": v(margin, limiting=limiting), "throttled_s": v(throttled, sources=["gpu"]),
            "cpu_load": v(cpu), "gpu_load": v(gpu), "cooling_effort": v(cooling)})

    # ------------------------------------------------------------ envelopes
    def _env(self, t, intervals, rate, phase):
        for iv in intervals:
            t0, t1, pauses = iv[0], iv[1], iv[2]
            cut = iv[3] if len(iv) > 3 else None
            end = cut if cut is not None else t1
            if not (t0 <= t < end):
                continue
            gate = smooth((t - t0) / 40.0) * smooth((end - t) / 40.0)
            for a, b in pauses:
                if a - 40 <= t < b + 40:
                    gate *= 1 - smooth((t - (a - 40)) / 40.0) * smooth(((b + 40) - t) / 40.0)
            u = (t - t0) / 1000.0
            syl = 0.5 + 0.5 * math.sin(2 * math.pi * rate * u + phase + 1.7 * math.sin(2 * math.pi * 0.83 * u))
            return clamp(gate * (0.30 + 0.70 * syl ** 0.8), 0.0, 1.0)
        return 0.0

    def env_user(self, t):
        return self._env(t, self.user, 4.3, 0.0)

    def env_her(self, t):
        return self._env(t, self.her, 4.6, 1.1)

    def playing(self, t):
        for t0, t1, _p, cut in self.her:
            end = cut if cut is not None else t1
            if t0 <= t < end:
                return True
        return False

    # ------------------------------------------------------------- finalize
    def finalize(self):
        r = self.rng
        dead = lambda t: in_ranges(t, self.link_off)
        for t in frange(0, self.dur, 30):
            if dead(t) or in_ranges(t, self.lv_off):
                continue
            eu, eh = self.env_user(t), self.env_her(t)
            mic = -58.0 + r.gauss(0, 1.2) + 36.0 * eu + 5.0 * eh
            ref = (-60.0 + 46.0 * eh + r.gauss(0, 0.8)) if self.playing(t) else -95.0
            self.add(t, {"rec": "edge", "t_ms": 0, "ev": "lv", "src_clock": EDGE_CLOCK,
                         "lag_ms": round(r.uniform(6, 22), 1), "mic_db": round(mic, 1), "ref_db": round(ref, 1),
                         "pl": 1 if self.playing(t) else 0})
        for t in frange(0, self.dur, 500):
            if dead(t) or in_ranges(t, self.levels_off):
                continue
            eu, eh = self.env_user(t), self.env_her(t)
            clean = -58.0 + r.gauss(0, 1.0) + 30.0 * eu + 4.0 * eh
            self.add(t, {"rec": "edge", "t_ms": 0, "ev": "levels", "clean_db": round(clean, 1),
                         "raw_db": round(clean + 3.0 + 20.0 * eh, 1),
                         "ref_db": round(-60.0 + 40.0 * eh, 1) if self.playing(t) else -95.0,
                         "playing": self.playing(t)})
        for spec in PROBES:
            pid, seq = spec["id"], 0
            for t in frange(5, self.dur, spec["period_ms"]):
                if dead(t):
                    continue
                status = self.probe_status.get(pid, lambda _t: "fresh")(t)
                if status is None:
                    continue
                seq += 1
                score = 0.0
                if status in ("fresh", "stale"):
                    score = round(self.probe_score.get(pid, lambda _t: 0.0)(t) + r.gauss(0, 0.01), 4)
                self.add(t, {"rec": "probe", "t_ms": 0, "probe_id": pid, "channel": spec["channel"],
                             "adapter": spec["adapter"], "clock_domain": CLOCK_DOMAIN, "seq": str(seq),
                             "turn": str(self.turn_at(t)), "revision": "0", "status": status,
                             "edge_elapsed_ms": round(r.uniform(2, 9), 1), "score": score})
        if self.l17 is not None:
            for t in frange(0, self.dur, 200):
                if dead(t):
                    continue
                got = self.l17(t)
                if got is None:
                    continue
                status, p = got
                if status in ("fresh", "stale"):
                    sc = scores_for(clamp(p + r.gauss(0, 0.01), 0.001, 0.999))
                else:
                    sc = [0.0, 0.0, 0.0]
                self.readout(t, "L17", status, depth=17, labels=LABELS, scores=sc)
        if self.b is not None:
            for t in frange(0, self.dur, 1000):
                if dead(t):
                    continue
                got = self.b(t)
                if got is None:
                    continue
                status, value, glance = got
                self.readout(t, "B", status, value=round(value, 4) if value is not None else None,
                             threshold=1.0, glance=glance)
        self.rows = [row for row in self.rows if not dead(row[0])]
        self.rows.sort(key=lambda row: (row[0], row[1]))

    def turn_at(self, t):
        return 1 + sum(1 for v in self.verdict_times if v <= t)

    def header(self):
        return {"rec": "header", "schema": SCHEMA, "scenario": self.name, "synthetic": True, "seed": SEED,
                "generator": {"name": GENERATOR, "version": GEN_VERSION}, "time_base": "observer-mono-ms",
                "duration_ms": self.dur, "clock_domain": CLOCK_DOMAIN, "edge_clock": EDGE_CLOCK,
                "bindings": BINDINGS, "probes": PROBES, "description_zh": self.desc}

    def lines(self):
        out = [json.dumps(self.header(), ensure_ascii=False, separators=(",", ":"))]
        for _t, _o, rec in self.rows:
            ordered = {"rec": rec["rec"], "t_ms": rec["t_ms"]}
            for k, v in rec.items():
                if k not in ordered:
                    ordered[k] = v
            out.append(json.dumps(ordered, ensure_ascii=False, separators=(",", ":")))
        return "\n".join(out) + "\n"


# ------------------------------------------------------------------ helpers
def ramp(t, t0, t1, a, b):
    if t <= t0:
        return a
    if t >= t1:
        return b
    return a + (b - a) * smooth((t - t0) / (t1 - t0))


def common(s, focus=(0.46, 0.42, 2.0), b_fn=None, l17_fn=None):
    s.sensory(0, "open", True)
    s.look(0, *focus)
    s.body(1000, 21.5, 0, 0.34, 0.28, 0.31)
    if s.dur > 31000:
        for t in range(31000, s.dur, 30000):
            s.body(t, 21.0 + 0.4 * math.sin(t / 47000.0), 0, 0.33, 0.27, 0.30)
    s.probe_score["turn.p_end"] = lambda t: 0.05 + 0.85 * max(
        [smooth((t - (b - 600)) / 600.0) * (1 - smooth((t - b) / 400.0)) for _a, b, _p in s.user] or [0.0])
    s.probe_score["body.load"] = lambda t: 0.30
    s.probe_score["ambient.texture"] = lambda t: 0.05
    s.l17 = l17_fn or (lambda t: ("fresh", 0.06))
    s.b = b_fn


# ---------------------------------------------------------------- scenarios
def s0_tour(seed):
    s = Scenario("s0_tour", 28000, "默认嵌入的导览：倾听→酝酿→放闸→说话被打断→咽回半句→倾听→思考→静息，最后一次周边转眼。全部为合成数据。", seed)
    def l17(t):
        if t < 5500:
            return ("fresh", 0.08)
        if t < 8200:
            return ("fresh", ramp(t, 5500, 7000, 0.08, 0.72))
        return ("fresh", ramp(t, 8200, 9000, 0.72, 0.12))
    common(s, focus=(0.46, 0.42, 2.0), b_fn=lambda t: ("fresh", 0.05 + 0.30 * (t / 28000.0), None), l17_fn=l17)
    s.user_speech(2500, 6800, [(4300, 4600)])
    s.look(2700, 0.46, 0.42, 3.0)
    s.verdict(7300, "turn_end")
    s.l88(7900, "respond")
    s.her_speech(8200, 14000, [(10100, 10450)], utt=4, cut=12280, total_units=47)
    s.user_speech(12000, 15600, [(13800, 14100)], barge_in=True)
    s.edge(12200, "act", act="interrupt")
    s.verdict(16100, "turn_end")
    s.l88(18600, "silent")
    s.look(19500, 0.30, 0.68, 1.5)
    s.attention(21500, "motion", 0.8, {"x": 0.86, "y": 0.36}, elapsed=110.0)
    s.look(23500, 0.46, 0.42, 2.0)
    return s


def s1_quiet(seed):
    s = Scenario("s1_quiet_copresence", 60000, "安静共处：有人在场但不说话，她的视觉焦点每隔几秒在人和桌面、窗之间切换。", seed)
    common(s, b_fn=lambda t: ("fresh", 0.45 * (1 - math.exp(-t / 40000.0)), None),
           l17_fn=lambda t: ("fresh", 0.05 + 0.02 * math.sin(t / 3100.0)))
    for t, x, y, z in [(6300, 0.30, 0.70, 1.5), (9100, 0.46, 0.42, 2.0), (15800, 0.82, 0.30, 1.5),
                       (18200, 0.46, 0.42, 2.0), (26500, 0.47, 0.41, 3.0), (33000, 0.31, 0.69, 1.5),
                       (36400, 0.46, 0.42, 2.0), (44900, 0.83, 0.31, 1.5), (47200, 0.46, 0.43, 2.0),
                       (55000, 0.30, 0.70, 1.5), (57600, 0.46, 0.42, 2.0)]:
        s.look(t, x, y, z)
    return s


def s2_listen(seed):
    s = Scenario("s2_user_talks_she_listens", 32000, "对方说话、她专注倾听；说完后一段思考的沉默，L88 判为继续听，她不接话，回到静息。", seed)
    common(s, l17_fn=lambda t: ("fresh", 0.10 + 0.12 * smooth((t - 9000) / 3000.0) * (1 - smooth((t - 13500) / 2000.0))))
    s.user_speech(4000, 12600, [(7100, 7500), (9800, 10200)])
    s.look(4300, 0.46, 0.42, 3.0)
    s.verdict(13100, "turn_end")
    s.l88(16500, "listen")
    return s


def s3_release(seed):
    s = Scenario("s3_l17_brew_l88_release", 24000, "L17 在对方说话后段升起（酝酿），对方说完后 L88 判为回应（放闸），实际播放开始后才算说话。", seed)
    def l17(t):
        if t < 7500:
            return ("fresh", 0.08)
        if t < 10800:
            return ("fresh", ramp(t, 7500, 9000, 0.08, 0.75))
        return ("fresh", ramp(t, 10800, 12000, 0.75, 0.15))
    common(s, l17_fn=l17)
    s.user_speech(3000, 9200, [(5600, 5900)])
    s.look(3300, 0.46, 0.42, 3.0)
    s.verdict(9700, "turn_end")
    s.l88(10400, "respond")
    s.her_speech(10750, 16900, [(12600, 13000), (14800, 15100)], utt=2, total_units=47)
    return s


def s4_interrupted(seed):
    s = Scenario("s4_interrupted_mid_sentence", 24000, "她说到一半被对方插话打断：停声、咽回半句、屏息再放气，然后转为倾听。", seed)
    def l17(t):
        if t < 1800:
            return ("fresh", 0.10)
        if t < 4000:
            return ("fresh", ramp(t, 1800, 2600, 0.10, 0.70))
        return ("fresh", ramp(t, 4000, 5000, 0.70, 0.15))
    common(s, l17_fn=l17)
    s.user_speech(1000, 2400)
    s.verdict(2900, "turn_end")
    s.l88(3300, "respond")
    s.her_speech(3600, 9000, [(4900, 5200)], utt=3, cut=6300, total_units=38)
    s.user_speech(6000, 10500, [(8200, 8500)], barge_in=True)
    s.edge(6220, "act", act="interrupt")
    s.verdict(11000, "turn_end")
    s.l88(13000, "silent")
    return s


def s5_peripheral(seed):
    s = Scenario("s5_peripheral_motion", 50000, "周边突变：一次有效的转眼；弱刺激、自身造成、无位置的光变不转眼；闭眼后轻动但不睁眼；反射睁眼后再次转眼。", seed)
    common(s)
    s.attention(8000, "motion", 0.82, {"x": 0.88, "y": 0.40}, elapsed=110.0)
    s.attention(20000, "motion", 0.30, {"x": 0.70, "y": 0.55}, elapsed=95.0)
    s.attention(26000, "motion", 0.90, {"x": 0.20, "y": 0.35}, self_caused=True, elapsed=100.0)
    s.attention(30000, "light", 0.70, None, self_caused=None, elapsed=120.0, dynamics=True)
    s.sensory(34000, "closed", False)
    s.edge(40000, "wake_request", cause="motion", magnitude=0.4, suddenness=0.8, self_caused=False, late=False)
    s.edge(41400, "reflex_open", outcome="opened", frame_ready=True, cause="motion", switch_s=1.4, first_frame_s=0.1)
    s.sensory(41450, "open", True)
    s.attention(41600, "motion", 0.75, {"x": 0.15, "y": 0.55}, elapsed=90.0)
    return s


def s6_heat(seed):
    s = Scenario("s6_heat_fatigue", 180000, "热与负载：热余量逐窗下降、出现降频，疲劳修饰按滞回开启；无聊积分越阈时因热压力抑制探索；散热后恢复。", seed)
    bv = lambda t: 1.3 * (1 - math.exp(-t / 70000.0))
    # the edge would publish a glance target with the first readout at or above threshold
    common(s, b_fn=lambda t: ("fresh", bv(t), {"x": 0.10, "y": 0.30} if bv(t) >= 1.0 > bv(t - 1000) else None))
    s.rows = [row for row in s.rows if row[2].get("ev") != "body_summary"]
    for t, m, thr, cpu, gpu, cool in [(1000, 22.0, 0, 0.35, 0.30, 0.32), (31000, 14.0, 0, 0.62, 0.71, 0.55),
                                      (61000, 7.5, 2, 0.81, 0.93, 0.86), (91000, 4.5, 9, 0.88, 0.97, 1.0),
                                      (121000, 9.5, 1, 0.58, 0.66, 0.92), (151000, 13.5, 0, 0.36, 0.31, 0.61)]:
        s.body(t, m, thr, cpu, gpu, cool, limiting="gpu" if m < 15 else "cpu")
    heat = [(1000, 0.30), (31000, 0.60), (61000, 0.85), (91000, 0.95), (121000, 0.62), (151000, 0.33)]
    def load(t):
        v = heat[0][1]
        for a, b in heat:
            if t >= a:
                v = b
        return v
    s.probe_score["body.load"] = load
    return s


def s7_boredom(seed):
    s = Scenario("s7_boredom_glance", 90000, "空房间里低惊奇的观测持续，无聊积分升起并越阈，边缘选出一次扫视目标，她只看一眼；之后积分回落，不再越阈。", seed)
    rise = lambda t: 1.25 * (1 - math.exp(-t / 35000.0))
    def b(t):
        if t < 58000:
            v = rise(t)
            return ("fresh", v, {"x": 0.12, "y": 0.30} if v >= 1.0 > rise(t - 1000) else None)
        # after the one glance the edge resets the integral; it rises again but stays below threshold
        return ("fresh", 0.15 + 1.1 * (1 - math.exp(-(t - 58000) / 40000.0)), None)
    common(s, focus=(0.32, 0.66, 1.5), b_fn=b)
    s.l17 = None    # L17 absent in this stream: shown as offline, never as zero
    return s


def s8_stale(seed):
    s = Scenario("s8_stale_offline", 70000, "传感器陈旧与离线：电平流先停（退回 2 Hz 电平），再全停；相机故障；探针陈旧、空、离线；整条链路中断 12 秒后恢复。", seed)
    def l17(t):
        if t < 26000:
            return ("fresh", 0.07)
        if t < 52000:
            return ("offline", None)
        return ("fresh", 0.07)
    def b(t):
        if 26000 <= t < 52000:
            return None
        return ("fresh", 0.2 + 0.1 * math.sin(t / 9000.0), None)
    common(s, l17_fn=l17, b_fn=b)
    s.rows = [row for row in s.rows if row[2].get("ev") != "body_summary"]
    s.body(1000, 21.5, 0, 0.34, 0.28, 0.31)
    s.body(31000, "?sensor-error", "?permission-denied", 0.33, 0.27, 0.30)
    s.body(52000, 21.2, 0, 0.35, 0.29, 0.31)
    s.lv_off = [(10000, 52000)]
    s.levels_off = [(18000, 52000)]
    s.link_off = [(40000, 52000)]
    s.sensory(20000, "failed", False, why="device_failed")
    s.sensory(52000, "open", True)
    s.look(52000, 0.46, 0.42, 2.0)
    s.probe_status["turn.p_end"] = lambda t: "stale" if 25000 <= t < 30000 else "offline" if 30000 <= t < 52000 else "fresh"
    s.probe_status["ambient.texture"] = lambda t: "empty" if 25000 <= t < 52000 else "fresh"
    return s


def s9_stale_events(seed):
    s = Scenario("s9_stale_events", 23000, "过期事件不得生效：对方说话中途到达的 L88 判定在对方说完后作废；新一句播放开始前的迟到打断不截断新的一句；短话轮后的思考 5 秒到期。", seed)
    def l17(t):
        if t < 4000:
            return ("fresh", 0.08)
        if t < 8300:
            return ("fresh", ramp(t, 4000, 5200, 0.08, 0.72))
        return ("fresh", ramp(t, 8300, 9000, 0.72, 0.10))
    common(s, l17_fn=l17)
    s.user_speech(2000, 6000, [(3500, 3800)])
    s.l88(4000, "respond")                  # made while the person is still speaking: void once they go on
    s.verdict(6500, "turn_end")
    s.l88(8000, "silent")
    s.l88(9000, "respond")
    s.her_speech(9300, 11000, [(10000, 10250)], utt=5, total_units=20)
    s.edge(11700, "act", act="interrupt")   # a late duplicate line after that sentence had ended
    s.l88(11800, "respond")
    s.her_speech(12000, 14500, [(13100, 13400)], utt=6, total_units=30)
    s.user_speech(15500, 15900)
    s.verdict(16300, "short_end")           # a short turn: the edge bridge thinks for at most 5 s (SHORT_THINK_S)
    return s


SCENARIOS = [s0_tour, s1_quiet, s2_listen, s3_release, s4_interrupted, s5_peripheral, s6_heat, s7_boredom, s8_stale,
             s9_stale_events]


def build(seed):
    out = {}
    for fn in SCENARIOS:
        s = fn(seed)
        s.finalize()
        out[s.name] = s.lines()
    return out


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--out", default=os.path.join(here, "sim"))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    if a.seed != SEED:
        print("note: a non-default seed changes every stream; the checker's expectations assume", SEED)
    streams = build(a.seed)
    with open(os.path.abspath(__file__), "rb") as f:
        gen_sha = sha256_bytes(f.read())
    manifest = {"schema": SCHEMA, "generator": GENERATOR, "generator_sha256": gen_sha, "seed": a.seed,
                "synthetic": True, "files": {}}
    bad = 0
    for name, text in streams.items():
        data = text.encode("utf-8")
        path = os.path.join(a.out, name + ".ndjson")
        manifest["files"][name + ".ndjson"] = {"sha256": sha256_bytes(data), "lines": text.count("\n"),
                                               "bytes": len(data)}
        if a.check:
            try:
                with open(path, "rb") as f:
                    same = f.read() == data
            except OSError:
                same = False
            print(("SAME " if same else "DIFF ") + name)
            bad += 0 if same else 1
        else:
            os.makedirs(a.out, exist_ok=True)
            with open(path, "wb") as f:
                f.write(data)
            print("wrote %-34s %6d lines %8d bytes" % (name + ".ndjson", text.count("\n"), len(data)))
    mtext = json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True) + "\n"
    mpath = os.path.join(a.out, "MANIFEST.json")
    if a.check:
        try:
            with open(mpath, "rb") as f:
                same = f.read() == mtext.encode("utf-8")
        except OSError:
            same = False
        print(("SAME " if same else "DIFF ") + "MANIFEST.json")
        bad += 0 if same else 1
        return 1 if bad else 0
    with open(mpath, "wb") as f:
        f.write(mtext.encode("utf-8"))
    print("wrote MANIFEST.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
