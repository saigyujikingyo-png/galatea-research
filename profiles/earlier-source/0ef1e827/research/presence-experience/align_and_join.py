#!/usr/bin/env python3
"""同在体验：打点日志与逐轮毫秒指标的对齐和联结。

把笔记本上 tapper.html 导出的打点日志（每行只有 t_utc_ms, perf_ms, code, block）
用开场与结束对时事件拟合到边缘单调时钟（毫秒，两组对时即两点线性拟合），
再把每个实时打点归到它之前最近的、该代码可归属的话轮边界（窗口事先声明），
输出逐轮表、逐打点表和汇总。

两条输入路线：
  FM  开发方现行逐轮测速工具 field_meter.py 输出的 verdict.json
      + 同一场的边缘数值投影 edge-floor-final.ndjson（project_numbers.py 的产物）
  TR  floor_metrics.py 的 Turn 输入行（floor_metrics 的 JSON 收据或逐行 ndjson，边缘钟毫秒）

只用标准库。运行：python -I -B align_and_join.py --help
输入输出只含数字、时间戳和事先枚举的类别；枚举外字符串一律拒绝，报错不回显原值。
笔记本时钟与边缘时钟从不直接相减，只经对时拟合换算。
"""
from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import importlib.util
import json
import math
import random
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

SCHEMA = "presence-experience-join/v1"

# ------------------------------------------------------------------ 枚举
TAPPER_FIELDS = ("t_utc_ms", "perf_ms", "code", "block")
LIVE_CODES = ("stall", "grab", "abrupt", "natural")
ADMIN_CODES = ("page_open", "block", "sync", "undo", "exclude_on", "exclude_off", "fault")
RATING_RANGES = {"sil": (0, 5), "upt": (0, 5), "stp": (0, 5), "prs": (0, 5)}
QUESTION_RANGES = {"qpres": (1, 5), "qtime": (1, 5), "qsil": (0, 5), "qstop": (0, 5), "qack": (0, 5),
                   "qadapt": (1, 5), "qtap": (1, 5), "qmain": (0, 5), "qself": (1, 5)}


def _scale_codes(ranges):
    return {f"{item}_{value}": (item, value) for item, (lo, hi) in ranges.items() for value in range(lo, hi + 1)}


RATING_CODES = _scale_codes(RATING_RANGES)
QUESTION_CODES = _scale_codes(QUESTION_RANGES)
ALL_CODES = set(LIVE_CODES) | set(ADMIN_CODES) | set(RATING_CODES) | set(QUESTION_CODES)

EXPERIMENT_BLOCKS = ("B1", "B2", "B3", "B4", "B5", "B6")
RATING_BLOCKS = ("R1", "R2", "R3", "R4", "R5", "R6")
BLOCKS = ("PRE", "S0") + EXPERIMENT_BLOCKS + RATING_BLOCKS + ("S9", "Q", "END")
QUIET_BLOCKS = ("B5",)
# 只有这些段的打点归到话轮边界、进入“码 × 时延”。B4、B5 的打点关于她说完后的沉默或安静房间，
# 没有她的话语结束时刻（her_end 待绑定）就无法逐段归属，所以只在段级报告；B5 另可关联安静段发声（待绑定）。
LATENCY_TAP_BLOCKS = ("B1", "B2", "B3", "B6")
BLOCK_LEVEL_TAP_BLOCKS = ("B4", "B5")

# 事先声明的归属规则（毫秒）。窗口可用 --window-scale 统一缩放做敏感性分析。
WINDOW_MS = {"stall": 10_000, "grab": 4_000, "abrupt": 4_000, "natural": 6_000}
ELIGIBLE = {
    "stall": ("user_end", "her_first", "her_content"),
    "grab": ("her_first", "her_content", "user_end", "barge_onset", "her_sound"),
    "abrupt": ("her_stop", "barge_onset"),
    "natural": ("user_end", "her_first", "her_content", "barge_onset", "her_stop", "her_sound"),
}
SILENCE_MIN_MS = 1_000          # 愿答回合中停声到她首次出声 ≥ 此值才算一个沉默片段
SYNC_CLUSTER_GAP_MS = 30_000    # 相邻对时打点间隔超过此值即分成新的一组
SYNC_TOL_MS = 350               # 打点间隔与边缘人声起点间隔的允许偏差
MAX_PPM = 500                   # 两时钟速率差上限；笔记本实测漂移约 1 s/天（约 12 ppm）
BARGE_SEARCH_MS = 30_000        # 被打断话语起音之后找人声起点的最长范围
BARGE_STOP_TOL_MS = 50          # 已知停声时刻时，人声起点可比停声晚的容差
HUMAN_QUIET_GUARD_MS = 2_000    # 人声结束后这一段不计入“安静房间”暴露
MIN_ATTACH_TOL_MS = 200         # 边界允许落在打点之后的最小容差

# floor_metrics.Turn（输入字段与默认值，逐字对应源文件）
TR_FIELDS = ("seq", "intent", "first_role", "end_ms", "intent_ms", "first_ms", "content_ms",
             "error_ms", "observation_complete", "fault", "resumed_after_release")
TR_DEFAULTS = {"first_role": "none", "end_ms": None, "intent_ms": None, "first_ms": None, "content_ms": None,
               "error_ms": 0, "observation_complete": False, "fault": "none", "resumed_after_release": False}
TR_INTENTS = ("willing", "defer", "silence", "refuse", "unknown")
TR_ROLES = ("none", "hold", "answer")
TR_FAULTS = ("none", "premature", "stale", "uninvited")
TR_EXT_NUMERIC = ("stop_ms", "fade_ms", "barge_ms")                   # 待绑定
TR_EXT_ENUM = {"interrupted_by": ("none", "speech_to_her", "stopped", "fault", "voice_off")}  # 待绑定
LAYERS = ("acoustic", "callback_proxy", "synthetic_marker")
SOUND_KINDS = ("uninvited_filler", "chosen_independent_speech", "unclassified")

# field_meter.py 与 project_numbers.py 的枚举
FM_DECISIONS = ("willing", "silent_or_defer", "decision_unattributed", "unattributed_input")
FM_LABELS = ("listener", "edge_answer_onset", "elected_vocal_onset")
_MOUTH = ("mic_activity_interval no_capture unverified_input invalid_anchor overlapping_speech await_tail "
          "no_independent_room_floor overlap_or_no_voice insufficient_contrast no_tail_window "
          "ambiguous_or_no_quiet_tail anchor_disagreement weak_tail_too_wide overlapping_reference "
          "later_near_activity separate_tail_activity estimator_unavailable").split()
_ACOUSTIC = ("matched ambiguous clock coverage earlier_return_detected input route_or_gap silent_reference "
             "weak_or_unrelated window reference_not_owned unverified_input clock_or_sample_gap stream_ended").split()
FM_STATUSES = set(("within_200 late overlap boundary_uncertain invalid_interval outside_adc_coverage "
                   "no_owned_speech ambiguous_utterance multiple_scopes_unlabelled_acoustic annotation_conflict "
                   "invalid_annotation_chunk unlabelled_content").split())
FM_STATUSES |= {"mouth_" + s for s in _MOUTH + ["unresolved", "None"]}
FM_STATUSES |= {"speaker_" + s for s in _ACOUSTIC + ["unresolved", "None"]}
PROJECTION_KINDS = ("floor_heard", "floor_mouth_end", "floor_stance", "floor_selected", "floor_acoustic",
                    "floor_clip_signal", "floor_capture_interval", "playback", "covered_adc_span")
PLAYBACK_INTERRUPT = ("none", "speech_to_her", "stopped", "fault", "voice_off")

BINDINGS = {
    "tapper_log": {"status": "bound", "source": "research/presence-experience/tapper.html",
                   "fields": list(TAPPER_FIELDS)},
    "fm_turns": {"status": "bound",
                 "source": "Galatea-Worktrees/room-floor-closure-20261121/tools/field-floor/field_meter.py"
                           "（与 Galatea-Tests/field-baseline-closure-20261121-01/E2/verified-bundle/ 同字节）",
                 "sha256": "79d1d6f797103757db19236f6bcad0da4e2af23e2eb600f1a58fe15bfcbda248", "fields": [
                     "turns[].body/session/seq/decision",
                     "turns[].natural|substantive.status/low_ms/high_ms/utt/chunk/label",
                     "natural|substantive.willing/physical_pairs/within_200/p50_ms/p95_ms/reasons"]},
    "tr_turns": {"status": "bound",
                 "source": "Galatea-Tests/functional-floor-human-20261119-01/floor_metrics.py",
                 "sha256": "f6fc754db0aa3d277d3358a37ee471003a1b73c0cfb79a5ea60db0e7883c327a",
                 "fields": list(TR_FIELDS)},
    "edge_projection": {"status": "bound",
                        "source": "Galatea-Tests/root-functional-floor-delivery-20261119-01/field16-pack/project_numbers.py",
                        "sha256": "f55ed880794d9bbac91339ab0e8b3755f665623e86b83f18165739588c71ee80",
                        "fields": ["floor_heard.speech_on/end (s)", "floor_heard.own",
                                   "floor_mouth_end.status/end_low_ms/end_high_ms", "floor_selected.utt/action/edge_time (s)",
                                   "floor_acoustic.utt/seq/status/arrival_ms", "playback.action/interrupted_by",
                                   "floor_capture_interval.samples48/first_adc_ms/last_adc_end_ms"]},
    "her_stop": {"status": "pending", "fields": ["stop_ms", "fade_ms", "barge_ms", "interrupted_by (per turn)"],
                 "note": "投影只有按动作的 playback.interrupted_by，没有收声时刻与淡出时长。barge_onset 取停声前最后一个人声起点；"
                         "停声未知时，只在被打断话语起音到她下一句起音之间恰有一个人声起点时才取用，否则记 ambiguous 不猜"},
    "her_end": {"status": "pending", "fields": ["她每句话的结束时刻（例如播放终止时刻，或 presence-telemetry 草案的 play_end）"],
                "note": "缺这一项时，她说完后的沉默（B4 以及各段里你不接话的空档）无法逐段判定专注或卡顿，只能段级报告"},
    "her_sound": {"status": "pending", "fields": ['{"edge_ms": number, "kind": uninvited_filler|chosen_independent_speech|unclassified}'],
                  "kinds_source": "Galatea-Tests/functional-floor-human-20261119-01/quiet_window.py",
                  "kinds_sha256": "4a15bcdbd678df5ded5eeb77ee998af8c131e0cdd6da8cdb1e379829b09ab886",
                  "note": "没有现成逐条导出；FM 路线可从投影里未归属任何回合的 floor_selected 话语推出安静段内的发声时刻，类别记 unclassified_selected，身体反射音不在其中"},
    "explicit_sync": {"status": "pending", "fields": ["边缘侧对时事件 edge_ms"],
                      "note": "现用 floor_heard.speech_on 的口令起点做模式匹配；也可用 --sync-edge-ms 手工给值"},
}

PER_TURN_COLUMNS = (
    "row_id", "row_kind", "route", "seq", "decision", "willing", "block", "excluded", "exclusion_reason",
    "block_disrupted", "rel_s", "user_end_ms", "user_end_basis", "her_first_ms", "her_first_basis",
    "her_content_ms", "her_content_basis", "raw_gap_ms", "barge_onset_ms", "barge_basis", "barge_dur_ms",
    "her_stop_ms", "interrupted_by",
    "first_status", "first_low_ms", "first_high_ms", "first_mid_ms",
    "content_status", "content_low_ms", "content_high_ms", "content_mid_ms",
    "fault", "first_role", "resumed_after_release", "intent_lead_ms", "sound_kind",
    "n_stall", "n_grab", "n_abrupt", "n_natural", "codes", "tap_detail",
    "silence_episode", "silence_judgement")
TAP_COLUMNS = ("idx", "code", "block", "t_utc_ms", "perf_ms", "segment", "edge_ms", "rel_s", "status",
               "row_id", "attached_kind", "lag_ms", "window_ms", "during_gap")


class InputError(ValueError):
    """输入不合格。报错信息不回显任何自由文本。"""


def is_num(value):
    return type(value) in (int, float) and math.isfinite(value)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_info(path):
    return {"name": Path(path).name, "sha256": sha256_file(path)}


def rnd(value, digits=3):
    return None if value is None else round(value, digits)


# ------------------------------------------------------------------ 打点日志
def load_tapper(path):
    events = []
    with open(path, encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                raise InputError(f"打点日志第 {number} 行不是 JSON") from None
            if type(obj) is not dict or set(obj) != set(TAPPER_FIELDS):
                raise InputError(f"打点日志第 {number} 行的字段必须恰为 {list(TAPPER_FIELDS)}")
            utc, perf, code, block = (obj[key] for key in TAPPER_FIELDS)
            if not is_num(utc) or not is_num(perf) or perf < 0:
                raise InputError(f"打点日志第 {number} 行的时间无效")
            if type(code) is not str or code not in ALL_CODES:
                raise InputError(f"打点日志第 {number} 行的 code 不在枚举内（不回显原值）")
            if type(block) is not str or block not in BLOCKS:
                raise InputError(f"打点日志第 {number} 行的 block 不在枚举内（不回显原值）")
            events.append({"idx": len(events), "line": number, "t_utc_ms": float(utc), "perf_ms": float(perf),
                           "code": code, "block": block})
    if not events:
        raise InputError("打点日志为空")
    segment, previous = 0, None
    for i, event in enumerate(events):
        # 页面重新载入（page_open）或 perf 倒退都意味着新的 performance.now() 原点
        if i and (event["code"] == "page_open" or event["perf_ms"] < previous):
            segment += 1
        event["segment"] = segment
        previous = event["perf_ms"]
    apply_undo(events)
    return events


def apply_undo(events):
    """undo 作废同一段里最近一次尚未作废的体验打点（评分段里则作废最近一次评分）。"""
    stacks = defaultdict(list)
    for event in events:
        event["voided"] = False
        code, block = event["code"], event["block"]
        rating_side = block in RATING_BLOCKS or block == "Q"
        if code in LIVE_CODES or code in RATING_CODES or code in QUESTION_CODES:
            stacks[(block, rating_side)].append(event)
        elif code == "undo":
            stack = stacks[(block, rating_side)]
            if stack:
                stack.pop()["voided"] = True
                event["undo_status"] = "applied"
            else:
                event["undo_status"] = "unmatched"


def wall_clock_report(events):
    report = []
    for segment in sorted({e["segment"] for e in events}):
        diffs = [e["t_utc_ms"] - e["perf_ms"] for e in events if e["segment"] == segment]
        report.append({"segment": segment, "events": len(diffs),
                       "utc_minus_perf_spread_ms": rnd(max(diffs) - min(diffs))})
    return report


# ------------------------------------------------------------------ 时钟拟合
class Clock:
    def __init__(self, basis, x0, e0, slope):
        self.basis, self.x0, self.e0, self.slope = basis, x0, e0, slope

    def at(self, x):
        return self.e0 + self.slope * (x - self.x0)

    def edge(self, event):
        return self.at(event[self.basis])


def sync_clusters(events, basis):
    taps = sorted((e for e in events if e["code"] == "sync"), key=lambda e: e[basis])
    clusters = []
    for event in taps:
        if clusters and event[basis] - clusters[-1][-1][basis] <= SYNC_CLUSTER_GAP_MS:
            clusters[-1].append(event)
        else:
            clusters.append([event])
    return clusters


def _nearest(values, target):
    i = bisect.bisect_left(values, target)
    best = None
    for j in (i - 1, i):
        if 0 <= j < len(values) and (best is None or abs(values[j] - target) < abs(values[best] - target)):
            best = j
    return best


def pattern_candidates(onsets, xs, tol, need):
    """把一组对时打点的时间间隔整体平移到边缘人声起点上；返回所有至少 need 个打点吻合的配对。"""
    found = {}
    for anchor in xs:
        for onset in onsets:
            offset = onset - anchor
            pairs = []
            for x in xs:
                j = _nearest(onsets, x + offset)
                if j is not None and abs(onsets[j] - (x + offset)) <= tol:
                    pairs.append((x, onsets[j]))
            if len(pairs) >= need and len({p[1] for p in pairs}) == len(pairs):
                found.setdefault(tuple(sorted(p[1] for p in pairs)), pairs)
    return list(found.values())


def centroid(pairs):
    return (sum(p[0] for p in pairs) / len(pairs), sum(p[1] for p in pairs) / len(pairs))


def fit_centroids(cents):
    if len(cents) == 1:
        (x0, e0), = cents
        return x0, e0, 1.0, "offset_only"
    if len(cents) == 2:
        (x1, e1), (x2, e2) = cents
        return x1, e1, (e2 - e1) / (x2 - x1), "two_point"
    xm = sum(c[0] for c in cents) / len(cents)
    em = sum(c[1] for c in cents) / len(cents)
    sxx = sum((c[0] - xm) ** 2 for c in cents)
    sxe = sum((c[0] - xm) * (c[1] - em) for c in cents)
    return xm, em, sxe / sxx, "least_squares"


def select_pattern(indexed, tol, max_ppm, notes):
    """indexed: [(组号, 候选列表)]，只含至少有一个候选的组，按时间排序。返回 [(组号, 配对)]。"""
    if len(indexed) == 1:
        index, found = indexed[0]
        if len(found) != 1:
            raise InputError(f"只有一组对时可用且有 {len(found)} 个候选匹配，无法唯一确定；请用 --sync-edge-ms")
        notes.append("只有一组对时可用：斜率固定为 1，只估计偏移（笔记本漂移约 1 s/天，20 分钟内约十几毫秒）")
        return [(index, found[0])]
    # 在所有“两组对时”的组合里找满足速率约束的配对，取跨度最大的那一对组；
    # 偶然撞上的部分匹配几乎不可能同时满足 |斜率-1| <= max_ppm。
    combos = []
    for p in range(len(indexed)):
        for q in range(p + 1, len(indexed)):
            for a in indexed[p][1]:
                for b in indexed[q][1]:
                    if max(e for _, e in a) >= min(e for _, e in b):
                        continue
                    (x1, e1), (x2, e2) = centroid(a), centroid(b)
                    slope = (e2 - e1) / (x2 - x1)
                    if abs(slope - 1) * 1e6 <= max_ppm:
                        combos.append((x2 - x1, p, q, a, b, slope))
    if not combos:
        raise InputError(f"任何两组对时的组合都不满足 |斜率-1| <= {max_ppm} ppm；请用 --sync-edge-ms")
    widest = max(combos, key=lambda c: c[0])
    same_pair = [c for c in combos if (c[1], c[2]) == (widest[1], widest[2])]
    if len(same_pair) > 1:
        raise InputError(f"对时组合不唯一（{len(same_pair)} 种），请用 --sync-edge-ms 明确指定")
    _, p, q, a, b, slope = widest
    chosen = [(indexed[p][0], a), (indexed[q][0], b)]
    x1, e1 = centroid(a)
    for k, (index, found) in enumerate(indexed):
        if k in (p, q):
            continue
        best = None
        for c in found:
            xc, ec = centroid(c)
            resid = abs(ec - (e1 + slope * (xc - x1)))
            if resid <= tol and (best is None or resid < best[0]):
                best = (resid, c)
        if best:
            chosen.append((index, best[1]))
        else:
            notes.append(f"第 {index + 1} 组对时与拟合不一致，已忽略")
    return sorted(chosen, key=lambda item: item[0])


def solve_clock(events, basis, onsets, manual, tol, max_ppm):
    clusters = sync_clusters(events, basis)
    if not clusters:
        raise InputError("打点日志里没有对时（sync）事件，无法对齐")
    notes = []
    xs_clusters = [[e[basis] for e in c] for c in clusters]
    if manual is not None:
        flat = [x for c in xs_clusters for x in c]
        if len(manual) != len(flat):
            raise InputError(f"--sync-edge-ms 需要 {len(flat)} 个值（与 sync 打点按时间顺序一一对应），实际 {len(manual)} 个")
        values = iter(manual)
        used = {i: [(x, float(next(values))) for x in c] for i, c in enumerate(xs_clusters)}
        method = "manual_edge_ms"
    else:
        if not onsets:
            raise InputError("没有可用于对时的边缘人声起点（floor_heard.speech_on）：请给 --edge-projection 或 --sync-edge-ms")
        indexed = []
        for i, xs in enumerate(xs_clusters):
            found = pattern_candidates(onsets, xs, tol, len(xs))
            if not found and len(xs) >= 3:
                found = pattern_candidates(onsets, xs, tol, len(xs) - 1)
                if found:
                    notes.append(f"第 {i + 1} 组对时只匹配到 n-1 个口令起点（部分匹配）")
            if found:
                indexed.append((i, found))
        if not indexed:
            raise InputError("没有任何一组对时在边缘人声起点里找到匹配：确认口令被边缘听到，或用 --sync-edge-ms 手工给值")
        if len(indexed) < len(xs_clusters):
            notes.append(f"{len(xs_clusters) - len(indexed)} 组对时没有匹配到边缘人声起点，已跳过")
        used = dict(select_pattern(indexed, tol, max_ppm, notes))
        method = "floor_heard_pattern"
    chosen = [used[i] for i in sorted(used)]
    cents = [centroid(pairs) for pairs in chosen]
    x0, e0, slope, kind = fit_centroids(cents)
    if abs(slope - 1) * 1e6 > max_ppm:
        raise InputError(f"拟合斜率偏离 1 达 {abs(slope - 1) * 1e6:.0f} ppm，超过 {max_ppm} ppm：检查对时配对或笔记本是否休眠")
    clock = Clock(basis, x0, e0, slope)
    residuals = [e - clock.at(x) for pairs in chosen for x, e in pairs]
    max_abs = max(abs(r) for r in residuals)
    report = {
        "basis": basis, "method": method, "fit": kind, "slope": slope, "slope_ppm": rnd((slope - 1) * 1e6, 2),
        "x0": x0, "e0_edge_ms": e0,
        "clusters": [{"taps": len(xs), "used": i in used, "matched": len(used.get(i, [])),
                      "centroid_tapper_ms": rnd(centroid(used[i])[0]) if i in used else None,
                      "centroid_edge_ms": rnd(centroid(used[i])[1]) if i in used else None}
                     for i, xs in enumerate(xs_clusters)],
        "residual_ms": {"n": len(residuals), "max_abs": rnd(max_abs),
                        "rms": rnd(math.sqrt(sum(r * r for r in residuals) / len(residuals)))},
        "attach_tolerance_ms": rnd(max(MIN_ATTACH_TOL_MS, 2 * max_abs)),
        "notes": notes,
    }
    if kind == "two_point" and len(residuals) == 2:
        notes.append("每组只有一个对时点：两点拟合没有残差可估，误差未知")
    return clock, report


# ------------------------------------------------------------------ 区间工具
def merge(spans):
    out = []
    for a, b in sorted(spans):
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def intersect(xs, ys):
    out = []
    for a, b in xs:
        for c, d in ys:
            lo, hi = max(a, c), min(b, d)
            if lo < hi:
                out.append((lo, hi))
    return merge(out)


def subtract(xs, ys):
    out = []
    ys = merge(ys)
    for a, b in merge(xs):
        cur = a
        for c, d in ys:
            if d <= cur or c >= b:
                continue
            if c > cur:
                out.append((cur, c))
            cur = max(cur, d)
        if cur < b:
            out.append((cur, b))
    return out


def total_s(spans):
    return sum(b - a for a, b in spans) / 1000.0


def inside(spans, t):
    return any(a <= t <= b for a, b in spans)


# ------------------------------------------------------------------ 段、排除、评分
def block_timeline(events, clock):
    marks = sorted(((clock.edge(e), e["block"]) for e in events if e["code"] in ("block", "page_open")),
                   key=lambda m: m[0])
    if not marks:
        marks = [(clock.edge(events[0]), events[0]["block"])]
    starts = [m[0] for m in marks]
    last_time = max(clock.edge(e) for e in events)
    intervals = [(marks[i][0], marks[i + 1][0] if i + 1 < len(marks) else last_time, marks[i][1])
                 for i in range(len(marks))]

    def block_at(t):
        i = bisect.bisect_right(starts, t) - 1
        return marks[i][1] if i >= 0 else "before_log"
    return block_at, intervals


def exclusion_spans(events, clock):
    spans, start = [], None
    for event in events:
        if event["code"] == "exclude_on" and start is None:
            start = clock.edge(event)
        elif event["code"] == "exclude_off" and start is not None:
            spans.append((start, clock.edge(event)))
            start = None
    if start is not None:
        spans.append((start, math.inf))
    return spans


def collect_ratings(events):
    rated_for, values, current = {}, defaultdict(dict), []
    for event in events:
        if event["code"] in ("block", "page_open"):
            block = event["block"]
            if block in EXPERIMENT_BLOCKS:
                if block not in current:
                    current.append(block)
            elif block in RATING_BLOCKS:
                rated_for.setdefault(block, list(current))
                current = []
            elif block in ("S0", "S9", "Q", "END", "PRE"):
                current = []
        elif not event["voided"] and event["code"] in RATING_CODES:
            item, value = RATING_CODES[event["code"]]
            values[event["block"]][item] = value
    ratings = [{"rating_block": b, "rated_blocks": rated_for.get(b, []), "values": values.get(b, {})}
               for b in RATING_BLOCKS if b in rated_for or b in values]
    questionnaire = {}
    for event in events:
        if not event["voided"] and event["code"] in QUESTION_CODES:
            item, value = QUESTION_CODES[event["code"]]
            questionnaire[item] = value
    return ratings, questionnaire


# ------------------------------------------------------------------ 逐轮行
def new_row(row_id, kind, route, seq):
    return {"row_id": row_id, "row_kind": kind, "route": route, "seq": seq, "decision": "", "willing": False,
            "user_end_ms": None, "user_end_basis": "", "her_first_ms": None, "her_first_basis": "",
            "her_content_ms": None, "her_content_basis": "", "barge_onset_ms": None, "barge_basis": "",
            "barge_dur_ms": None, "her_stop_ms": None,
            "interrupted_by": "", "first_status": "", "first_low_ms": None, "first_high_ms": None,
            "content_status": "", "content_low_ms": None, "content_high_ms": None, "fault": "", "first_role": "",
            "resumed_after_release": "", "intent_lead_ms": None, "sound_kind": "", "own_voice": False, "taps": []}


def interval_status(lo, hi, overlap_label):
    # field_meter 与 floor_metrics 的同一判定：完整区间在 0–200 ms 内才算确定命中
    if hi < 0:
        return overlap_label
    if lo >= 0 and hi <= 200:
        return "within_200"
    if lo > 200:
        return "late"
    return "boundary_uncertain"


def load_projection(path):
    rows = []
    with open(path, encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                raise InputError(f"边缘投影第 {number} 行不是 JSON") from None
            if type(obj) is not dict or obj.get("ev") not in PROJECTION_KINDS:
                raise InputError(f"边缘投影第 {number} 行不是已知的数值投影事件")
            rows.append(obj)
    return rows


def projection_index(projection):
    by = defaultdict(list)
    for row in projection:
        by[row["ev"]].append(row)
    return by


def human_speech(by):
    onsets, spans = [], []
    for row in by["floor_heard"]:
        if row.get("own") is True or not is_num(row.get("speech_on")):
            continue
        onset = 1000.0 * row["speech_on"]
        onsets.append(onset)
        end = 1000.0 * row["end"] if is_num(row.get("end")) else onset
        spans.append((onset, max(onset, end)))
    return sorted(onsets), spans


def capture_spans(by):
    """沿用 field_meter.py 的 capture_range/extend_capture 判定。"""
    spans = []
    rows = sorted(by["floor_capture_interval"], key=lambda r: r.get("first_adc_ms") if is_num(r.get("first_adc_ms")) else math.inf)
    for row in rows:
        start, end, n = row.get("first_adc_ms"), row.get("last_adc_end_ms"), row.get("samples48")
        if not (is_num(start) and is_num(end) and type(n) is int and n > 0 and end > start):
            continue
        if abs((end - start) - n / 48) > .5:
            continue
        if spans and spans[-1][0] <= start <= spans[-1][1] + .25:
            spans[-1] = (spans[-1][0], max(spans[-1][1], end))
        else:
            spans.append((start, end))
    for row in by["covered_adc_span"]:
        if is_num(row.get("start")) and is_num(row.get("end")):
            spans.append((row["start"], row["end"]))
    return merge(spans)


def load_verdict(path):
    try:
        verdict = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError:
        raise InputError("verdict.json 不是 JSON") from None
    turns = verdict.get("turns") if type(verdict) is dict else None
    if type(turns) is not list:
        raise InputError("verdict.json 缺少 turns 列表")
    for n, turn in enumerate(turns, 1):
        if type(turn) is not dict or type(turn.get("seq")) is not int or turn.get("decision") not in FM_DECISIONS:
            raise InputError(f"verdict.json 第 {n} 个回合的 seq/decision 不合格")
        if type(turn.get("body")) is not str or type(turn.get("session")) is not str:
            raise InputError(f"verdict.json 第 {n} 个回合缺 body/session 标识")
        for metric in ("natural", "substantive"):
            cell = turn.get(metric)
            if cell is None:
                continue
            if type(cell) is not dict or cell.get("status") not in FM_STATUSES:
                raise InputError(f"verdict.json 第 {n} 个回合的 {metric}.status 不在枚举内（不回显原值）")
            for key in ("low_ms", "high_ms"):
                if cell.get(key) is not None and not is_num(cell.get(key)):
                    raise InputError(f"verdict.json 第 {n} 个回合的 {metric}.{key} 无效")
            if "label" in cell and cell["label"] not in FM_LABELS:
                raise InputError(f"verdict.json 第 {n} 个回合的 {metric}.label 不在枚举内")
            for key in ("utt", "chunk"):
                if key in cell and cell[key] is not None and type(cell[key]) is not int:
                    raise InputError(f"verdict.json 第 {n} 个回合的 {metric}.{key} 不是整数")
    return verdict


def scope_tag(body, session):
    return hashlib.sha256(("scope\0" + body + "\0" + session).encode("utf-8")).hexdigest()[:8]


def speech_ends(spans):
    ends = {}
    for onset, end in spans:
        ends[onset] = max(end, ends.get(onset, end))
    return ends


def find_barge(start, stop, onsets, ends, upper):
    """被打断时你的人声起点：停声前最后一个人声起点。

    停声时刻已知（stop）时取 (start, stop + 容差] 里的最后一个；停声未知时，只在
    (start, upper) 里恰有一个人声起点才取用（upper 为她下一句的起音），否则记 ambiguous，不猜。
    返回 (起点, 依据, 该段人声时长)。
    """
    if start is None:
        return None, "", None
    if stop is not None:
        found = [h for h in onsets if start < h <= stop + BARGE_STOP_TOL_MS]
        if not found:
            return None, "none_found", None
        onset, basis = found[-1], "last_before_stop"
    else:
        limit = min(upper if upper is not None else math.inf, start + BARGE_SEARCH_MS)
        found = [h for h in onsets if start < h < limit]
        if len(found) != 1:
            return None, "ambiguous" if found else "none_found", None
        onset, basis = found[0], "unique_before_next"
    return onset, basis, (ends[onset] - onset) if onset in ends else None


def build_fm_rows(verdict, by):
    heard, mouth, acoustic, selected, playback = (defaultdict(list) for _ in range(5))
    for row in by["floor_heard"]:
        heard[(row.get("body"), row.get("session"), row.get("seq"))].append(row)
    for row in by["floor_mouth_end"]:
        mouth[(row.get("body"), row.get("session"), row.get("seq"))].append(row)
    for row in by["floor_acoustic"]:
        acoustic[(row.get("utt"), row.get("seq"))].append(row)
    for row in by["floor_selected"]:
        selected[row.get("utt")].append(row)
    for row in by["playback"]:
        playback[row.get("action")].append(row)
    human_onsets, spans = human_speech(by)
    ends = speech_ends(spans)
    scopes = {(t["body"], t["session"]) for t in verdict["turns"]}

    def utt_onset(utt, chunk=0):
        if type(utt) is not int:
            return None, ""
        found = acoustic.get((utt, chunk if type(chunk) is int else 0), [])
        if len(found) == 1 and found[0].get("status") == "matched" and is_num(found[0].get("arrival_ms")):
            return float(found[0]["arrival_ms"]), "acoustic_arrival"
        sel = selected.get(utt, [])
        if len(sel) == 1 and is_num(sel[0].get("edge_time")):
            return 1000.0 * sel[0]["edge_time"], "selected_edge_time"
        return None, ""

    her_onsets = sorted(o for o in (utt_onset(u)[0] for u in selected if type(u) is int) if o is not None)
    role_of = {"thinking": "hold", "answer": "answer"}
    rows, referenced = [], set()
    for turn in verdict["turns"]:
        key = (turn["body"], turn["session"], turn["seq"])
        rid = f"h{turn['seq']}" if len(scopes) == 1 else f"h{scope_tag(turn['body'], turn['session'])}-{turn['seq']}"
        row = new_row(rid, "turn", "field_meter", turn["seq"])
        row["decision"] = turn["decision"]
        row["willing"] = turn["decision"] == "willing"
        m = mouth.get(key, [])
        h = heard.get(key, [])
        row["own_voice"] = any(r.get("own") is True for r in h)  # 边缘把她自己的声音记成了听闻
        if (len(m) == 1 and m[0].get("status") == "mic_activity_interval"
                and is_num(m[0].get("end_low_ms")) and is_num(m[0].get("end_high_ms"))):
            row["user_end_ms"] = (m[0]["end_low_ms"] + m[0]["end_high_ms"]) / 2
            row["user_end_basis"] = "mouth_interval"
        elif len(h) == 1 and is_num(h[0].get("end")):
            row["user_end_ms"] = 1000.0 * h[0]["end"]
            row["user_end_basis"] = "vad_end"
        interrupted = []
        for metric, prefix in (("natural", "first"), ("substantive", "content")):
            cell = turn.get(metric)
            if cell is None:
                row[prefix + "_status"] = "outside_willing"
                continue
            row[prefix + "_status"] = cell["status"]
            row[prefix + "_low_ms"] = cell.get("low_ms")
            row[prefix + "_high_ms"] = cell.get("high_ms")
            utt = cell.get("utt")
            if type(utt) is int:
                referenced.add(utt)
                onset, basis = utt_onset(utt, cell.get("chunk", 0))
                sel = selected.get(utt, [])
                if prefix == "first":
                    row["her_first_ms"], row["her_first_basis"] = onset, basis
                    # 首次出声那句话的功能：thinking 记 hold（轻承接/思考承接），answer 记 answer
                    row["first_role"] = role_of.get(sel[0].get("function"), "unlabelled") if len(sel) == 1 else "unlabelled"
                else:
                    row["her_content_ms"], row["her_content_basis"] = onset, basis
                if len(sel) == 1:
                    for p in playback.get(sel[0].get("action"), []):
                        if p.get("interrupted_by") in PLAYBACK_INTERRUPT:
                            interrupted.append((utt, p["interrupted_by"]))
        values = [v for _, v in interrupted]
        if "speech_to_her" in values:
            row["interrupted_by"] = "speech_to_her"
            utt = next(u for u, v in interrupted if v == "speech_to_her")
            onset, _ = utt_onset(utt)
            if onset is not None:
                j = bisect.bisect_right(her_onsets, onset)
                upper = her_onsets[j] if j < len(her_onsets) else None   # 她下一句的起音是停声的上界
                barge, basis, dur = find_barge(onset, None, human_onsets, ends, upper)
                row["barge_onset_ms"], row["barge_basis"], row["barge_dur_ms"] = barge, basis, dur
        elif values:
            row["interrupted_by"] = next((v for v in values if v != "none"), "none")
        rows.append(row)
    unlinked = []
    for utt, sel in selected.items():
        if type(utt) is not int or utt in referenced or len(sel) != 1:
            continue
        if sel[0].get("parent_utt") in referenced:
            continue
        onset, basis = utt_onset(utt)
        if onset is not None:
            unlinked.append((onset, utt, basis))
    return rows, sorted(unlinked)


def validate_turn(raw, number, notes):
    if type(raw) is not dict:
        raise InputError(f"Turn 第 {number} 行不是对象")
    turn = dict(TR_DEFAULTS)
    for key, value in raw.items():
        if key in TR_FIELDS or key in TR_EXT_NUMERIC or key in TR_EXT_ENUM:
            turn[key] = value
        elif value is None or type(value) in (bool, int, float):
            notes.add(key)
        else:
            raise InputError(f"Turn 第 {number} 行含未知的非数值字段（不回显）")
    if type(turn.get("seq")) is not int or turn["seq"] <= 0:
        raise InputError(f"Turn 第 {number} 行 seq 无效")
    if turn.get("intent") not in TR_INTENTS or turn["first_role"] not in TR_ROLES or turn["fault"] not in TR_FAULTS:
        raise InputError(f"Turn 第 {number} 行的 intent/first_role/fault 不在枚举内（不回显）")
    for key in ("end_ms", "intent_ms", "first_ms", "content_ms") + TR_EXT_NUMERIC:
        if turn.get(key) is not None and not is_num(turn[key]):
            raise InputError(f"Turn 第 {number} 行 {key} 无效")
    if not is_num(turn["error_ms"]) or turn["error_ms"] < 0:
        raise InputError(f"Turn 第 {number} 行 error_ms 无效")
    for key in ("observation_complete", "resumed_after_release"):
        if type(turn[key]) is not bool:
            raise InputError(f"Turn 第 {number} 行 {key} 不是布尔值")
    for key, options in TR_EXT_ENUM.items():
        if turn.get(key) is not None and turn[key] not in options:
            raise InputError(f"Turn 第 {number} 行 {key} 不在枚举内（不回显）")
    if turn["first_role"] == "none" and turn["first_ms"] is not None:
        raise InputError(f"Turn 第 {number} 行：first_role=none 却有 first_ms（与 floor_metrics 相同的拒绝）")
    if (turn["content_ms"] is not None and turn["first_ms"] is not None and
            (turn["content_ms"] < turn["first_ms"] or (turn["first_role"] == "answer" and turn["content_ms"] != turn["first_ms"]))):
        raise InputError(f"Turn 第 {number} 行声学顺序不一致（与 floor_metrics 相同的拒绝）")
    return turn


def load_turns(path, layer_arg):
    text = Path(path).read_text(encoding="utf-8-sig")
    meta = {"quiet_observed_s": None, "uninvited_quiet": None, "layer": layer_arg, "format": "ndjson"}
    try:
        whole = json.loads(text)
    except json.JSONDecodeError:
        whole = None
    if isinstance(whole, dict):
        if type(whole.get("turns")) is not list:
            raise InputError("Turn JSON 缺少 turns 列表")
        raw = whole["turns"]
        meta.update(format="floor_metrics_json", quiet_observed_s=whole.get("quiet_observed_s"),
                    uninvited_quiet=whole.get("uninvited_quiet"))
        if "layer" in whole:
            if layer_arg and layer_arg != whole["layer"]:
                raise InputError("--layer 与文件内的 layer 不一致")
            meta["layer"] = whole["layer"]
    else:
        raw = []
        for number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                raw.append(json.loads(line))
            except json.JSONDecodeError:
                raise InputError(f"Turn ndjson 第 {number} 行不是 JSON") from None
    if meta["layer"] not in LAYERS:
        raise InputError("必须给出测量层 layer：acoustic / callback_proxy / synthetic_marker（不默认 acoustic）")
    ignored = set()
    turns = [validate_turn(r, n, ignored) for n, r in enumerate(raw, 1)]
    if len({t["seq"] for t in turns}) != len(turns):
        raise InputError("Turn 的 seq 有重复")
    meta["ignored_numeric_fields"] = sorted(ignored)
    return turns, meta


def tr_status(turn):
    """逐轮复刻 floor_metrics.score 的结果判定。"""
    if turn["intent"] != "willing":
        return "outside_willing"
    if turn["fault"] != "none":
        return "incorrect_first"
    end, first = turn["end_ms"], turn["first_ms"]
    if end is None or first is None:
        if end is not None and turn["observation_complete"] and turn["first_role"] == "none":
            return "no_engagement"
        return "unmeasured"
    gap, err = first - end, turn["error_ms"]
    return interval_status(gap - err, gap + err, "before_end")


def build_tr_rows(turns, by):
    onsets, spans = human_speech(by)
    ends = speech_ends(spans)
    rows = []
    for t in turns:
        row = new_row(f"t{t['seq']}", "turn", "floor_metrics", t["seq"])
        row["decision"] = t["intent"]
        row["willing"] = t["intent"] == "willing"
        if t["end_ms"] is not None:
            row["user_end_ms"], row["user_end_basis"] = float(t["end_ms"]), "turn_end_ms"
        if t["first_ms"] is not None:
            row["her_first_ms"], row["her_first_basis"] = float(t["first_ms"]), "turn_first_ms"
        content = t["first_ms"] if t["first_role"] == "answer" else t["content_ms"]
        if content is not None:
            row["her_content_ms"], row["her_content_basis"] = float(content), "turn_content"
        row["her_stop_ms"] = t.get("stop_ms")
        row["interrupted_by"] = t.get("interrupted_by") or ""
        if t.get("barge_ms") is not None:
            row["barge_onset_ms"], row["barge_basis"] = t["barge_ms"], "provided"
            near = [h for h in onsets if abs(h - t["barge_ms"]) <= BARGE_STOP_TOL_MS]
            if near and near[0] in ends:
                row["barge_dur_ms"] = ends[near[0]] - near[0]
        elif t.get("stop_ms") is not None and onsets:
            start = t["first_ms"] if t["first_ms"] is not None else t["content_ms"]
            barge, basis, dur = find_barge(start, t["stop_ms"], onsets, ends, None)
            row["barge_onset_ms"], row["barge_basis"], row["barge_dur_ms"] = barge, basis, dur
        row["fault"], row["first_role"] = t["fault"], t["first_role"]
        row["resumed_after_release"] = t["resumed_after_release"]
        if t["end_ms"] is not None and t["intent_ms"] is not None:
            row["intent_lead_ms"] = t["end_ms"] - t["intent_ms"]
        row["first_status"] = tr_status(t)
        err = t["error_ms"]
        if row["willing"] and t["fault"] == "none" and t["end_ms"] is not None and t["first_ms"] is not None:
            gap = t["first_ms"] - t["end_ms"]
            row["first_low_ms"], row["first_high_ms"] = gap - err, gap + err
        if not row["willing"]:
            row["content_status"] = "outside_willing"
        elif t["end_ms"] is not None and content is not None:
            gap = content - t["end_ms"]
            row["content_low_ms"], row["content_high_ms"] = gap - err, gap + err
            row["content_status"] = ("incorrect_first" if t["fault"] != "none"
                                     else interval_status(gap - err, gap + err, "before_end"))
        else:
            row["content_status"] = "unmeasured"
        rows.append(row)
    return rows


def load_her_sounds(path):
    rows = []
    with open(path, encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if type(obj) is not dict or set(obj) != {"edge_ms", "kind"} or not is_num(obj["edge_ms"]) \
                    or obj["kind"] not in SOUND_KINDS:
                raise InputError(f"her-sounds 第 {number} 行必须恰为 {{edge_ms, kind}} 且 kind 在枚举内")
            rows.append((float(obj["edge_ms"]), obj["kind"]))
    return sorted(rows)


# ------------------------------------------------------------------ 归属
def attach_taps(events, rows, clock, eps, scale, exclusions):
    """实时打点归属。

    B1、B2、B3、B6 的打点归到之前最近的、该码可归属的话轮边界，进入“码 × 时延”。
    B4、B5 的打点只在段级报告：没有她的话语结束时刻，就无法判断一次打点说的是哪段沉默；
    B5 的打点另外关联之前最近的安静段发声（her_sound_aux，依赖待绑定字段），也不进入“码 × 时延”。
    """
    latency_bounds, sound_bounds = defaultdict(list), []
    for index, row in enumerate(rows):
        if row["own_voice"]:
            continue  # 她自己的声音被记成听闻，不是人的话轮边界
        if row["row_kind"] == "her_sound":
            if row["block"] in QUIET_BLOCKS:
                sound_bounds.append((row["her_first_ms"], "her_sound", index))
                continue
            stamps = (("her_sound", row["her_first_ms"]),)
        else:
            stamps = (("user_end", row["user_end_ms"]), ("her_first", row["her_first_ms"]),
                      ("barge_onset", row["barge_onset_ms"]), ("her_stop", row["her_stop_ms"]))
            if row["her_content_ms"] is not None and row["her_content_ms"] != row["her_first_ms"]:
                stamps += (("her_content", row["her_content_ms"]),)
        if row["block"] not in LATENCY_TAP_BLOCKS:
            continue
        for kind, t in stamps:
            if t is None:
                continue
            for code, kinds in ELIGIBLE.items():
                if kind in kinds:
                    latency_bounds[code].append((t, kind, index))
    for code in latency_bounds:
        latency_bounds[code].sort()
    sound_bounds.sort()
    times = {code: [b[0] for b in latency_bounds[code]] for code in latency_bounds}
    sound_times = [b[0] for b in sound_bounds]

    def latest(bounds, bound_times, t, window):
        i = bisect.bisect_right(bound_times, t + eps) - 1
        if i < 0 or t - bounds[i][0] > window:
            return None
        return bounds[i]

    taps = []
    for event in events:
        if event["code"] not in LIVE_CODES:
            continue
        code, block = event["code"], event["block"]
        t = clock.edge(event)
        window = WINDOW_MS[code] * scale
        tap = {"idx": event["idx"], "code": code, "block": block, "t_utc_ms": event["t_utc_ms"],
               "perf_ms": event["perf_ms"], "segment": event["segment"], "edge_ms": t, "status": "",
               "row_id": "", "attached_kind": "", "lag_ms": None, "window_ms": window, "during_gap": ""}
        taps.append(tap)
        if event["voided"]:
            tap["status"] = "voided"
            continue
        if block not in EXPERIMENT_BLOCKS:
            tap["status"] = "outside_experiment_block"
            continue
        if inside(exclusions, t):
            tap["status"] = "excluded_third_party"
            continue
        if block in BLOCK_LEVEL_TAP_BLOCKS:
            hit = latest(sound_bounds, sound_times, t, window) if block in QUIET_BLOCKS else None
            if hit is None:
                tap["status"] = "block_level"
                continue
            bt, kind, index = hit
            tap.update(status="her_sound_aux", row_id=rows[index]["row_id"], attached_kind=kind, lag_ms=t - bt)
            rows[index]["taps"].append(tap)
            continue
        hit = latest(latency_bounds.get(code, []), times.get(code, []), t, window)
        if hit is None:
            tap["status"] = "unattached"
            continue
        bt, kind, index = hit
        row = rows[index]
        tap.update(row_id=row["row_id"], attached_kind=kind, lag_ms=t - bt)
        tap["status"] = "attached_to_excluded_row" if row["excluded"] else "attached"
        if row["row_kind"] == "turn" and row["user_end_ms"] is not None:
            first = row["her_first_ms"]
            tap["during_gap"] = t >= row["user_end_ms"] - eps and (first is None or t < first)
        row["taps"].append(tap)
    return taps


def silence_fields(row):
    if row["row_kind"] != "turn" or row["user_end_ms"] is None:
        return "", ""
    end, first = row["user_end_ms"], row["her_first_ms"]
    episode = ""
    if row["willing"]:
        if first is not None and first - end >= SILENCE_MIN_MS:
            episode = "willing_gap"
        elif first is None and row["first_status"] in ("no_engagement", "no_owned_speech"):
            episode = "willing_no_sound"
    elif first is None:
        if row["decision"] in ("silent_or_defer", "silence", "defer"):
            episode = "chosen_silence"
        elif row["decision"] in ("decision_unattributed", "refuse", "unknown"):
            episode = "other_silence"
    if not episode:
        return "", ""
    if row["block"] in BLOCK_LEVEL_TAP_BLOCKS:
        return episode, "block_level"  # B4/B5 的打点不逐段归属
    codes = {tap["code"] for tap in row["taps"] if tap["during_gap"] is True}
    stalled, focused = "stall" in codes, "natural" in codes
    return episode, "mixed" if stalled and focused else "stalled" if stalled else "focused" if focused else "unjudged"


# ------------------------------------------------------------------ 统计
def nearest_rank(ordered, p):
    return ordered[max(0, math.ceil(p * len(ordered)) - 1)]


def describe(values):
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    return {"n": len(ordered), "min": rnd(ordered[0]), "p50_nearest_rank": rnd(nearest_rank(ordered, .5)),
            "median": rnd(statistics.median(ordered)), "p95_nearest_rank": rnd(nearest_rank(ordered, .95)),
            "max": rnd(ordered[-1])}


def mid(row, prefix):
    lo, hi = row[prefix + "_low_ms"], row[prefix + "_high_ms"]
    return None if lo is None or hi is None else (lo + hi) / 2


def metric_summary(rows, prefix):
    willing = [r for r in rows if r["willing"]]
    measured = [r for r in willing if mid(r, prefix) is not None]
    hits = sum(r[prefix + "_status"] == "within_200" for r in measured)
    uncertain = sum(r[prefix + "_status"] == "boundary_uncertain" for r in measured)
    unknown = len(willing) - len(measured)
    summary = {"willing": len(willing), "measured": len(measured), "within_200": hits,
               "within_200_of_willing": [hits, len(willing)],
               "all_willing_fraction_bounds": [hits / len(willing), (hits + unknown + uncertain) / len(willing)]
               if willing else None,
               "status_counts": dict(Counter(r[prefix + "_status"] for r in willing)),
               "midpoint_ms": describe([mid(r, prefix) for r in measured])}
    if prefix == "first":
        # 早于你停声的首次出声按功能分开：hold（轻承接/思考承接）不等于 answer（抢着给实答）
        summary["overlap_by_role"] = dict(Counter(r["first_role"] or "unlabelled" for r in willing
                                                  if r["first_status"] in ("overlap", "before_end")))
    return summary


def fm_quantify(rows, prefix):
    """逐字复刻 field_meter.quantify，用于与 verdict.json 的汇总核对。"""
    willing = [r for r in rows if r["willing"]]
    valid = [r for r in willing if r[prefix + "_low_ms"] is not None]
    values = sorted(mid(r, prefix) for r in valid)
    hits = sum(r[prefix + "_status"] == "within_200" for r in valid)

    def q(p):
        return round(values[max(0, math.ceil(p * len(values)) - 1)], 3) if values else None
    return {"willing": len(willing), "physical_pairs": len(valid), "within_200": hits,
            "p50_ms": q(.50), "p95_ms": q(.95), "reasons": dict(Counter(r[prefix + "_status"] for r in willing))}


def import_readonly(path, name):
    sys.dont_write_bytecode = True  # 不在开发方目录写 __pycache__
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def floor_metrics_crosscheck(path, turns, meta, rows):
    module = import_readonly(path, "_bound_floor_metrics")
    result = {"source_sha256": sha256_file(path),
              "matches_bound_sha256": sha256_file(path) == BINDINGS["tr_turns"]["sha256"]}

    def as_turn(t):
        return module.Turn(**{f: t[f] for f in TR_FIELDS})
    scored = module.score([as_turn(t) for t in turns], meta["quiet_observed_s"], meta["uninvited_quiet"], meta["layer"])
    exp_seqs = {r["seq"] for r in rows if r["row_kind"] == "turn" and not r["excluded"]}
    scored_exp = module.score([as_turn(t) for t in turns if t["seq"] in exp_seqs], None, None, meta["layer"])
    mine = metric_summary([r for r in rows if r["row_kind"] == "turn"], "first")
    mine_counts = {k: v for k, v in mine["status_counts"].items()}
    first_mids = sorted(mid(r, "first") for r in rows if r["row_kind"] == "turn" and r["willing"]
                        and mid(r, "first") is not None)
    fm_dist = scored["latency_ms"]["end_to_first"]
    same_dist = (fm_dist.get("n", 0) == len(first_mids) and
                 (not first_mids or (math.isclose(fm_dist["min"], first_mids[0]) and
                                     math.isclose(fm_dist["max"], first_mids[-1]) and
                                     math.isclose(fm_dist["median"], statistics.median(first_mids)) and
                                     math.isclose(fm_dist["p90"], nearest_rank(first_mids, .9)))))
    result.update(score_all=scored, score_experiment_subset=scored_exp,
                  outcomes_match=scored["outcomes"] == mine_counts,
                  proven_within_200_match=scored["proven_within_200"] == [mine["within_200"], mine["willing"]],
                  end_to_first_distribution_match=same_dist)
    return result


# ------------------------------------------------------------------ 主流程
def run_join(args):
    notes = []
    events = load_tapper(args.tapper)
    inputs = {"tapper": file_info(args.tapper)}
    by = defaultdict(list)
    if args.edge_projection:
        by = projection_index(load_projection(args.edge_projection))
        inputs["edge_projection"] = file_info(args.edge_projection)
    if bool(args.verdict) == bool(args.turns):
        raise InputError("必须二选一：--verdict（FM 路线）或 --turns（TR 路线）")
    if args.verdict and not args.edge_projection:
        raise InputError("FM 路线需要同一场的 --edge-projection（edge-floor-final.ndjson）提供绝对时刻")

    segments = sorted({e["segment"] for e in events})
    basis = {"perf": "perf_ms", "utc": "t_utc_ms"}.get(args.basis) or ("perf_ms" if len(segments) == 1 else "t_utc_ms")
    if basis == "perf_ms" and len(segments) > 1:
        raise InputError("日志中途重新载入过页面，perf_ms 原点不连续；改用 --basis utc 或 auto")
    wall = wall_clock_report(events)
    if basis == "t_utc_ms":
        notes.append("页面曾重新载入：改用笔记本墙钟 t_utc_ms 拟合（墙钟若在会话中被校正，会引入误差）")
        if any(w["utc_minus_perf_spread_ms"] > 250 for w in wall):
            notes.append("某段内 t_utc_ms 与 perf_ms 之差变化超过 250 ms：墙钟可能被校正过")

    onsets, speech_spans = human_speech(by)
    # 已知的口令检测固定延迟（由开发方确认 speech_on 的定义后给出）从对时起点里扣除；默认 0
    sync_onsets = [o - args.sync_bias_ms for o in onsets]
    clock, clock_report = solve_clock(events, basis, sync_onsets, args.sync_edge_ms, SYNC_TOL_MS, MAX_PPM)
    clock_report["sync_bias_ms"] = args.sync_bias_ms
    clock_report["accuracy"] = "unverified"
    clock_report["notes"].append("对齐精度未经实测：残差只反映各组对时内部的抖动，测不出按键与出声之间、"
                                 "以及 speech_on 定义带来的固定偏差")
    eps = clock_report["attach_tolerance_ms"]
    block_at, intervals = block_timeline(events, clock)
    exclusions = exclusion_spans(events, clock)
    disrupted = {e["block"] for e in events if e["code"] == "fault"}
    zero = next((clock.edge(e) for e in events if e["code"] == "block" and e["block"] == "S0"), clock.edge(events[0]))

    declared_quiet = subtract([(a, b) for a, b, blk in intervals if blk in QUIET_BLOCKS], exclusions)
    route = "field_meter" if args.verdict else "floor_metrics"
    crosscheck = None
    if args.verdict:
        verdict = load_verdict(args.verdict)
        inputs["verdict"] = file_info(args.verdict)
        rows, unlinked = build_fm_rows(verdict, by)
        meta = {"layer": "acoustic_interval_field_meter", "clock_domain": verdict.get("clock_domain")}
    else:
        turns, meta = load_turns(args.turns, args.layer)
        inputs["turns"] = file_info(args.turns)
        rows, unlinked = build_tr_rows(turns, by), []
        if meta["ignored_numeric_fields"]:
            notes.append("Turn 行中有未识别的数值字段已忽略：" + ", ".join(meta["ignored_numeric_fields"]))

    if args.her_sounds:
        inputs["her_sounds"] = file_info(args.her_sounds)
        sounds = [(t, kind, "her_sounds_file") for t, kind in load_her_sounds(args.her_sounds)]
    else:
        sounds = [(t, "unclassified_selected", basis_) for t, _, basis_ in unlinked if inside(declared_quiet, t)]
        if route == "field_meter":
            notes.append("安静段发声来自投影里未归属回合的 floor_selected 话语，未分类；不含身体反射音（待绑定）")
    for k, (t, kind, basis_) in enumerate(sounds, 1):
        row = new_row(f"s{k}", "her_sound", route, "")
        row["her_first_ms"], row["her_first_basis"], row["sound_kind"] = t, basis_, kind
        rows.append(row)

    for row in rows:
        ref = next((row[k] for k in ("user_end_ms", "her_first_ms", "her_content_ms") if row[k] is not None), None)
        row["ref_ms"] = ref
        row["block"] = block_at(ref) if ref is not None else "no_time"
        row["block_disrupted"] = row["block"] in disrupted
        if row["own_voice"]:
            row["excluded"], row["exclusion_reason"] = True, "own_voice"
        elif ref is None:
            row["excluded"], row["exclusion_reason"] = True, "no_time"
        elif inside(exclusions, ref):
            row["excluded"], row["exclusion_reason"] = True, "third_party"
        elif row["block"] not in EXPERIMENT_BLOCKS:
            row["excluded"], row["exclusion_reason"] = True, "non_experiment_block"
        else:
            row["excluded"], row["exclusion_reason"] = False, ""
        row["rel_s"] = None if ref is None else (ref - zero) / 1000.0
        if row["user_end_ms"] is not None and row["her_first_ms"] is not None:
            row["raw_gap_ms"] = row["her_first_ms"] - row["user_end_ms"]
        else:
            row["raw_gap_ms"] = None

    taps = attach_taps(events, rows, clock, eps, args.window_scale, exclusions)
    for row in rows:
        row["silence_episode"], row["silence_judgement"] = silence_fields(row)

    if args.turns and args.floor_metrics:
        crosscheck = floor_metrics_crosscheck(args.floor_metrics, turns, meta, rows)

    ratings, questionnaire = collect_ratings(events)
    summary = build_summary(events, rows, taps, clock_report, wall, intervals, exclusions, declared_quiet,
                            speech_spans, by, disrupted, ratings, questionnaire, inputs, route, meta, notes,
                            args, crosscheck, verdict if args.verdict else None)
    write_outputs(Path(args.out), rows, taps, summary, clock, zero,
                  turns if args.turns else None, meta)
    return summary


def build_summary(events, rows, taps, clock_report, wall, intervals, exclusions, declared_quiet, speech_spans,
                  by, disrupted, ratings, questionnaire, inputs, route, meta, notes, args, crosscheck, verdict):
    turn_rows = [r for r in rows if r["row_kind"] == "turn"]
    exp_rows = [r for r in turn_rows if not r["excluded"]]
    live = [t for t in taps]
    blocks = []
    for block in EXPERIMENT_BLOCKS:
        spans = [(a, b) for a, b, blk in intervals if blk == block]
        if not spans:
            continue
        minutes = sum(b - a for a, b in spans) / 60000.0
        in_block = [r for r in exp_rows if r["block"] == block]
        tap_counts = Counter(t["code"] for t in live if t["block"] == block and t["status"] != "voided")
        blocks.append({"block": block, "minutes": rnd(minutes, 2), "disrupted": block in disrupted,
                       "tap_scope": "latency" if block in LATENCY_TAP_BLOCKS else "block_level",
                       "turn_rows": len(in_block), "willing": sum(r["willing"] for r in in_block),
                       "first": metric_summary(in_block, "first"), "content": metric_summary(in_block, "content"),
                       "taps": dict(tap_counts),
                       "taps_per_min": {c: rnd(n / minutes, 2) for c, n in tap_counts.items()} if minutes else {}})
    # “码 × 时延”只用 B1、B2、B3、B6 的回合；B4、B5 的打点见 block_level_taps
    lat_rows = [r for r in exp_rows if r["block"] in LATENCY_TAP_BLOCKS]
    by_code = {}
    for code in LIVE_CODES:
        tagged = [r for r in lat_rows if any(t["code"] == code and t["status"] == "attached" for t in r["taps"])]
        attached = [t for t in live if t["code"] == code and t["status"] == "attached"]
        by_code[code] = {"rows_with_code": len(tagged), "of_latency_block_turn_rows": len(lat_rows),
                         "taps_attached": len(attached),
                         "taps_by_status": dict(Counter(t["status"] for t in live if t["code"] == code)),
                         "attached_kind": dict(Counter(t["attached_kind"] for t in attached)),
                         "lag_ms": describe([t["lag_ms"] for t in attached]),
                         "attached_to_her_sound": sum(t["row_id"].startswith("s") for t in attached),
                         "decision": dict(Counter(r["decision"] for r in tagged)),
                         "first": metric_summary(tagged, "first"), "content": metric_summary(tagged, "content")}
    untagged = [r for r in lat_rows if not any(t["status"] == "attached" for t in r["taps"])]
    by_code["no_code"] = {"rows": len(untagged), "first": metric_summary(untagged, "first"),
                          "content": metric_summary(untagged, "content")}
    episodes = [r for r in lat_rows if r["silence_episode"]]
    silence = {"min_gap_ms": SILENCE_MIN_MS, "scope": "B1 B2 B3 B6，只含你停声之后的空档", "episodes": len(episodes),
               "by_type": dict(Counter(r["silence_episode"] for r in episodes)),
               "judgement": dict(Counter(r["silence_judgement"] for r in episodes)),
               "by_type_judgement": {k: dict(Counter(r["silence_judgement"] for r in episodes if r["silence_episode"] == k))
                                     for k in sorted({r["silence_episode"] for r in episodes})},
               "block_level_episodes": dict(Counter(r["silence_episode"] for r in exp_rows
                                                    if r["silence_episode"] and r["block"] in BLOCK_LEVEL_TAP_BLOCKS))}
    block_level = {}
    for block in BLOCK_LEVEL_TAP_BLOCKS:
        spans = [(a, b) for a, b, blk in intervals if blk == block]
        if not spans:
            continue
        minutes = sum(b - a for a, b in spans) / 60000.0
        in_block = [t for t in live if t["block"] == block and t["status"] in ("block_level", "her_sound_aux")]
        counts = Counter(t["code"] for t in in_block)
        aux = defaultdict(Counter)
        for t in in_block:
            if t["status"] == "her_sound_aux":
                aux[t["code"]][next(r["sound_kind"] for r in rows if r["row_id"] == t["row_id"])] += 1
        block_level[block] = {"minutes": rnd(minutes, 2), "taps": dict(counts),
                              "taps_per_min": {c: rnd(n / minutes, 2) for c, n in counts.items()} if minutes else {},
                              "her_sound_aux": {c: dict(v) for c, v in aux.items()}}
    interrupted = [r for r in exp_rows if r["interrupted_by"] == "speech_to_her"]
    interruptions = {"rows": len(interrupted), "barge_basis": dict(Counter(r["barge_basis"] or "none" for r in interrupted)),
                     "barge_dur_ms": describe([r["barge_dur_ms"] for r in interrupted if r["barge_dur_ms"] is not None]),
                     "note": "barge_onset 取停声前最后一个人声起点；停声未知时只在唯一时取用。时长短的起点可能是附和"}
    captured = capture_spans(by) if by["floor_capture_interval"] or by["covered_adc_span"] else []
    quiet = {"declared_windows_edge_ms": [[rnd(a), rnd(b)] for a, b in declared_quiet],
             "declared_s": rnd(total_s(declared_quiet)), "verified_s": None, "verified_windows_edge_ms": None,
             "method": "B5 打点区间减去外人在场区间；verified 再与 ADC 连续采集取交集，并扣除人声及其后 "
                       f"{HUMAN_QUIET_GUARD_MS} ms"}
    if captured:
        guard = [(a, b + HUMAN_QUIET_GUARD_MS) for a, b in speech_spans]
        verified = subtract(intersect(declared_quiet, captured), guard)
        quiet.update(verified_s=rnd(total_s(verified)), verified_windows_edge_ms=[[rnd(a), rnd(b)] for a, b in verified])
        quiet_spans = verified
    else:
        quiet_spans = declared_quiet
    sound_rows = [r for r in rows if r["row_kind"] == "her_sound"]
    in_quiet = Counter(r["sound_kind"] for r in sound_rows if inside(quiet_spans, r["her_first_ms"]))
    quiet["her_sounds_in_quiet"] = dict(in_quiet)
    minutes = total_s(quiet_spans) / 60.0
    quiet["her_sounds_per_quiet_min"] = {k: rnd(v / minutes, 3) for k, v in in_quiet.items()} if minutes else None
    summary = {
        "schema": SCHEMA, "route": route, "inputs": inputs, "bindings": BINDINGS,
        "measurement_layer": meta.get("layer"), "clock": clock_report, "wall_clock": wall,
        "windows_ms": {c: WINDOW_MS[c] * args.window_scale for c in LIVE_CODES}, "window_scale": args.window_scale,
        "eligible_boundaries": {c: list(k) for c, k in ELIGIBLE.items()},
        "blocks_timeline_edge_ms": [[rnd(a), rnd(b), blk] for a, b, blk in intervals],
        "exclusions_edge_ms": [[rnd(a), None if b == math.inf else rnd(b)] for a, b in exclusions],
        "disrupted_blocks": sorted(disrupted),
        "rows": {"turn_rows": len(turn_rows), "experiment_turn_rows": len(exp_rows),
                 "her_sound_rows": len(sound_rows),
                 "exclusion_reasons": dict(Counter(r["exclusion_reason"] for r in turn_rows if r["excluded"])),
                 "decisions_experiment": dict(Counter(r["decision"] for r in exp_rows)),
                 "user_end_basis_experiment": dict(Counter(r["user_end_basis"] or "none" for r in exp_rows)),
                 "her_first_basis_experiment": dict(Counter(r["her_first_basis"] or "none" for r in exp_rows))},
        "first_all": metric_summary(turn_rows, "first"), "content_all": metric_summary(turn_rows, "content"),
        "first_experiment": metric_summary(exp_rows, "first"),
        "content_experiment": metric_summary(exp_rows, "content"),
        "blocks": blocks,
        "taps": {"by_status": dict(Counter(t["status"] for t in live)),
                 "by_code_status": {c: dict(Counter(t["status"] for t in live if t["code"] == c)) for c in LIVE_CODES},
                 "undo_unmatched": sum(e.get("undo_status") == "unmatched" for e in events),
                 "sync_taps": sum(e["code"] == "sync" for e in events)},
        "tap_scope": {"latency_blocks": list(LATENCY_TAP_BLOCKS), "block_level_blocks": list(BLOCK_LEVEL_TAP_BLOCKS)},
        "by_code": by_code, "silence": silence, "block_level_taps": block_level, "interruptions": interruptions,
        "quiet_room": quiet, "ratings": ratings, "questionnaire": questionnaire, "notes": notes,
    }
    if verdict is not None:
        recomputed = {p: fm_quantify(turn_rows, p) for p in ("first", "content")}
        compare = {}
        for prefix, metric in (("first", "natural"), ("content", "substantive")):
            ref = verdict.get(metric) or {}
            compare[metric] = {k: recomputed[prefix][k] == ref.get(k)
                               for k in ("willing", "physical_pairs", "within_200", "p50_ms", "p95_ms", "reasons")}
        summary["field_meter_crosscheck"] = {"recomputed": recomputed, "matches_verdict": compare,
                                             "verdict_analysis_sha256": verdict.get("analysis_sha256"),
                                             "verdict_clock_domain": verdict.get("clock_domain")}
    if crosscheck is not None:
        summary["floor_metrics_crosscheck"] = crosscheck
    return summary


def fmt(value):
    if value is None:
        return ""
    if type(value) is bool:
        return "true" if value else "false"
    if type(value) is float:
        return f"{value:.1f}"
    return str(value)


def write_outputs(out, rows, taps, summary, clock, zero, turns, meta):
    out.mkdir(parents=True, exist_ok=False)
    for row in rows:
        counts = Counter(t["code"] for t in row["taps"] if t["status"] in ("attached", "her_sound_aux"))
        for code in LIVE_CODES:
            row["n_" + code] = counts.get(code, 0)
        ordered = sorted(row["taps"], key=lambda t: t["edge_ms"])
        row["codes"] = ">".join(t["code"] for t in ordered)
        row["tap_detail"] = ";".join(f"{t['code']}@{t['attached_kind']}+{t['lag_ms']:.0f}" for t in ordered)
        row["first_mid_ms"], row["content_mid_ms"] = mid(row, "first"), mid(row, "content")
    ordered_rows = sorted(rows, key=lambda r: (r["ref_ms"] is None, r["ref_ms"] or 0))
    with (out / "per_turn.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(PER_TURN_COLUMNS)
        for row in ordered_rows:
            writer.writerow([fmt(row.get(c)) for c in PER_TURN_COLUMNS])
    with (out / "taps.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(TAP_COLUMNS)
        for tap in taps:
            tap["rel_s"] = (tap["edge_ms"] - zero) / 1000.0
            writer.writerow([fmt(tap.get(c)) if c not in ("t_utc_ms",) else str(int(tap[c])) for c in TAP_COLUMNS])
    with (out / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
    if turns is not None:
        keep = {r["seq"] for r in rows if r["row_kind"] == "turn" and not r["excluded"]}
        subset = {"turns": [{f: t[f] for f in TR_FIELDS} for t in turns if t["seq"] in keep],
                  "quiet_observed_s": None, "uninvited_quiet": None, "layer": meta["layer"]}
        with (out / "experiment_turns_for_floor_metrics.json").open("x", encoding="utf-8") as stream:
            json.dump(subset, stream, ensure_ascii=False, indent=2, allow_nan=False)


# ------------------------------------------------------------------ 合成样例与自检
SYN_A_EDGE = 642_100_000.0       # 合成：perf=0 时的边缘单调毫秒
SYN_SLOPE = 1 + 37e-6            # 合成：两时钟速率差 37 ppm
SYN_UTC0 = 1_795_287_600_000 + 11_200   # 2026-11-21T19:00:00Z，笔记本快约 11.2 s（只影响 t_utc_ms 外观）
BODY, SESSION = "synthetic-body", "synthetic-session"

BLOCK_PLAN = [(20_000, "S0"), (60_000, "B1"), (240_000, "R1"), (255_000, "B2"), (410_000, "R2"),
              (415_000, "B3"), (570_000, "R3"), (575_000, "B4"), (665_000, "B5"), (790_000, "R5"),
              (795_000, "B6"), (950_000, "R6"), (955_000, "S9"), (985_000, "Q"), (1_005_000, "END")]


def syn_edge(perf):
    return SYN_A_EDGE + SYN_SLOPE * perf


def syn_block(perf):
    current = "PRE"
    for start, block in BLOCK_PLAN:
        if perf >= start:
            current = block
    return current


def make_synthetic(root):
    """生成一场完整的合成会话：打点日志、边缘与中央数值投影、Turn 行、安静段发声，以及期望结果。"""
    rng = random.Random(20261121)
    sync_taps = [30_000, 34_300, 40_600, 962_000, 966_100, 972_500]
    sync_voice = [p + 30 + rng.gauss(0, 30) for p in sync_taps]

    # (标签, 起点, 终点, addressed, 决定, 她的话语 [(utt, 相对停声 ms, function, parent)], TR 字段)
    spec = []

    def add(label, on, end, decision=None, her=(), addressed="to_her", **tr):
        spec.append(dict(label=label, on=on, end=end, decision=decision, her=list(her), addressed=addressed, tr=tr))

    add("S0a", sync_voice[0], sync_voice[0] + 450, "SPEAK", [(100, 900, "answer", None)], intent="willing", first_role="answer")
    add("S0b", sync_voice[1], sync_voice[1] + 450, addressed="unknown", intent="unknown")
    add("S0c", sync_voice[2], sync_voice[2] + 450, addressed="unknown", intent="unknown")
    add("T1", 68_000, 72_400, "SPEAK", [(101, 180, "answer", None)], intent="willing", first_role="answer")
    add("T2", 84_500, 88_000, "SPEAK", [(102, 240, "thinking", None), (103, 1390, "answer", 102)],
        intent="willing", first_role="hold")
    add("T3", 99_000, 103_500, "SPEAK", [(104, 2600, "answer", None)], intent="willing", first_role="answer")
    add("T4", 118_500, 122_000, "SPEAK", [(105, 150, "answer", None)], intent="willing", first_role="answer")
    add("T5", 139_000, 143_000, "SILENT", intent="silence")
    add("T6", 168_000, 172_500, "SPEAK", [(106, 420, "answer", None)], intent="willing", first_role="answer")
    barge7 = 267_000 + 300 + 3_500
    barge9 = 302_000 + 260 + 4_000
    add("T7", 262_000, 267_000, "SPEAK", [(107, 300, "answer", None)], intent="willing", first_role="answer",
        interrupted=True, barge=barge7, stop=barge7 + 140)
    add("T8", barge7, barge7 + 1_800, "SPEAK", [(108, 900, "answer", None)], intent="willing", first_role="answer")
    add("T9", 298_000, 302_000, "SPEAK", [(109, 260, "answer", None)], intent="willing", first_role="answer",
        interrupted=True, barge=barge9, stop=barge9 + 180)
    add("T10", barge9, barge9 + 2_000, "SPEAK", [(110, 600, "answer", None)], intent="willing", first_role="answer")
    add("T11", 328_000, 331_000, "SPEAK", [(111, -1_500, "answer", None)], intent="willing", first_role="answer",
        fault="premature")
    add("T12", 357_000, 362_000, "SPEAK", [(112, 200, "thinking", None), (113, 2_200, "answer", 112)],
        intent="willing", first_role="hold", resumed_after_release=True)
    # 先附和（她继续说）、后真正插话：停声未知时不应把附和当成插话起点
    add("T26", 375_000, 378_000, "SPEAK", [(128, 250, "answer", None)], intent="willing", first_role="answer",
        interrupted=True, stop=383_160)
    add("T27", 383_000, 385_000, "SPEAK", [(129, 700, "answer", None)], intent="willing", first_role="answer")
    # 她因为一个附和就停下（过度让出）：附和是停声前唯一的人声起点
    add("T28", 392_000, 394_000, "SPEAK", [(130, 300, "answer", None)], intent="willing", first_role="answer",
        interrupted=True, stop=396_620)
    add("T29", 399_000, 401_000, "SPEAK", [(132, 600, "answer", None)], intent="willing", first_role="answer")
    add("T13", 423_000, 427_500, "SPEAK", [(114, 350, "answer", None)], intent="willing", first_role="answer",
        fault="stale")
    add("T14", 449_000, 454_000, "SPEAK", [(115, 700, "answer", None)], intent="willing", first_role="answer")
    add("T15", 478_000, 482_000, "SPEAK", [(116, 190, "thinking", None), (117, 1_090, "answer", 116)],
        intent="willing", first_role="hold")
    add("T16", 519_000, 521_500, None, intent="unknown")
    add("T17", 583_000, 587_000, "SILENT", intent="defer")
    add("T18", 617_000, 622_000, "SPEAK", [(118, 5_200, "answer", None)], intent="willing", first_role="answer")
    add("T19", 772_000, 774_000, "SPEAK", [(121, 500, "answer", None)], intent="willing", first_role="answer")
    add("T20", 799_000, 803_000, "SPEAK", [(122, 230, "answer", None)], intent="willing", first_role="answer")
    add("T21", 818_000, 822_000, "SILENT", intent="refuse")
    add("T22", 839_000, 843_000, "SPEAK", [(123, 1_600, "answer", None)], intent="willing", first_role="answer")
    add("T23", 868_000, 872_000, "SPEAK", [(124, 210, "thinking", None), (125, 1_610, "answer", 124)],
        intent="willing", first_role="hold")
    add("T24", 898_000, 902_000, "SPEAK", [(126, 700, "answer", None)], intent="willing", first_role="none",
        no_capture=True)
    add("T25", 933_000, 937_000, "SPEAK", [(127, 1_200, "answer", None)], intent="willing", first_role="answer")
    # 她的轻承接（思考承接）早于你的停声：与抢着给实答分开计
    add("T30", 940_000, 946_000, "SPEAK", [(133, -800, "thinking", None), (134, 600, "answer", 133)],
        intent="willing", first_role="hold")
    for k, label in enumerate(("S9a", "S9b", "S9c")):
        add(label, sync_voice[3 + k], sync_voice[3 + k] + 450, addressed="unknown", intent="unknown")
    extra_heard = [dict(on=150_000, end=150_200, addressed="unknown", own=False, retained=False),
                   dict(on=880_000, end=880_200, addressed="unknown", own=False, retained=False),
                   dict(on=74_000, end=75_000, addressed="unknown", own=True, retained=False),
                   dict(on=455_000, end=456_000, addressed="unknown", own=True, retained=False),
                   dict(on=380_000, end=380_300, addressed="unknown", own=False, retained=False),   # 附和 BC1
                   dict(on=396_500, end=396_800, addressed="unknown", own=False, retained=False)]   # 附和 BC2
    unlinked_utts = [(119, 715_000), (120, 760_000), (131, 397_600)]   # 131：她因附和停下后的一声

    # ---- 边缘投影
    heard_items = [(s["on"], "spec", s) for s in spec] + [(x["on"], "extra", x) for x in extra_heard]
    heard_items.sort(key=lambda item: item[0])
    seq_of = {}
    edge_rows = []
    for seq, (_, kind, item) in enumerate(heard_items, 1):
        if kind == "spec":
            seq_of[item["label"]] = seq
            own, retained = False, True
        else:
            own, retained = item["own"], item["retained"]
        edge_rows.append((item["on"], {"ev": "floor_heard", "body": BODY, "session": SESSION, "seq": seq,
                                       "speech_on": round(syn_edge(item["on"]) / 1000, 6),
                                       "end": round(syn_edge(item["end"] + 40) / 1000, 6), "vad_window_ms": 32,
                                       "addressed": item["addressed"], "own": own, "retained": retained}))
        if kind == "spec":
            if item["tr"].get("no_capture"):
                mouth = {"status": "no_capture", "end_low_ms": None, "end_high_ms": None}
            else:
                mouth = {"status": "mic_activity_interval", "end_low_ms": round(syn_edge(item["end"]) - 3, 4),
                         "end_high_ms": round(syn_edge(item["end"]) + 3, 4)}
            edge_rows.append((item["end"] + 1, {"ev": "floor_mouth_end", "body": BODY, "session": SESSION, "seq": seq,
                                                **mouth}))
    her_onset = {}
    core_rows = []
    for s in spec:
        for utt, rel, function, parent in s["her"]:
            onset = s["end"] + rel
            her_onset[utt] = onset
        if s["decision"]:
            core_rows.append({"ev": "host_return", "request": "req-" + s["label"],
                              "triggers": [{"kind": "heard", "body": BODY, "session": SESSION, "seq": seq_of[s["label"]]}],
                              "option": s["decision"], "selectedOption": s["decision"],
                              "commands": [{"action": f"act-{u}", "kind": "say"} for u, *_ in s["her"]],
                              "timing_process_ms": {}})
    utterances = [(utt, rel, function, parent, s) for s in spec for utt, rel, function, parent in s["her"]]
    utterances += [(utt, None, None, None, None) for utt, _ in unlinked_utts]
    for utt, onset in unlinked_utts:
        her_onset[utt] = onset
    for utt, rel, function, parent, s in utterances:
        onset = her_onset[utt]
        interrupted = "speech_to_her" if s is not None and s["tr"].get("interrupted") else "none"
        edge_rows.append((onset - 20, {"ev": "floor_selected", "body": BODY, "session": SESSION, "action": f"act-{utt}",
                                       "nonce": f"nonce-{utt}", "utt": utt, "parent_utt": parent, "function": function,
                                       "edge_time": round((syn_edge(onset) - 20) / 1000, 6)}))
        edge_rows.append((onset, {"ev": "floor_acoustic", "utt": utt, "seq": 0, "status": "matched",
                                  "arrival_ms": round(syn_edge(onset), 4), "correlation": 0.8,
                                  "reference_activity_offset_ms": 2, "clock_and_bin_ms": 3}))
        edge_rows.append((onset + 1, {"ev": "playback", "action": f"act-{utt}", "nonce": f"nonce-{utt}", "seq": utt,
                                      "complete": interrupted == "none", "played_units": 4, "total_units": 9 if interrupted != "none" else 4,
                                      "interrupted_by": interrupted, "signal_seq": 0,
                                      "t_callback": round((syn_edge(onset) - 18) / 1000, 6), "offset48": 0,
                                      "dac_lead_ms": 18.0}))
    capture_bounds = [(0, 740_000), (744_000, 1_010_000)]
    for lo, hi in capture_bounds:
        p = lo
        while p < hi:
            q = min(hi, p + 60_000)
            first, last = syn_edge(p), syn_edge(q)
            edge_rows.append((p - 0.5, {"ev": "floor_capture_interval", "samples48": round((last - first) * 48),
                                        "first_adc_ms": round(first, 4), "last_adc_end_ms": round(last, 4)}))
            p = q
    edge_rows.sort(key=lambda item: item[0])
    session = root / "synthetic-session"
    session.mkdir(parents=True)
    for role, rows in (("edge", [r for _, r in edge_rows]), ("core", core_rows)):
        data = "".join(json.dumps(r, separators=(",", ":"), ensure_ascii=True) + "\n" for r in rows).encode("utf-8")
        (session / f"{role}-floor-final.ndjson").write_bytes(data)
        receipt = {"rows": len(rows), "sha256": hashlib.sha256(data).hexdigest()}
        (session / f"{role}-floor-final-receipt.json").write_text(json.dumps(receipt) + "\n", encoding="utf-8")

    # ---- Turn 行（TR 路线）
    turns = []
    for s in spec:
        tr = s["tr"]
        row = {"seq": seq_of[s["label"]], "intent": tr["intent"], "first_role": tr.get("first_role", "none"),
               "end_ms": round(syn_edge(s["end"]), 4), "intent_ms": None, "first_ms": None, "content_ms": None,
               "error_ms": 6, "observation_complete": not tr.get("no_capture", False), "fault": tr.get("fault", "none"),
               "resumed_after_release": tr.get("resumed_after_release", False)}
        if tr["intent"] == "willing":
            row["intent_ms"] = round(syn_edge(s["end"] - 120), 4)
        if s["her"] and row["first_role"] != "none":
            first = her_onset[s["her"][0][0]]
            row["first_ms"] = round(syn_edge(first), 4)
            answer = next(her_onset[u] for u, _, f, _ in s["her"] if f == "answer")
            row["content_ms"] = round(syn_edge(answer), 4) if row["first_role"] == "hold" else row["first_ms"]
        if tr.get("interrupted"):
            if tr.get("barge") is not None:
                row["barge_ms"] = round(syn_edge(tr["barge"]), 4)
            row["stop_ms"] = round(syn_edge(tr["stop"]), 4)
            row["interrupted_by"] = "speech_to_her"
        turns.append(row)
    tr_doc = {"turns": turns, "quiet_observed_s": 106.0, "uninvited_quiet": 1, "layer": "synthetic_marker"}
    (root / "synthetic-turns-floor-metrics.json").write_text(json.dumps(tr_doc, indent=1) + "\n", encoding="utf-8")
    sounds = [{"edge_ms": round(syn_edge(715_000), 4), "kind": "chosen_independent_speech"},
              {"edge_ms": round(syn_edge(760_000), 4), "kind": "uninvited_filler"}]
    (root / "synthetic-her-sounds.ndjson").write_text("".join(json.dumps(s) + "\n" for s in sounds), encoding="utf-8")

    # ---- 打点日志与期望归属
    taps = [(200, "page_open"), (6_000, "stall"), (7_000, "undo"), (8_000, "natural")]
    taps += [(start, "block") for start, _ in BLOCK_PLAN]
    taps += [(p, "sync") for p in sync_taps]
    expect = []

    def live(perf, code, status, label=None, fm=None, tr=None, tr_status=None):
        taps.append((perf, code))
        expect.append({"perf": perf, "code": code, "status": status, "tr_status": tr_status or status,
                       "label": label, "fm_kind": fm, "tr_kind": tr})

    live(74_380, "natural", "attached", "T1", "her_first", "her_first")
    live(105_400, "stall", "attached", "T3", "user_end", "user_end")
    live(123_350, "natural", "attached", "T4", "her_first", "her_first")
    live(146_000, "natural", "attached", "T5", "user_end", "user_end")
    live(barge7 + 840, "abrupt", "attached", "T7", "barge_onset", "her_stop")
    live(barge7 + 1_800 + 500, "stall", "voided")
    taps.append((barge7 + 1_800 + 1_500, "undo"))
    live(barge9 + 1_080, "natural", "attached", "T9", "barge_onset", "her_stop")
    live(329_500 + 1_000, "grab", "attached", "T11", "her_first", "her_first")
    live(427_500 + 350 + 800, "grab", "attached", "T13", "her_first", "her_first")
    # 停声未知时 T26 的插话起点有歧义（附和在前）：FM 不归属；TR 有停声时刻，归到 her_stop
    live(383_000 + 900, "abrupt", "unattached", "T26", None, "her_stop", tr_status="attached")
    live(454_000 + 700 + 1_500, "natural", "attached", "T14", "her_first", "her_first")
    taps.append((495_000, "fault"))
    # B4、B5 的打点只做段级报告；B5 另关联安静段发声
    live(587_000 + 4_500, "natural", "block_level")
    live(622_000 + 4_000, "stall", "block_level")
    live(717_000, "natural", "her_sound_aux", "@715000", "her_sound", "her_sound")
    live(761_500, "grab", "her_sound_aux", "@760000", "her_sound", "her_sound")
    taps += [(770_000, "exclude_on"), (785_000, "exclude_off")]
    live(774_000 + 500 + 1_000, "natural", "excluded_third_party")
    live(803_000 + 230 + 1_400, "natural", "attached", "T20", "her_first", "her_first")
    live(843_000 + 1_300, "stall", "attached", "T22", "user_end", "user_end")
    live(872_000 + 1_610 + 1_000, "natural", "attached", "T23", "her_content", "her_content")
    live(902_000 + 2_500, "natural", "attached", "T24", "her_first", "user_end")
    live(925_000, "stall", "unattached")
    live(946_000 + 200, "natural", "attached", "T30", "user_end", "user_end")
    ratings = {240_000: ("sil_4", "upt_4", "stp_0", "prs_4"), 410_000: ("sil_3", "upt_3", "stp_2", "prs_3"),
               570_000: ("sil_4", "upt_2", "stp_0", "prs_3"), 790_000: ("sil_5", "upt_3", "stp_0", "prs_4"),
               950_000: ("sil_3", "upt_4", "stp_0", "prs_4")}
    for start, codes in ratings.items():
        taps += [(start + 500 + 1_000 * k, code) for k, code in enumerate(codes)]
    questions = ["qpres_4", "qtime_5", "undo", "qtime_4", "qsil_3", "qstop_4", "qack_4", "qadapt_2", "qtap_2",
                 "qmain_1", "qself_3"]
    taps += [(987_000 + 1_500 * k, code) for k, code in enumerate(questions)]
    taps.sort(key=lambda item: item[0])
    tapper = []
    for perf, code in taps:
        block = dict((s, b) for s, b in BLOCK_PLAN).get(perf) if code == "block" else syn_block(perf)
        tapper.append({"t_utc_ms": round(SYN_UTC0 + perf), "perf_ms": round(perf + 0.0, 1), "code": code,
                       "block": block, "_perf_orig": perf})

    def dump(lines, path):
        path.write_text("".join(json.dumps({k: e[k] for k in TAPPER_FIELDS}, separators=(",", ":")) + "\n"
                                for e in lines), encoding="utf-8")
    dump(tapper, root / "synthetic-tapper.ndjson")
    stray = sorted(tapper + [{"t_utc_ms": round(SYN_UTC0 + p), "perf_ms": float(p), "code": "sync", "block": "B1",
                              "_perf_orig": p} for p in (200_000, 203_500, 209_000)], key=lambda e: e["_perf_orig"])
    dump(stray, root / "synthetic-tapper-straysync.ndjson")  # 误按的一组对时：没有口令，应被跳过
    reload_at = 500_000
    reloaded = []
    for event in tapper:
        if event["_perf_orig"] >= reload_at and not any(e["code"] == "page_open" and e["_perf_orig"] > 1_000 for e in reloaded):
            reloaded.append({"t_utc_ms": round(SYN_UTC0 + reload_at - 50), "perf_ms": 950.0, "code": "page_open",
                             "block": syn_block(reload_at), "_perf_orig": reload_at - 50})
        copy = dict(event)
        if event["_perf_orig"] >= reload_at:
            copy["perf_ms"] = round(event["_perf_orig"] - reload_at + 1_000.0, 1)
        reloaded.append(copy)
    dump(reloaded, root / "synthetic-tapper-reload.ndjson")
    manual = [round(syn_edge(p) + rng.gauss(0, 30), 3) for p in sync_taps]
    truth = {"A_edge_ms": SYN_A_EDGE, "slope": SYN_SLOPE, "utc0_ms": SYN_UTC0, "seq_of": seq_of,
             "sync_taps_perf": sync_taps, "manual_sync_edge_ms": manual, "expect": expect,
             "quiet_verified_s": round(SYN_SLOPE * (125_000 - 15_000 - 4_000) / 1000, 3),
             "quiet_declared_s": round(SYN_SLOPE * (125_000 - 15_000) / 1000, 3)}
    (root / "synthetic-truth.json").write_text(json.dumps(truth, indent=1) + "\n", encoding="utf-8")
    return truth, tapper, reloaded, stray


def _namespace(**kw):
    base = dict(tapper=None, verdict=None, turns=None, edge_projection=None, her_sounds=None, sync_edge_ms=None,
                sync_bias_ms=0.0, basis="auto", window_scale=1.0, layer=None, floor_metrics=None, out=None)
    base.update(kw)
    return argparse.Namespace(**base)


def self_test(root, field_meter, floor_metrics):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    truth, tapper, reloaded, stray = make_synthetic(root)
    checks = []

    def check(name, ok, detail=None, skipped=False):
        checks.append({"check": name, "pass": bool(ok), "skipped": skipped, "detail": detail})

    runs = {}
    verdict_path = None
    if field_meter and Path(field_meter).is_file():
        fm_out = root / "field-meter-out"
        proc = subprocess.run([sys.executable, "-I", "-B", str(field_meter), str(root / "synthetic-session"),
                               "--out", str(fm_out)], capture_output=True, text=True, cwd=str(root), timeout=120)
        check("field_meter.py 在合成投影上运行成功", proc.returncode == 0, {"returncode": proc.returncode})
        if proc.returncode == 0:
            verdict_path = fm_out / "verdict.json"
            check("field_meter.py 源文件哈希", True, {"sha256": sha256_file(field_meter)})
    else:
        check("field_meter.py 可用", False, "未提供或不存在；FM 路线未运行", skipped=True)
    if not (floor_metrics and Path(floor_metrics).is_file()):
        check("floor_metrics.py 可用", False, "未提供或不存在；TR 路线不做逐项核对", skipped=True)
    edge = root / "synthetic-session" / "edge-floor-final.ndjson"
    plans = []
    if verdict_path:
        plans += [("join-fm", dict(tapper=root / "synthetic-tapper.ndjson", verdict=verdict_path, edge_projection=edge)),
                  ("join-fm-reload", dict(tapper=root / "synthetic-tapper-reload.ndjson", verdict=verdict_path,
                                          edge_projection=edge)),
                  ("join-fm-manual-sync", dict(tapper=root / "synthetic-tapper.ndjson", verdict=verdict_path,
                                               edge_projection=edge, sync_edge_ms=truth["manual_sync_edge_ms"])),
                  ("join-fm-straysync", dict(tapper=root / "synthetic-tapper-straysync.ndjson", verdict=verdict_path,
                                             edge_projection=edge))]
    plans.append(("join-tr", dict(tapper=root / "synthetic-tapper.ndjson", turns=root / "synthetic-turns-floor-metrics.json",
                                  edge_projection=edge, her_sounds=root / "synthetic-her-sounds.ndjson",
                                  floor_metrics=floor_metrics if floor_metrics and Path(floor_metrics).is_file() else None)))
    for name, kw in plans:
        args = _namespace(out=root / name, **kw)
        summary = run_join(args)
        runs[name] = summary
        route_key = "fm_kind" if args.verdict else "tr_kind"
        prefix = "h" if args.verdict else "t"
        source = reloaded if "reload" in name else stray if "stray" in name else tapper
        clock = summary["clock"]
        if "stray" in name:
            check(f"{name}: 误按的一组对时被跳过，只用首尾两组", [c["used"] for c in clock["clusters"]] == [True, False, True],
                  {"clusters": clock["clusters"], "notes": clock["notes"]})
        cl = Clock(clock["basis"], clock["x0"], clock["e0_edge_ms"], clock["slope"])
        errors = [abs(cl.at(e["perf_ms"] if clock["basis"] == "perf_ms" else e["t_utc_ms"]) - syn_edge(e["_perf_orig"]))
                  for e in source]
        check(f"{name}: 对齐误差 < 100 ms（全部 {len(errors)} 个事件）", max(errors) < 100,
              {"max_abs_ms": rnd(max(errors)), "basis": clock["basis"], "method": clock["method"],
               "slope_ppm": clock["slope_ppm"], "truth_ppm": 37.0})
        with (root / name / "taps.csv").open(encoding="utf-8") as stream:
            tap_rows = list(csv.DictReader(stream))
        by_perf = {}
        for row in tap_rows:
            by_perf[round(float(row["perf_ms"]))] = row
        mismatches = []
        for exp in truth["expect"]:
            perf = exp["perf"]
            if "reload" in name and perf >= 500_000:
                perf = perf - 500_000 + 1_000
            row = by_perf.get(round(perf))
            if row is None:
                mismatches.append({"perf": exp["perf"], "missing": True})
                continue
            want_status = exp["status"] if args.verdict else exp["tr_status"]
            want_row = ""
            if exp["label"] and want_status in ("attached", "her_sound_aux"):
                if exp["label"].startswith("@"):
                    want_row = "s"  # 安静段发声行，按前缀核对
                else:
                    want_row = prefix + str(truth["seq_of"][exp["label"]])
            ok = row["status"] == want_status and row["code"] == exp["code"]
            if want_row:
                ok = ok and row["attached_kind"] == exp[route_key] and (
                    row["row_id"].startswith("s") if want_row == "s" else row["row_id"] == want_row)
            if not ok:
                mismatches.append({"perf": exp["perf"], "want": [want_status, want_row, exp[route_key]],
                                   "got": [row["status"], row["row_id"], row["attached_kind"]]})
        check(f"{name}: {len(truth['expect'])} 个实时打点的归属与设计一致", not mismatches, mismatches or None)
        sil = summary["silence"]
        want_sil = ({"willing_gap": {"stalled": 2, "unjudged": 1}, "chosen_silence": {"focused": 1, "unjudged": 1},
                     "other_silence": {"unjudged": 1}} if args.verdict else
                    {"willing_gap": {"stalled": 2, "unjudged": 1}, "chosen_silence": {"focused": 1},
                     "other_silence": {"unjudged": 2}})
        want_block_sil = {"chosen_silence": 1, "willing_gap": 1}
        check(f"{name}: 沉默片段只在 B1/B2/B3/B6 逐段判定，B4/B5 段级",
              sil["by_type_judgement"] == want_sil and sil["block_level_episodes"] == want_block_sil,
              {"got": [sil["by_type_judgement"], sil["block_level_episodes"]], "want": [want_sil, want_block_sil]})
        level = summary["block_level_taps"]
        want_aux = ({"natural": {"unclassified_selected": 1}, "grab": {"unclassified_selected": 1}} if args.verdict else
                    {"natural": {"chosen_independent_speech": 1}, "grab": {"uninvited_filler": 1}})
        rows_with = {c: summary["by_code"][c]["rows_with_code"] for c in LIVE_CODES}
        want_rows_with = {"stall": 2, "grab": 2, "abrupt": 1 if args.verdict else 2, "natural": 9}
        check(f"{name}: B4/B5 打点不进入“码 × 时延”", level["B4"]["taps"] == {"natural": 1, "stall": 1}
              and level["B5"]["her_sound_aux"] == want_aux and rows_with == want_rows_with,
              {"B4": level["B4"]["taps"], "B5_aux": level["B5"]["her_sound_aux"], "rows_with_code": rows_with,
               "want": want_rows_with})
        inter = summary["interruptions"]
        want_basis = {"unique_before_next": 3, "ambiguous": 1} if args.verdict else {"provided": 2, "last_before_stop": 2}
        per = {r["row_id"]: r for r in csv.DictReader((root / name / "per_turn.csv").open(encoding="utf-8"))}
        t26, t27, t28 = (per[prefix + str(truth["seq_of"][k])] for k in ("T26", "T27", "T28"))
        barge_ok = (abs(float(t28["barge_dur_ms"]) - 340) < 1 and
                    (t26["barge_onset_ms"] == "" if args.verdict else
                     abs(float(t26["barge_onset_ms"]) - float(t27["user_end_ms"]) + 2_000) < 50))
        check(f"{name}: 插话起点取停声前最后一个人声起点，附和不被当成插话", inter["barge_basis"] == want_basis and barge_ok,
              {"barge_basis": inter["barge_basis"], "T26": [t26["barge_onset_ms"], t26["barge_basis"]],
               "T28_dur": t28["barge_dur_ms"]})
        overlap = summary["first_experiment"]["overlap_by_role"]
        want_overlap = {"answer": 1, "hold": 1} if args.verdict else {"hold": 1}
        check(f"{name}: 早于停声的首次出声按 hold/answer 分开", overlap == want_overlap,
              {"got": overlap, "want": want_overlap})
        quiet = summary["quiet_room"]
        check(f"{name}: 安静段声明/核实时长", abs(quiet["declared_s"] - truth["quiet_declared_s"]) < 0.05 and
              abs(quiet["verified_s"] - truth["quiet_verified_s"]) < 0.05,
              {"declared_s": quiet["declared_s"], "verified_s": quiet["verified_s"],
               "want": [truth["quiet_declared_s"], truth["quiet_verified_s"]]})
        rated = {r["rating_block"]: (r["rated_blocks"], r["values"]) for r in summary["ratings"]}
        check(f"{name}: 段后评分归属与撤销", rated.get("R5", ([],))[0] == ["B4", "B5"] and
              summary["questionnaire"].get("qtime") == 4 and summary["questionnaire"].get("qack") == 4 and
              rated.get("R2", (None, {}))[1].get("stp") == 2,
              {"R5": rated.get("R5"), "qtime": summary["questionnaire"].get("qtime"),
               "qack": summary["questionnaire"].get("qack")})
        if "field_meter_crosscheck" in summary:
            matches = summary["field_meter_crosscheck"]["matches_verdict"]
            check(f"{name}: 复算与 field_meter verdict 汇总逐项一致",
                  all(all(v.values()) for v in matches.values()), matches)
        if "floor_metrics_crosscheck" in summary:
            fm = summary["floor_metrics_crosscheck"]
            check(f"{name}: 逐轮结果与 floor_metrics.score 一致",
                  fm["outcomes_match"] and fm["proven_within_200_match"] and fm["end_to_first_distribution_match"],
                  {k: fm[k] for k in ("outcomes_match", "proven_within_200_match", "end_to_first_distribution_match",
                                      "matches_bound_sha256")})
    # 隐私与拒绝
    bad_dir = root / "negative-inputs"
    bad_dir.mkdir()
    negatives = {
        "extra_field.ndjson": '{"t_utc_ms":1,"perf_ms":1,"code":"stall","block":"B1","note":"x"}\n',
        "free_code.ndjson": '{"t_utc_ms":1,"perf_ms":1,"code":"free words","block":"B1"}\n',
        "bad_block.ndjson": '{"t_utc_ms":1,"perf_ms":1,"code":"stall","block":"kitchen"}\n',
    }
    for name, text in negatives.items():
        (bad_dir / name).write_text(text, encoding="utf-8")
        try:
            load_tapper(bad_dir / name)
            check(f"拒绝不合格打点行 {name}", False)
        except InputError:
            check(f"拒绝不合格打点行 {name}", True)
    (bad_dir / "turn_text.ndjson").write_text('{"seq":1,"intent":"willing","comment":"words"}\n', encoding="utf-8")
    try:
        load_turns(bad_dir / "turn_text.ndjson", "acoustic")
        check("拒绝含字符串的 Turn 字段", False)
    except InputError:
        check("拒绝含字符串的 Turn 字段", True)
    try:
        load_turns(root / "synthetic-turns-floor-metrics.json", "acoustic")
        check("layer 冲突时拒绝", False)
    except InputError:
        check("layer 冲突时拒绝", True)
    nd = bad_dir / "turns.ndjson"
    doc = json.loads((root / "synthetic-turns-floor-metrics.json").read_text(encoding="utf-8"))
    nd.write_text("".join(json.dumps(t) + "\n" for t in doc["turns"]), encoding="utf-8")
    a, _ = load_turns(root / "synthetic-turns-floor-metrics.json", None)
    b, _ = load_turns(nd, "synthetic_marker")
    check("Turn 的 JSON 收据与 ndjson 读法一致", a == b)
    try:
        load_turns(nd, None)
        check("ndjson 未给 layer 时拒绝（不默认 acoustic）", False)
    except InputError:
        check("ndjson 未给 layer 时拒绝（不默认 acoustic）", True)
    result = {"schema": SCHEMA + "/selftest", "all_pass": all(c["pass"] or c["skipped"] for c in checks),
              "passed": sum(c["pass"] for c in checks), "skipped": sum(c["skipped"] for c in checks),
              "total": len(checks), "checks": checks,
              "note": "全部输入为合成数字；不含真人、音频、文字或设备数据。"}
    (root / "SELFTEST.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="对齐打点日志与边缘逐轮毫秒指标，并按轮联结（只用标准库）。")
    parser.add_argument("--tapper", type=Path, help="tapper.html 保存的 ndjson")
    parser.add_argument("--verdict", type=Path, help="FM 路线：field_meter.py 输出目录里的 verdict.json")
    parser.add_argument("--turns", type=Path, help="TR 路线：floor_metrics 的 Turn JSON 收据或逐行 ndjson（边缘钟毫秒）")
    parser.add_argument("--edge-projection", type=Path, help="同一场的 edge-floor-final.ndjson（数值投影）")
    parser.add_argument("--her-sounds", type=Path, help="（待绑定）她在安静段的发声：每行 {edge_ms, kind}")
    parser.add_argument("--sync-edge-ms", type=float, nargs="+", help="手工给出每个 sync 打点对应的边缘毫秒，按时间顺序")
    parser.add_argument("--sync-bias-ms", type=float, default=0.0,
                        help="speech_on 相对真实人声起点的已知固定延迟（毫秒），从口令起点中扣除；未确认时保持 0")
    parser.add_argument("--basis", choices=("auto", "perf", "utc"), default="auto", help="打点器一侧用哪个时钟拟合")
    parser.add_argument("--window-scale", type=float, default=1.0, help="归属窗口统一缩放（敏感性分析用 0.5 / 1.5）")
    parser.add_argument("--layer", choices=LAYERS, help="TR 路线的测量层；JSON 收据自带 layer 时可省略")
    parser.add_argument("--floor-metrics", type=Path, help="TR 路线：floor_metrics.py 路径，用于逐项核对（只读导入）")
    parser.add_argument("--out", type=Path, help="新的输出目录（必须不存在）")
    parser.add_argument("--self-test", type=Path, metavar="DIR", help="生成合成样例到新目录 DIR 并自检")
    parser.add_argument("--field-meter", type=Path, help="自检用：field_meter.py 路径（子进程只读运行）")
    args = parser.parse_args(argv)
    if args.self_test:
        result = self_test(args.self_test, args.field_meter, args.floor_metrics)
        print(json.dumps({k: result[k] for k in ("all_pass", "passed", "skipped", "total")}, ensure_ascii=False))
        for c in result["checks"]:
            if not c["pass"] and not c["skipped"]:
                print(json.dumps(c, ensure_ascii=False))
        return 0 if result["all_pass"] else 1
    if not args.tapper or not args.out:
        parser.error("需要 --tapper 与 --out（或使用 --self-test）")
    if args.window_scale <= 0:
        parser.error("--window-scale 必须为正")
    try:
        summary = run_join(args)
    except InputError as error:
        print("输入被拒绝：" + str(error), file=sys.stderr)
        return 2
    print(json.dumps({"route": summary["route"], "clock": {k: summary["clock"][k] for k in
                      ("basis", "method", "fit", "slope_ppm", "residual_ms", "attach_tolerance_ms")},
                      "taps": summary["taps"]["by_status"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
