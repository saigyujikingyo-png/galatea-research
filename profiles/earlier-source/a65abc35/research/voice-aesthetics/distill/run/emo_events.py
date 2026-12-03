"""Event detection for the strong-emotion extension batch (DRAFT: EMOTION-PLAN r1 section 2.3, METRICS 0.3.0 draft
EVT-01, EVT-02 class groups, EVT-05). Pending the user's and Root's review of lock 1.5.0 and METRICS 0.3.0; every
threshold here is a design value to be calibrated against the ear in the emotion pilot.

EVT-01 breath noise (numpy only, evt01_segments): 25 ms Hann frames every 10 ms (METRICS C2) at the file's own rate.
  A frame is voiced when its normalised autocorrelation peak over the lags of 80-1000 Hz reaches VOICING_R and it is
  not silent (>= ASL - 35 dB, METRICS C4). Breath-noise frames are unvoiced, have spectral flatness >= 0.3 over
  100-8000 Hz and a level >= ASL - 45 dB. A segment is a run of >= 80 ms of them inside a pause (an unvoiced gap of
  >= 150 ms between voiced frames), before the first voiced frame (head) or after the last (tail). Reported: position,
  t0, t1, duration (ms) and level re ASL (mean frame power against the clip's BS.1770-4 level, the METRICS C3
  substitute pack_sft.py uses). The voicing test stands in for "no F0"; METRICS EVT-01 does not fix the F0 method.
EVT-02 AudioSet tagger: EventTagger.frames(wav, sr) -> [(t0, t1, {label: prob})], 1 s windows every 0.5 s (the last
  window zero-padded), probabilities of the watched labels only. Backends: PannsCnn14Tagger (panns_inference CNN14
  AudioTagging; the checkpoint path is passed explicitly and nothing is downloaded: the backend refuses to start when
  panns_inference would fetch its checkpoint or its label file), BeatsTagger (stub, PENDING_PIN), FakeTagger (tests).
  Detections: per group, the windows where a label of the group reaches THRESHOLD; overlapping windows merge; the
  detection keeps its peak probability and that label.
Class groups (CLASS_GROUPS): requested-event classes (laugh, sob, gasp, shout), never-list classes (EVT-05) and other
  events (sigh, breathing, cough, throat clearing). A configured label the model does not have (AudioSet has no Yawn)
  is listed in missing_labels, so the run says what it cannot see.
Extents: a tagger detection spans whole windows (extent "windows": 1 s resolution, an upper bound on the event). With
  word timestamps (ASR rows carrying "timestamps": [[token, t0_s, t1_s], ...]) a laugh, sob or gasp detection is
  narrowed to the non-silent frames within +-0.25 s of it that no word covers (extent "words"); duration and level re
  ASL are then measured. EVT-01 segments have extent "frames". The judge (qc_emotion.py) enforces duration and level
  caps only on measured extents.

usage:
  python emo_events.py detect --items JSONL --out JSONL --backend panns --weights Cnn14_mAP=0.431.pth
                              [--weights-sha256 HEX] [--timestamps ASR.jsonl ...] [--threshold 0.4] [--device cpu]
items JSONL lines: {"job_id": ..., "path": ...} (make_jobs.py items). Resumable: job ids already in --out are skipped.
Each output line keeps the window probabilities (frames), so the pilot can recalibrate THRESHOLD without the model.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

THRESHOLD = 0.4                     # METRICS EVT-02 initial value; calibrated against the ear in the emotion pilot
WINDOW_S, HOP_S = 1.0, 0.5          # METRICS EVT-02
CLASS_GROUPS = {                    # AudioSet display name -> (kind, group); METRICS 0.3.0 draft EVT-02 and EVT-05
    "Laughter": ("event", "laugh"), "Chuckle, chortle": ("event", "laugh"), "Snicker": ("event", "laugh"),
    "Belly laugh": ("event", "laugh"),
    "Crying, sobbing": ("event", "sob"), "Whimper": ("event", "sob"),
    "Gasp": ("event", "gasp"),
    "Shout": ("event", "shout"), "Yell": ("event", "shout"), "Bellow": ("event", "shout"),
    "Screaming": ("never", "screaming"), "Wail, moan": ("never", "wail_moan"), "Groan": ("never", "groan"),
    "Pant": ("never", "pant"), "Whispering": ("never", "whispering"), "Giggle": ("never", "giggle"),
    "Singing": ("never", "singing"), "Yawn": ("never", "yawn"),
    "Sigh": ("other", "sigh"), "Breathing": ("other", "breathing"), "Cough": ("other", "cough"),
    "Throat clearing": ("other", "throat_clearing"),
}
EVENT_GROUPS = ("laugh", "sob", "gasp", "shout")
REFINE_GROUPS = ("laugh", "sob", "gasp")         # shout is speech over the whole line, never narrowed
EVT01 = {"frame_s": 0.025, "hop_s": 0.010, "min_s": 0.080, "pause_min_s": 0.150, "flatness_min": 0.3,
         "level_min_db_re_asl": -45.0, "silent_below_db": 35.0, "voicing_r": 0.5, "f0_hz": (80.0, 1000.0),
         "band_hz": (100.0, 8000.0)}
REFINE = {"margin_s": 0.25, "bridge_s": 0.05, "silent_below_db": 35.0}


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def runs(mask):
    """[(start, end_exclusive)] of the True runs of a boolean sequence."""
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


# ---------------------------------------------------------------- EVT-01 (numpy only)
def _frames(x, n, hop):
    import numpy as np
    if len(x) < n:
        x = np.pad(x, (0, n - len(x)))
    count = 1 + (len(x) - n) // hop
    return x[np.arange(n)[None, :] + hop * np.arange(count)[:, None]]


def frame_features(x, sr, cfg=EVT01):
    """Per 25 ms frame every 10 ms: level (dBFS, 10 log10 mean square), spectral flatness of the Hann-windowed power
    spectrum in band_hz, and voicing = peak normalised autocorrelation over the lags of f0_hz (overlap-normalised)."""
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    n, hop = int(round(cfg["frame_s"] * sr)), int(round(cfg["hop_s"] * sr))
    F = _frames(x, n, hop)
    level = 10 * np.log10(np.maximum(np.mean(F * F, axis=1), 1e-20))
    nfft = 1 << (n - 1).bit_length()
    P = np.abs(np.fft.rfft(F * np.hanning(n), nfft, axis=1)) ** 2
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    band = (freqs >= cfg["band_hz"][0]) & (freqs <= min(cfg["band_hz"][1], sr / 2))
    Pb = P[:, band] + 1e-20
    flatness = np.exp(np.mean(np.log(Pb), axis=1)) / np.mean(Pb, axis=1)
    C = F - F.mean(axis=1, keepdims=True)
    lo = max(1, int(math.floor(sr / cfg["f0_hz"][1])))
    hi = min(n - 2, int(math.ceil(sr / cfg["f0_hz"][0])))
    ac = np.fft.irfft(np.abs(np.fft.rfft(C, 2 * nfft, axis=1)) ** 2, 2 * nfft, axis=1)[:, :n]
    cs = np.cumsum(C * C, axis=1)
    taus = np.arange(lo, hi + 1)
    e1 = cs[:, n - 1 - taus]                               # energy of x[0 : n - tau]
    e2 = cs[:, n - 1][:, None] - cs[:, taus - 1]           # energy of x[tau : n]
    r = ac[:, taus] / np.sqrt(np.maximum(e1 * e2, 1e-30))
    return {"level_db": level, "flatness": flatness, "voicing": r.max(axis=1), "hop_s": hop / sr, "frame_s": n / sr}


def evt01_segments(x, sr, asl_db, cfg=EVT01):
    """METRICS EVT-01 breath-noise segments (head, pause, tail) of a mono signal whose speech level is asl_db."""
    import numpy as np
    ff = frame_features(x, sr, cfg)
    lev, hop, fs = ff["level_db"], ff["hop_s"], ff["frame_s"]
    voiced = (ff["voicing"] >= cfg["voicing_r"]) & (lev >= asl_db - cfg["silent_below_db"])
    cand = (~voiced) & (ff["flatness"] >= cfg["flatness_min"]) & (lev >= asl_db + cfg["level_min_db_re_asl"])
    region = np.full(len(lev), "", dtype=object)
    vidx = np.flatnonzero(voiced)
    if vidx.size == 0:
        region[:] = "head"
    else:
        region[:vidx[0]] = "head"
        region[vidx[-1] + 1:] = "tail"
        gap = int(round(cfg["pause_min_s"] / cfg["hop_s"]))
        for a, b in zip(vidx[:-1], vidx[1:]):
            if b - a - 1 >= gap:
                region[a + 1:b] = "pause"
    min_frames = int(math.ceil(cfg["min_s"] / cfg["hop_s"] - 1e-9))
    out = []
    for pos in ("head", "pause", "tail"):
        for a, b in runs(cand & (region == pos)):
            if b - a < min_frames:
                continue
            t0 = a * hop + (fs - hop) / 2                    # frame centres +- hop/2 tile the segment
            power = float(np.mean(10 ** (lev[a:b] / 10)))
            out.append({"source": "EVT-01", "kind": "breath", "group": "breath_noise", "position": pos,
                        "extent": "frames", "t0": round(t0, 3), "t1": round(t0 + (b - a) * hop, 3),
                        "dur_ms": int(round((b - a) * hop * 1000)),
                        "level_db_re_asl": round(10 * math.log10(power) - asl_db, 2)})
    return sorted(out, key=lambda s: s["t0"])


# ---------------------------------------------------------------- EVT-02 tagger interface
def window_starts(seconds, win=WINDOW_S, hop=HOP_S):
    """Window starts covering [0, seconds]: 0, hop, 2 hop, ... until a window reaches the end."""
    starts = [0.0]
    while starts[-1] + win < seconds - 1e-9:
        starts.append(round(starts[-1] + hop, 6))
    return starts


def _resample(x, sr, rate):
    import numpy as np
    if int(sr) == int(rate):
        return np.asarray(x, dtype=np.float32)
    from scipy.signal import resample_poly
    g = math.gcd(int(sr), int(rate))
    return resample_poly(np.asarray(x, dtype=np.float64), int(rate) // g, int(sr) // g).astype(np.float32)


class EventTagger:
    """Window-level AudioSet tagger. A backend sets rate and labels and implements window_probs(batch) ->
    (n_windows, len(labels)) probabilities for a float32 batch of 1 s windows at rate."""
    rate = 16000
    labels = ()

    def window_probs(self, batch):
        raise NotImplementedError

    def missing_labels(self):
        have = set(self.labels)
        return [lab for lab in CLASS_GROUPS if lab not in have]

    def frames(self, wav, sr):
        import numpy as np
        y = _resample(wav, sr, self.rate)
        seconds = len(wav) / sr
        starts = window_starts(seconds)
        size = int(round(WINDOW_S * self.rate))
        batch = np.zeros((len(starts), size), dtype=np.float32)
        for k, s in enumerate(starts):
            a = int(round(s * self.rate))
            seg = y[a:a + size]
            batch[k, :len(seg)] = seg
        probs = np.asarray(self.window_probs(batch), dtype=np.float64)
        idx = {lab: i for i, lab in enumerate(self.labels)}
        keep = [lab for lab in CLASS_GROUPS if lab in idx]
        return [(s, min(s + WINDOW_S, seconds), {lab: float(probs[k, idx[lab]]) for lab in keep})
                for k, s in enumerate(starts)]


class PannsCnn14Tagger(EventTagger):
    """PANNs CNN14 AudioTagging (panns_inference), clipwise output per 1 s window at 32 kHz. Nothing is downloaded:
    panns_inference fetches its checkpoint when the file is missing or under 300 MB, and its AudioSet label CSV on
    import when ~/panns_data/class_labels_indices.csv is missing, so both are checked before the import."""
    rate = 32000
    MIN_BYTES = 3e8
    LABEL_FILE = Path.home() / "panns_data" / "class_labels_indices.csv"

    def __init__(self, weights, device="cpu", weights_sha256=None):
        w = Path(weights)
        if not w.is_file():
            raise SystemExit(f"PANNs CNN14 checkpoint not found: {w} (nothing is downloaded)")
        if w.stat().st_size < self.MIN_BYTES:
            raise SystemExit(f"{w} is under 300 MB; panns_inference would replace it by a download, refusing")
        self.weights_sha256 = sha_file(w)
        if weights_sha256 and self.weights_sha256 != weights_sha256.lower():
            raise SystemExit("PANNs checkpoint sha256 differs from --weights-sha256")
        if not self.LABEL_FILE.is_file():
            raise SystemExit(f"panns_inference downloads its label list on import when {self.LABEL_FILE} is missing; "
                             "place a pinned copy there first (nothing is downloaded here)")
        self.labels_sha256 = sha_file(self.LABEL_FILE)
        from panns_inference import AudioTagging, labels
        self.labels = tuple(labels)
        self.model = AudioTagging(checkpoint_path=str(w), device=device)

    def window_probs(self, batch):
        clipwise, _ = self.model.inference(batch)
        return clipwise


class BeatsTagger(EventTagger):
    """BEATs backend stub with the same interface. Checkpoint, AudioSet label map and BEATs code revision are
    PENDING_PIN (METRICS 0.3.0 EVT-02 picks PANNs CNN14 or BEATs); until then it refuses to tag."""
    rate = 16000

    def __init__(self, weights, label_map=None, device="cpu"):
        self.weights, self.label_map, self.device = weights, label_map, device
        self.labels = ()

    def window_probs(self, batch):
        raise NotImplementedError("BEATs backend is a stub: pin the checkpoint, its AudioSet label map and the BEATs "
                                  "code revision first")


class FakeTagger(EventTagger):
    """Scripted tagger for tests: events [(t0, t1, label, prob)]. A window gets prob for a label when it overlaps the
    event by at least min(0.25 s, half the event), every other watched label gets background."""

    def __init__(self, events=(), labels=None, background=0.02):
        self.events = list(events)
        self.labels = tuple(labels) if labels is not None else tuple(CLASS_GROUPS)
        self.background = background

    def frames(self, wav, sr):
        seconds = len(wav) / sr
        out = []
        for s in window_starts(seconds):
            e = min(s + WINDOW_S, seconds)
            p = {lab: self.background for lab in CLASS_GROUPS if lab in self.labels}
            for t0, t1, lab, prob in self.events:
                if lab in p and min(e, t1) - max(s, t0) >= min(0.25, (t1 - t0) / 2):
                    p[lab] = max(p[lab], prob)
            out.append((s, e, p))
        return out


def detections(frames, threshold=THRESHOLD):
    """Window probabilities -> detections per (kind, group): windows where a group label reaches threshold, overlapping
    windows merged; extent "windows"."""
    hits = {}
    for t0, t1, probs in frames:
        best = {}
        for lab, p in probs.items():
            if lab in CLASS_GROUPS and p >= threshold:
                key = CLASS_GROUPS[lab]
                if key not in best or p > best[key][1]:
                    best[key] = (lab, p)
        for key, (lab, p) in best.items():
            hits.setdefault(key, []).append((t0, t1, lab, p))
    out = []
    for (kind, group), ws in hits.items():
        cur = None
        for t0, t1, lab, p in sorted(ws):
            if cur is not None and t0 < cur["t1"] - 1e-9:
                cur["t1"] = max(cur["t1"], t1)
                if p > cur["peak"]:
                    cur["peak"], cur["label"] = p, lab
            else:
                if cur is not None:
                    out.append(cur)
                cur = {"source": "EVT-02", "kind": kind, "group": group, "label": lab, "t0": t0, "t1": t1, "peak": p,
                       "extent": "windows"}
        out.append(cur)
    for d in out:
        d["t0"], d["t1"], d["peak"] = round(d["t0"], 3), round(d["t1"], 3), round(d["peak"], 4)
        d["dur_ms"] = int(round((d["t1"] - d["t0"]) * 1000))
    return sorted(out, key=lambda d: (d["t0"], d["kind"], d["group"]))


# ---------------------------------------------------------------- measurement
def segment_level(x, sr, t0, t1, asl_db):
    """RMS level (dB) of x[t0:t1] re the clip's speech level; None for an empty or digitally silent span."""
    import numpy as np
    a, b = max(0, int(round(t0 * sr))), min(len(x), int(round(t1 * sr)))
    if b <= a:
        return None
    ms = float(np.mean(np.square(x[a:b])))
    return round(10 * math.log10(ms) - asl_db, 2) if ms > 0 else None


def refine(det, x, sr, asl_db, words, cfg=REFINE):
    """Narrow a tagger detection to the non-silent frames within +-margin of it that no word interval covers (gaps up
    to bridge_s joined); the run overlapping the detection most is the event (extent "words"). Unchanged when every
    non-silent frame there belongs to a word."""
    import pack_sft as ps
    lev, starts, ends = ps.frame_levels_db(x, sr)
    c = (starts + ends) / 2.0 / sr
    m = (c >= det["t0"] - cfg["margin_s"]) & (c <= det["t1"] + cfg["margin_s"]) & (lev >= asl_db - cfg["silent_below_db"])
    for w0, w1 in words:
        m &= ~((c >= w0) & (c <= w1))
    bridge = int(round(cfg["bridge_s"] / ps.HOP_S))
    merged = []
    for a, b in runs(m):
        if merged and a - merged[-1][1] <= bridge:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    if not merged:
        return det

    def ovl(r):
        return max(0.0, min(ends[r[1] - 1] / sr, det["t1"]) - max(starts[r[0]] / sr, det["t0"]))
    a, b = max(merged, key=lambda r: (ovl(r), r[1] - r[0]))
    t0, t1 = float(starts[a]) / sr, float(ends[b - 1]) / sr
    det.update(window_t0=det["t0"], window_t1=det["t1"], t0=round(t0, 3), t1=round(t1, 3),
               dur_ms=int(round((t1 - t0) * 1000)), extent="words", level_db_re_asl=segment_level(x, sr, t0, t1, asl_db))
    return det


def detect_one(path, tagger, threshold=THRESHOLD, words=None):
    """One clip -> {seconds, sample_rate, asl_db, frames, detections, evt01}."""
    import soundfile as sf
    import pack_sft as ps
    x, sr = sf.read(str(path), dtype="float64", always_2d=True)
    x = x.mean(axis=1)
    asl = ps.integrated_loudness(x, sr)
    frames = tagger.frames(x, sr)
    dets = detections(frames, threshold)
    for d in dets:
        d["level_db_re_asl"] = segment_level(x, sr, d["t0"], d["t1"], asl)
        if words and d["kind"] == "event" and d["group"] in REFINE_GROUPS:
            refine(d, x, sr, asl, words)
    return {"seconds": round(len(x) / sr, 4), "sample_rate": int(sr), "asl_db": round(asl, 3),
            "frames": [[round(t0, 3), round(t1, 3), {k: round(v, 4) for k, v in p.items()}] for t0, t1, p in frames],
            "detections": dets, "evt01": evt01_segments(x, sr, asl)}


def run_detect(items, tagger, out, threshold=THRESHOLD, words_by_job=None, run_info=None):
    """Append one line per item not yet in out; returns the number written. A failing clip is recorded with its error
    (the judge then rejects it as EVT:error); a stub backend stops the run."""
    out = Path(out)
    done = {r["job_id"] for r in read_jsonl(out)} if out.exists() else set()
    n = 0
    with open(out, "a", encoding="utf-8") as f:
        for it in items:
            if it["job_id"] in done:
                continue
            try:
                body = detect_one(it["path"], tagger, threshold, (words_by_job or {}).get(it["job_id"]))
            except NotImplementedError:
                raise
            except Exception as e:  # recorded; never retried here
                body = {"error": f"{type(e).__name__}: {e}"[:200]}
            f.write(json.dumps({"job_id": it["job_id"], **(run_info or {}), "threshold": threshold, **body}) + "\n")
            f.flush()
            done.add(it["job_id"])
            n += 1
    return n


def words_from_asr(paths):
    """{job_id: [(t0, t1), ...]} word intervals from ASR rows carrying timestamps, all engines together."""
    words = {}
    for p in paths or []:
        for r in read_jsonl(p):
            for ent in r.get("timestamps") or []:
                try:
                    words.setdefault(r["job_id"], []).append((float(ent[1]), float(ent[2])))
                except (TypeError, ValueError, IndexError):
                    continue
    return words


def main(argv=None):
    ap = argparse.ArgumentParser(description="EVT-01 and EVT-02 detections for emotion-batch teacher clips")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("detect")
    s.add_argument("--items", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--backend", choices=("panns", "beats"), required=True)
    s.add_argument("--weights", required=True, help="checkpoint file; never downloaded")
    s.add_argument("--weights-sha256")
    s.add_argument("--label-map", help="BEATs only (stub)")
    s.add_argument("--timestamps", nargs="*", help="ASR JSONL files whose rows carry word timestamps")
    s.add_argument("--threshold", type=float, default=THRESHOLD)
    s.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    if a.backend == "panns":
        tagger = PannsCnn14Tagger(a.weights, a.device, a.weights_sha256)
    else:
        tagger = BeatsTagger(a.weights, a.label_map, a.device)
    info = {"backend": a.backend, "weights_sha256": getattr(tagger, "weights_sha256", None),
            "missing_labels": tagger.missing_labels()}
    n = run_detect(read_jsonl(a.items), tagger, a.out, a.threshold, words_from_asr(a.timestamps), info)
    print(json.dumps({"written": n, **info}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
