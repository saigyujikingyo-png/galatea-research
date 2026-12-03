"""SER flags with emotion2vec+ (FunASR) for the strong-emotion extension batch (DRAFT; EMOTION-PLAN r1 section 4.2).

Flags only: whether the requested category is among the top two SER classes, and whether SER disagrees with the audio
judge (qc_emotion.py turns these into flags). SER never rejects on its own, never gives a label and never trains
anything; it is a test-time instrument only.

Caveats (EMOTION-PLAN 4.2, kept here because they decide how little the flags mean):
  - contamination: the seed model was fine-tuned on EmoBox, which contains CREMA-D and RAVDESS (acted English), and the
    base model derives from the seed, so scores on those sets say nothing about generalisation;
  - our synthetic Chinese voice is out of domain; local observation leans to surprised and happy, and the words outweigh
    the voice (a sad request on an irritated sentence scored angry 0.99);
  - the classifier prefers exaggerated acting, so high confidence together with extreme acoustics is an "overacted"
    flag, not a pass; nine classes, no intensity.

The model directory is passed explicitly and must already hold the model (FunASR would otherwise resolve the name on
its hub); nothing is downloaded. funasr (or a vendored funasr_detach via --funasr-source) is imported lazily.

usage: python ser_check.py --items JSONL --out JSONL --model-dir DIR [--funasr-source DIR] [--device cpu]
items JSONL lines: {"job_id": ..., "path": ...}; resumable (job ids already in --out are skipped).
"""
import argparse
import json
import sys
from pathlib import Path

SER_LABELS = ("angry", "disgusted", "fearful", "happy", "neutral", "other", "sad", "surprised", "unknown")
CATEGORY_TO_SER = {"joy": "happy", "sad": "sad", "anger": "angry", "fear": "fearful", "surprise": "surprised",
                   "calm": "neutral"}
SER_TO_CATEGORY = {v: k for k, v in CATEGORY_TO_SER.items()}
MODEL_FILES = ("config.yaml", "configuration.json")


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def canonical(label):
    """'生气/angry' -> 'angry'; '<unk>' -> 'unknown'."""
    s = str(label).strip()
    s = s.split("/")[-1].strip().lower()
    return "unknown" if s in ("<unk>", "unk", "") else s


def top(scores, k=2):
    return [[lab, round(scores[lab], 4)] for lab in sorted(scores, key=lambda l: (-scores[l], l))[:k]]


class Emotion2VecPlus:
    """emotion2vec+ utterance-level scores through FunASR AutoModel from a local model directory."""

    def __init__(self, model_dir, device="cpu", funasr_source=None):
        d = Path(model_dir)
        if not d.is_dir() or not any((d / n).is_file() for n in MODEL_FILES):
            raise SystemExit(f"{d}: not a local emotion2vec+ model directory (needs one of {MODEL_FILES}); "
                             "nothing is downloaded")
        if funasr_source:
            sys.path.insert(0, funasr_source)
            from funasr_detach import AutoModel
        else:
            from funasr import AutoModel
        self.model = AutoModel(model=str(d), device=device, disable_update=True)

    def scores(self, path):
        res = self.model.generate(str(path), granularity="utterance", extract_embedding=False)
        r = res[0]
        return {canonical(lab): float(s) for lab, s in zip(r["labels"], r["scores"])}


class FakeSER:
    """Scripted scores for tests: {file name: {label: score}}."""

    def __init__(self, table):
        self.table = table

    def scores(self, path):
        return {canonical(k): float(v) for k, v in self.table[Path(path).name].items()}


def run(items, ser, out):
    """Append {job_id, scores, top} per item not yet in out; returns the number written."""
    out = Path(out)
    done = {r["job_id"] for r in read_jsonl(out)} if out.exists() else set()
    n = 0
    with open(out, "a", encoding="utf-8") as f:
        for it in items:
            if it["job_id"] in done:
                continue
            try:
                sc = ser.scores(it["path"])
                row = {"job_id": it["job_id"], "scores": {k: round(v, 4) for k, v in sc.items()}, "top": top(sc)}
            except Exception as e:  # recorded; the judge simply has no SER flags for this clip
                row = {"job_id": it["job_id"], "error": f"{type(e).__name__}"}
            f.write(json.dumps(row) + "\n")
            done.add(it["job_id"])
            n += 1
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description="emotion2vec+ SER scores (flags only)")
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--funasr-source", help="directory holding a vendored funasr_detach")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    n = run(read_jsonl(a.items), Emotion2VecPlus(a.model_dir, a.device, a.funasr_source), a.out)
    print(json.dumps({"written": n}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
