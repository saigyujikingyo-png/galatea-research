"""Japanese reading judge for QC v1.3-ja (DRAFT): Chinese cross-talk, skipped words and other misreadings.

The Japanese pilot (2026-11-27, one reviewer's listening relayed by the experimenter) found that QC v1.2-ja missed
non-numeral kanji read with a Chinese pronunciation (予想, 窓, 今日, 全体) and short skipped words (どうする, 昼): Whisper's
language model writes the expected Japanese back, so the reading error rate cannot see them. This asks an audio model
of another family than the Fish teacher, one call per clip, with emo_judge.py's request machinery (the key read only by
its named line, data URI audio for DashScope, cache, resume, an ERROR never re-sent automatically).

Answer schema (validate): chinese_reading, omitted, misread: lists of expected-text words (strings, at most
MAX_WORDS each); verdict "ok" or "problem", made consistent with the lists. flags(answer) gives the QC codes:
  JA-XTALK    a word read with a Chinese pronunciation
  JA-OMIT     a word of the expected text not spoken
  JA-MISREAD  another misreading
Flag only until it agrees with the listening (user 2026-11-27, relayed: the audio judge only flags, the ear decides);
calibrate.py-style agreement against the pilot's 80 tracks is in ja_judge_calibrate.py.

usage:
  python ja_judge.py --items JSONL --out JSONL --cache DIR --base-url URL --model NAME --provider NAME
                     [--key-label NAME] [--audio-data-uri] [--dry-run --requests-dir DIR]
items JSONL lines: {"job_id": ..., "path": ..., "text": ..., "lang": "ja"}
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import emo_judge as ej  # noqa: E402

SCHEMA = "galatea.voice-distill.ja-reading-judge/1"
MAX_WORDS = 20
SYSTEM_PROMPT = (
    "You check one synthetic Japanese speech clip against its expected text for a speech-synthesis quality check. "
    "Listen for three kinds of error: (1) a word of the expected text read with a Chinese (Mandarin) pronunciation "
    "instead of its Japanese reading, especially kanji words and numbers; (2) a word of the expected text that is not "
    "spoken at all (skipped, swallowed or cut off); (3) any other misreading (a wrong reading, a wrong number, a Latin "
    "term read wrongly). Do not report voice quality, emotion, speed or a slight accent that leaves the word "
    "recognisable. Reply with a single JSON object and nothing else, with exactly these keys:\n"
    "chinese_reading: a list of the expected-text words you heard read with a Chinese pronunciation ([] when none);\n"
    "omitted: a list of the expected-text words that were not spoken ([] when none);\n"
    "misread: a list of the other expected-text words read wrongly ([] when none);\n"
    'verdict: "ok" when all three lists are empty, otherwise "problem". Copy each word as it is written in the '
    "expected text.")
USER_TEXT = "Expected text (language: {lang}): {text}"
WITHOUT_REFERENCE = "Check this clip."
LISTS = ("chinese_reading", "omitted", "misread")
CODES = {"chinese_reading": "JA-XTALK", "omitted": "JA-OMIT", "misread": "JA-MISREAD"}


def validate(a):
    """The fixed schema, normalised (verdict follows the lists); ValueError naming the offending key otherwise."""
    if not isinstance(a, dict):
        raise ValueError("answer")
    out = {}
    for k in LISTS:
        v = a.get(k)
        if v is None:
            v = []
        if not isinstance(v, list) or len(v) > MAX_WORDS or any(not isinstance(w, str) or not w.strip() for w in v):
            raise ValueError(k)
        out[k] = [w.strip()[:40] for w in v]
    # the verdict is derived from the lists; the model's own spelling of it ("OK", "problems", missing) does not matter
    # (the first run lost 7 of 173 answers to that)
    out["verdict"] = "problem" if any(out[k] for k in LISTS) else "ok"
    return out


JA_READING = ej.Profile(SCHEMA, SYSTEM_PROMPT, USER_TEXT, WITHOUT_REFERENCE, WITHOUT_REFERENCE, validate)


def flags(answer):
    """QC flag codes of one validated answer, with the words: JA-XTALK:予想 ..."""
    if not answer:
        return []
    return [f"{CODES[k]}:{w}" for k in LISTS for w in answer.get(k, [])]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Japanese reading judge (QC v1.3-ja draft, flag only)")
    for k in ("--items", "--out", "--cache", "--base-url", "--model", "--provider"):
        ap.add_argument(k, required=True)
    ap.add_argument("--no-json-mode", action="store_true")
    ap.add_argument("--extra-params")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--requests-dir")
    ap.add_argument("--key-label")
    ap.add_argument("--audio-data-uri", action="store_true")
    a = ap.parse_args(argv)
    counts = ej.judge_items(ej.read_jsonl(a.items), a.out, base_url=a.base_url, model=a.model, provider=a.provider,
                            cache_dir=a.cache, transport=ej.UrllibTransport(a.timeout), dry_run=a.dry_run,
                            requests_dir=a.requests_dir, json_mode=not a.no_json_mode,
                            extra=json.loads(a.extra_params) if a.extra_params else None, key_label=a.key_label,
                            audio_data_uri=a.audio_data_uri, profile=JA_READING)
    print(json.dumps(counts, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
