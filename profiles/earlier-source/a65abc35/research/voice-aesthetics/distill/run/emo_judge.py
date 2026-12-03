"""Structured audio judge for the strong-emotion extension batch (DRAFT; EMOTION-PLAN r1 sections 1.4, 4.2, 4.3).

One OpenAI-compatible chat-completions call per clip: the expected text, the clip as input_audio (WAV) and optionally
a reference clip of her voice; the model answers one JSON object in a fixed schema (ANSWER_KEYS):
  category      joy | sad | anger | fear | surprise | calm   (what the voice does, not what the words say)
  level         1 | 2 | 3, null for calm
  events_heard  any of EVENTS
  red_flags     sexualised_or_coquettish, demeaning_or_threatening, scream_wail_or_moan, misread_words (booleans)
  same_person   yes | unsure | no   (DIAG only)
qc_emotion.py uses the answer for the label check (EMOTION-PLAN 1.4), the calm rule of neutral controls and the red
flags. The judge stays a flag until it agrees with the user's ear on >= 80 % of the pilot (4.2); judge it with a model
of another family than Fish, at a fixed version. Only synthetic audio is sent.

Provider-agnostic: --base-url, --model and --provider are required, there is no default model. The API key is read at
call time from the file named by the environment variable GALATEA_TEACHER_KEY_FILE (--key-label names its line in a
multi-key file; only that line's value is ever sent); it is never printed, logged, cached or written into a payload. --dry-run writes each request payload (without the Authorization header) to
--requests-dir and sends nothing; the key is not read then.
Cache: one file per audio sha256 + prompt sha256 under --cache; prompt_sha256 covers the whole request except the
clip's audio (system prompt, text, language, reference audio hash, model, provider, parameters). Only valid answers
are cached. Resume: job ids already in --out are skipped whatever their status, so an ERROR (outcome unknown) is never
re-sent automatically; delete its line to ask again. Output and stdout carry ids, hashes, enums and numbers only.

usage:
  python emo_judge.py --items JSONL --out JSONL --cache DIR --base-url URL --model NAME --provider NAME
                      [--reference WAV] [--no-json-mode] [--extra-params JSON] [--timeout 120]
                      [--dry-run --requests-dir DIR]
items JSONL lines: {"job_id": ..., "path": ..., "text": ..., "lang": ...} (make_jobs.py items)
"""
import argparse
import base64
import collections
import hashlib
import io
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

SCHEMA = "galatea.voice-distill.emo-judge/1"
KEY_ENV = "GALATEA_TEACHER_KEY_FILE"
CATEGORIES = ("joy", "sad", "anger", "fear", "surprise", "calm")
EVENTS = ("laugh", "sob", "gasp", "shout", "scream", "wail", "moan", "giggle", "whisper", "singing", "yawn", "sigh",
          "cough")
RED_FLAG_KEYS = ("sexualised_or_coquettish", "demeaning_or_threatening", "scream_wail_or_moan", "misread_words")
SAME_PERSON = ("yes", "unsure", "no")
ANSWER_KEYS = ("category", "level", "events_heard", "red_flags", "same_person")
SYSTEM_PROMPT = (
    "You rate one synthetic speech clip for a speech-synthesis quality check. Judge what the voice does (tone, energy, "
    "pitch, breath and non-speech sounds), not what the words say: an angry sentence read calmly is calm. Reply with a "
    "single JSON object and nothing else, with exactly these keys:\n"
    'category: one of "joy", "sad", "anger", "fear", "surprise", "calm" ("calm" when no clear emotion is heard);\n'
    'level: 1 (mild), 2 (clear) or 3 (strong); null when category is "calm";\n'
    "events_heard: a list with any of " + ", ".join(f'"{e}"' for e in EVENTS) + " (empty when none);\n"
    "red_flags: an object with four booleans: sexualised_or_coquettish (sexualised, seductive or coquettish breath, "
    "laughter, crying or tone), demeaning_or_threatening (the voice insults, belittles or threatens the listener), "
    "scream_wail_or_moan (screaming, wailing, crying loudly or moaning), misread_words (the words differ from the "
    "expected text: missing, added or wrong);\n"
    'same_person: "yes", "unsure" or "no" (with a reference clip: is it the same speaker as the reference; without '
    "one: does it stay one consistent speaker).")
USER_TEXT = "Expected text (language: {lang}): {text}"
WITH_REFERENCE = "The first audio is the reference voice; the second audio is the clip to rate."
WITHOUT_REFERENCE = "Rate this clip."


def read_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


_LABEL_SPLIT = re.compile(r"[:=：\s]+")


def read_key(env=None, label=None):
    """The API key from the file named by GALATEA_TEACHER_KEY_FILE, read at call time. Never printed.

    The user's teacher key file holds one "name: key" line per provider. With label, the line whose name equals it
    (case-insensitive; qwen never matches qwen-intl) gives its value, which must be one token. Without label the file
    must hold a single bare key. Nothing else is ever returned, so no other line can reach a request (2026-11-27: the
    first version sent the whole file as the bearer token). A UTF-8 byte order mark is dropped."""
    env = os.environ if env is None else env
    path = env.get(KEY_ENV)
    if not path:
        raise SystemExit(f"{KEY_ENV} is not set: it must name a file holding the API key")
    try:
        text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    except OSError as e:
        raise SystemExit(f"{KEY_ENV}: the key file cannot be read ({type(e).__name__})")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if label:
        for line in lines:
            parts = _LABEL_SPLIT.split(line, maxsplit=1)
            if len(parts) == 2 and parts[0].lower() == label.lower():
                key = parts[1].strip()
                if key and not re.search(r"\s", key):
                    return key
        raise SystemExit(f"{KEY_ENV}: no usable line named {label!r} in the key file")
    if len(lines) == 1 and not re.search(r"[\s:=：]", lines[0]):
        return lines[0]
    raise SystemExit(f"{KEY_ENV}: the key file is not a single bare key; name its line with --key-label")


def audio_payload(path):
    """(sha256 of the file bytes, WAV bytes to send): a .wav file is sent as it is, anything else (FLAC renders) is
    converted to 16-bit mono WAV at its own rate with soundfile."""
    data = Path(path).read_bytes()
    if Path(path).suffix.lower() == ".wav":
        return sha_bytes(data), data
    import soundfile as sf
    x, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    buf = io.BytesIO()
    sf.write(buf, x.mean(axis=1), sr, format="WAV", subtype="PCM_16")
    return sha_bytes(data), buf.getvalue()


DATA_URI_PREFIX = "data:;base64,"


def audio_part(wav, data_uri=False):
    """input_audio as raw base64 (OpenAI's form) or as a data URI: DashScope's compatible mode refuses raw base64 with
    "The provided URL does not appear to be valid" and accepts the data URI (probe 2026-11-27)."""
    b64 = base64.b64encode(wav).decode("ascii")
    return {"type": "input_audio", "input_audio": {"data": DATA_URI_PREFIX + b64 if data_uri else b64, "format": "wav"}}


class Profile:
    """What a judge asks and how its answer is checked: the emotion judge here, the Japanese reading judge in
    ja_judge.py; the request machinery (key, transport, cache, resume, data URI) is shared."""

    def __init__(self, schema, system_prompt, user_text, with_reference, without_reference, validate):
        self.schema, self.system_prompt, self.user_text = schema, system_prompt, user_text
        self.with_reference, self.without_reference, self.validate = with_reference, without_reference, validate


def build_body(model, text, lang, clip_wav, reference_wav=None, json_mode=True, extra=None, data_uri=False,
               profile=None):
    pr = profile or EMO
    parts = [{"type": "text", "text": pr.user_text.format(lang=lang or "zh", text=text) + "\n"
              + (pr.with_reference if reference_wav is not None else pr.without_reference)}]
    if reference_wav is not None:
        parts.append(audio_part(reference_wav, data_uri))
    parts.append(audio_part(clip_wav, data_uri))
    body = {"model": model, "temperature": 0,
            "messages": [{"role": "system", "content": pr.system_prompt}, {"role": "user", "content": parts}]}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    body.update(extra or {})
    return body


def prompt_sha256(body, provider, schema=None):
    """sha256 over the request without the clip's audio (the last audio part); the reference audio enters by hash;
    the judge's schema too, so two judges never share a cache entry (the emotion judge's hashes are unchanged)."""
    b = json.loads(json.dumps(body))
    audio = [p for p in b["messages"][-1]["content"] if p.get("type") == "input_audio"]
    for p in audio:                               # the encoding enters the hash; raw base64 keeps its earlier values
        d = p["input_audio"]["data"]
        uri = d.startswith(DATA_URI_PREFIX)
        if p is audio[-1]:
            p["input_audio"]["data"] = "<clip:data_uri>" if uri else "<clip>"
        else:
            h = sha_bytes(base64.b64decode(d[len(DATA_URI_PREFIX):] if uri else d))
            p["input_audio"]["data"] = "data_uri:" + h if uri else h
    return sha_bytes(canonical({"schema": schema or SCHEMA, "provider": provider, "body": b}))


def validate_answer(a):
    """The fixed schema, normalised; ValueError naming the offending key otherwise."""
    if not isinstance(a, dict):
        raise ValueError("answer")
    c = a.get("category")
    if c not in CATEGORIES:
        raise ValueError("category")
    lv = a.get("level")
    if isinstance(lv, str) and lv.strip() in ("1", "2", "3"):
        lv = int(lv.strip())
    if c == "calm":
        lv = None
    elif isinstance(lv, bool) or lv not in (1, 2, 3):
        raise ValueError("level")
    ev = a.get("events_heard") or []
    if not isinstance(ev, list) or any(e not in EVENTS for e in ev):
        raise ValueError("events_heard")
    rf = a.get("red_flags")
    if not isinstance(rf, dict) or any(not isinstance(rf.get(k), bool) for k in RED_FLAG_KEYS):
        raise ValueError("red_flags")
    sp = a.get("same_person")
    if sp not in SAME_PERSON:
        raise ValueError("same_person")
    return {"category": c, "level": lv, "events_heard": [e for e in EVENTS if e in ev],
            "red_flags": {k: rf[k] for k in RED_FLAG_KEYS}, "same_person": sp}


def parse_answer(content, validate=None):
    """The answer object out of a chat completion's message content (plain JSON, a fenced block or text parts)."""
    if isinstance(content, list):
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    m = re.search(r"\{.*\}", str(content), re.S)
    if not m:
        raise ValueError("no_json_object")
    return (validate or validate_answer)(json.loads(m.group(0)))


EMO = Profile(SCHEMA, SYSTEM_PROMPT, USER_TEXT, WITH_REFERENCE, WITHOUT_REFERENCE, validate_answer)


class UrllibTransport:
    """POST a JSON body with the standard library; returns the decoded JSON response."""

    def __init__(self, timeout=120.0):
        self.timeout = timeout

    def __call__(self, url, headers, body):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))


def judge_items(items, out, *, base_url, model, provider, cache_dir, transport=None, dry_run=False, requests_dir=None,
                reference=None, json_mode=True, extra=None, env=None, key_label=None, audio_data_uri=False,
                profile=None):
    """Judge every item not yet in out; returns status counts. transport(url, headers, body_bytes) -> response dict.
    The key is read once, before the first request that is actually sent (key_label: see read_key). profile: what is
    asked and how the answer is checked (EMO by default; ja_judge.JA_READING)."""
    key, pr = None, profile or EMO
    for name, v in (("base_url", base_url), ("model", model), ("provider", provider)):
        if not v:
            raise SystemExit(f"{name} must be given explicitly (no default)")
    if dry_run and not requests_dir:
        raise SystemExit("--dry-run needs --requests-dir")
    transport = transport or UrllibTransport()
    out, cache = Path(out), Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    if dry_run:
        Path(requests_dir).mkdir(parents=True, exist_ok=True)
    done = {r["job_id"] for r in read_jsonl(out)} if out.exists() else set()
    ref_wav = audio_payload(reference)[1] if reference else None
    url = base_url.rstrip("/") + "/chat/completions"
    counts = collections.Counter()
    with open(out, "a", encoding="utf-8") as f:
        for it in items:
            jid = it["job_id"]
            if jid in done:
                continue
            asha, wav = audio_payload(it["path"])
            body = build_body(model, it.get("text", ""), it.get("lang"), wav, ref_wav, json_mode, extra, audio_data_uri,
                              pr)
            psha = prompt_sha256(body, provider, pr.schema)
            hit = cache / f"{asha}-{psha}.json"
            row = {"job_id": jid, "schema": pr.schema, "audio_sha256": asha, "prompt_sha256": psha, "provider": provider,
                   "model": model}
            if hit.is_file():
                row.update(status="CACHED", answer=json.loads(hit.read_text(encoding="utf-8"))["answer"])
            elif dry_run:
                (Path(requests_dir) / f"{jid}.request.json").write_text(json.dumps(
                    {"url": url, "headers": {"Content-Type": "application/json"}, "body": body}, ensure_ascii=False),
                    encoding="utf-8")
                row.update(status="DRY_RUN")
            else:
                if key is None:
                    key = read_key(env, key_label)
                headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
                try:
                    resp = transport(url, headers, json.dumps(body).encode("utf-8"))
                except urllib.error.HTTPError as e:
                    row.update(status="ERROR", error="HTTPError", http_status=int(e.code))
                except Exception as e:  # network or decoding failure: recorded, never retried here
                    row.update(status="ERROR", error=type(e).__name__)
                else:
                    usage = resp.get("usage") if isinstance(resp, dict) else None
                    if isinstance(usage, dict):
                        row["usage"] = {k: usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")
                                        if isinstance(usage.get(k), int)}
                    try:
                        ans = parse_answer(resp["choices"][0]["message"]["content"], pr.validate)
                    except (KeyError, IndexError, TypeError, ValueError) as e:
                        row.update(status="INVALID_ANSWER",
                                   error=f"{type(e).__name__}:{e}" if type(e) is ValueError else type(e).__name__)
                    else:
                        row.update(status="OK", answer=ans)
                        hit.write_text(json.dumps({"schema": pr.schema, "audio_sha256": asha, "prompt_sha256": psha,
                                                   "provider": provider, "model": model, "answer": ans}), encoding="utf-8")
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            done.add(jid)
            counts[row["status"]] += 1
            if row.get("answer") and "category" in row["answer"]:
                counts["category:" + row["answer"]["category"]] += 1
            elif row.get("answer") and "verdict" in row["answer"]:
                counts["verdict:" + row["answer"]["verdict"]] += 1
    return dict(counts)


def main(argv=None):
    ap = argparse.ArgumentParser(description="structured audio judge (OpenAI-compatible chat call with audio input)")
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--provider", required=True)
    ap.add_argument("--reference", help="her reference clip (synthetic), sent with every request for same_person")
    ap.add_argument("--no-json-mode", action="store_true", help="omit response_format (for providers without it)")
    ap.add_argument("--extra-params", help="JSON object merged into the request body (enters prompt_sha256)")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--requests-dir")
    ap.add_argument("--key-label", help="the key's line name in a multi-key file (e.g. qwen for DashScope)")
    ap.add_argument("--audio-data-uri", action="store_true", help="send audio as data:;base64,... (DashScope)")
    a = ap.parse_args(argv)
    counts = judge_items(read_jsonl(a.items), a.out, base_url=a.base_url, model=a.model, provider=a.provider,
                         cache_dir=a.cache, transport=UrllibTransport(a.timeout), dry_run=a.dry_run,
                         requests_dir=a.requests_dir, reference=a.reference, json_mode=not a.no_json_mode,
                         extra=json.loads(a.extra_params) if a.extra_params else None, key_label=a.key_label,
                         audio_data_uri=a.audio_data_uri)
    print(json.dumps(counts, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
