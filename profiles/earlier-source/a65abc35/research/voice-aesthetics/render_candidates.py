#!/usr/bin/env python3
"""Voice-aesthetics candidate renderer.

--dry-run (tested, CPU, standard library only): validates candidates.json, fish-s2pro.json
and a natural-flow corpus against the corpus schema, plans every render job of the
requested stages and writes plan-manifest.json plus jobs.jsonl into a new directory.
It never imports torch, never touches a device and never reads model weights.

--gpu (UNTESTED; edge RTX PRO 4000 in a booked window only): renders the planned jobs with
the qwen-tts 0.1.1 SDK in the way research/vocal-candidate-study-20261114/run_candidate.py
uses it, adjusted for CustomVoice and VoiceDesign per the public model cards, and the Fish
S2-Pro arm with a reduced context. Every corpus line is synthesised in exactly one call;
nothing is spliced, stretched or padded inside an utterance (voice_profile.lock R1, R2, R4).

Run with `python -I render_candidates.py --dry-run --corpus-dir <dir> --out <new dir>`.
"""
import argparse
import hashlib
import json
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCHEMA_CANDIDATES = "galatea.voice-aesthetics.candidates/1"
SCHEMA_FISH = "galatea.voice-aesthetics.fish-arm/1"
SCHEMA_MANIFEST = "galatea.voice-aesthetics.render-manifest/1"
CORPUS_FILE = "natural-flow.zh-CN.jsonl"
LISTENING_FILE = "listening-set.json"
PREFLIGHT_FILE = "preflight-10.json"
LANGS = ("zh", "zh-en", "en", "ja")
USES = ("listen", "room", "barge")
ROW_REQUIRED = ("id", "category", "text", "lang", "uses")
ROW_OPTIONAL = ("pause_marks", "truncation_points", "notes")
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
LATIN_WORD_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")
VOWEL_RE = re.compile(r"[aeiouy]+")
CALLS = ("generate_custom_voice", "generate_voice_design", "generate_voice_clone")
CALL_TYPE = {"generate_custom_voice": "custom_voice", "generate_voice_design": "voice_design", "generate_voice_clone": "base"}
PAUSE_PUNCT = set("，、；：。！？…,.;:!?")
STAGES = ("prescreen", "probe", "finalist", "reference", "long-listen", "b2", "fish")
DEFAULT_STAGES = ("prescreen", "finalist", "reference", "long-listen", "b2", "fish")
PREFIX = {"prescreen": "A", "probe": "AP", "finalist": "B", "reference": "R", "long-listen": "LL", "b2": "B2",
          "fish": "BF", "fish-long-listen": "LLF", "preflight": "TPF"}
PENDING = "PENDING_SCREENING"
QWEN_FRAME_SAMPLES = 1920  # 12.5 Hz codec at 24 kHz (edge tts_stream.py FRAME)
LOCK_FILE = "voice_profile.lock"
METRICS_FILE = "METRICS.zh-CN.md"
GATE_KEYS = ("fish_code_licence_facl", "preset_reference_for_fish")
EVENT_PHASE = "A"  # blind pick and every engineering test: no tags of any kind (lock events.phase_A)


class InputMissing(Exception):
    """A required input file is absent (exit code 2, nothing planned)."""


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_text(text):
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def rel(path):
    """Path relative to this folder when possible; never an absolute user path in manifests."""
    path = Path(path).resolve()
    try:
        return path.relative_to(HERE).as_posix()
    except ValueError:
        return path.name


def load_json(path, what):
    path = Path(path)
    if not path.is_file():
        raise InputMissing(f"{what} not found: {rel(path)}")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def normalized(text):
    return "".join(c.lower() for c in unicodedata.normalize("NFKC", text) if unicodedata.category(c)[0] in "LN")


def text_units(text):
    cjk = kana = 0
    for ch in text:
        o = ord(ch)
        if 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0xF900 <= o <= 0xFAFF or 0x20000 <= o <= 0x2FFFF:
            cjk += 1
        elif 0x3040 <= o <= 0x30FF or 0x31F0 <= o <= 0x31FF or 0xFF66 <= o <= 0xFF9F:
            kana += 1
    words = LATIN_WORD_RE.findall(text)
    latin_syllables = sum(max(1, len(VOWEL_RE.findall(w.lower()))) for w in words)
    punct = sum(1 for ch in text if ch in PAUSE_PUNCT)
    return {"cjk": cjk, "kana": kana, "latin_words": len(words), "latin_syllables": latin_syllables,
            "pause_punct": punct, "syllables_est": cjk + kana + latin_syllables, "utf8_bytes": len(text.encode("utf-8"))}


def estimate_seconds(units, est):
    s = (units["cjk"] / est["cjk_chars_per_second"] + units["kana"] / est["kana_chars_per_second"]
         + units["latin_words"] / est["latin_words_per_second"])
    s += units["pause_punct"] * est["pause_seconds_per_punctuation"] + est["edge_seconds"]
    return round(s, 3)


def frames_cap(units, policy):
    n = (policy["floor_frames"] + policy["frames_per_cjk_char"] * units["cjk"]
         + policy["frames_per_kana_char"] * units["kana"] + policy["frames_per_latin_word"] * units["latin_words"])
    return min(int(n), int(policy["ceiling_frames"])), n > policy["ceiling_frames"]


def text_hazards(text):
    out = []
    if any(c in text for c in "[]［］"):
        out.append("square brackets collide with the Fish inline [tag] syntax and would be read aloud by Qwen")
    if "<|" in text or "|>" in text:
        out.append("special-token marker '<|' or '|>' in text")
    if any(unicodedata.category(c) == "Cc" and c != "\n" for c in text):
        out.append("control characters in text")
    return out


def forbidden_hits(text, terms):
    low = text.lower()
    return sorted({t for t in terms if t.lower() in low})


def lock_binding(lock_path, metrics_path, fish, corpus, corpus_is_real, errors):
    """Bind a plan to voice_profile.lock with stdlib regexes (no YAML parser): sidecar pin, metric-spec pin,
    gate mirror in fish-s2pro.json, and the natural-flow corpus pin when the real corpus is used."""
    lock_path, metrics_path = Path(lock_path), Path(metrics_path)
    info = {"path": rel(lock_path), "sha256": None, "sidecar_sha256": None, "sidecar_match": False,
            "metric_spec": {"path": rel(metrics_path), "sha256": None, "lock_recorded": None, "match": False},
            "gates": {}, "corpus_pin": None, "event_phase": EVENT_PHASE}
    if not lock_path.is_file():
        errors.append(f"lock not found: {rel(lock_path)}")
        return info
    raw = lock_path.read_bytes()
    text = raw.decode("utf-8")
    info["sha256"] = sha256_bytes(raw)
    side = lock_path.with_name(lock_path.name + ".sha256")
    if side.is_file():
        info["sidecar_sha256"] = side.read_text(encoding="ascii").split()[0]
        info["sidecar_match"] = info["sidecar_sha256"] == info["sha256"]
    if not info["sidecar_match"]:
        errors.append(f"{LOCK_FILE}.sha256 does not match the lock (stale pin)")
    block = re.search(r"^metric_spec:[ \t]*\n((?:[ \t]+.*\n)+)", text, re.M)
    recorded = re.search(r"^[ \t]+sha256:[ \t]*(\S+)", block.group(1), re.M) if block else None
    info["metric_spec"]["lock_recorded"] = recorded.group(1) if recorded else None
    if metrics_path.is_file():
        info["metric_spec"]["sha256"] = sha256_file(metrics_path)
    info["metric_spec"]["match"] = (info["metric_spec"]["sha256"] is not None
                                    and info["metric_spec"]["lock_recorded"] == info["metric_spec"]["sha256"])
    if not info["metric_spec"]["match"]:
        errors.append(f"lock metric_spec.sha256 does not match {METRICS_FILE}")
    for key in GATE_KEYS:
        found = re.search(rf"^[ \t]+{key}:[ \t]*\n[ \t]+status:[ \t]*([A-Z_]+)", text, re.M)
        info["gates"][key] = found.group(1) if found else None
        mirrored = fish.get("gates", {}).get(key)
        if mirrored != info["gates"][key]:
            errors.append(f"fish-s2pro.json gates.{key} ({mirrored}) does not mirror the lock ({info['gates'][key]})")
    pin = re.search(r"natural_flow:[ \t]*\{[^}]*sha256:[ \t]*([0-9a-f]{64})", text)
    info["corpus_pin"] = pin.group(1) if pin else None
    if corpus_is_real and info["corpus_pin"] != corpus["sha256"]:
        errors.append(f"corpus sha256 {corpus['sha256'][:12]} differs from the lock pin {str(info['corpus_pin'])[:12]} (re-pin the lock)")
    return info


# ---------------------------------------------------------------- corpus

PAUSE_KINDS = ("comma", "breath", "thinking")


def is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def validate_offsets(row, key, where, errors, warnings):
    """Offsets are Unicode code points between characters: at=k means between text[k-1] and text[k]."""
    value, text = row[key], row.get("text")
    length = len(text) if isinstance(text, str) else 0
    if key == "pause_marks" and isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
        if not all(is_int(v.get("at")) and isinstance(v.get("kind"), str) for v in value):
            errors.append(f"{where}: pause_marks entries must be {{at: int, kind: str}}")
            return False
        unknown = sorted({v["kind"] for v in value} - set(PAUSE_KINDS))
        if unknown:
            warnings.append(f"{where}: pause_marks kinds {unknown} not in {list(PAUSE_KINDS)}")
        value = [v["at"] for v in value]
    if isinstance(value, list) and value and all(is_int(v) for v in value):
        ok = all(0 < v < length for v in value) and all(a < b for a, b in zip(value, value[1:]))
        if not ok:
            errors.append(f"{where}: {key} {value} must be strictly increasing character offsets inside (0, {length})")
        return ok
    errors.append(f"{where}: {key} must be a non-empty list of integer offsets"
                  + (" or of {at, kind} objects" if key == "pause_marks" else ""))
    return False


def licensed_pauses(row):
    """Punctuation pauses plus breath/thinking marks; comma marks sit on punctuation and are not double-counted."""
    extra = sum(1 for m in row.get("pause_marks", []) if isinstance(m, dict) and m.get("kind") in ("breath", "thinking"))
    return text_units(row["text"])["pause_punct"] + extra


def validate_row(row, where, errors, warnings):
    before = len(errors)
    for k in ROW_REQUIRED:
        if k not in row:
            errors.append(f"{where}: missing field {k!r}")
    unknown = sorted(set(row) - set(ROW_REQUIRED) - set(ROW_OPTIONAL))
    if unknown:
        warnings.append(f"{where}: unknown fields {unknown} kept but unused")
    rid = row.get("id")
    if "id" in row and not (isinstance(rid, str) and ID_RE.match(rid)):
        errors.append(f"{where}: id {rid!r} is not a file-safe identifier [A-Za-z0-9][A-Za-z0-9._-]*")
    if "category" in row and not (isinstance(row["category"], str) and row["category"].strip()):
        errors.append(f"{where}: category must be a non-empty string")
    text = row.get("text")
    if "text" in row:
        if not isinstance(text, str) or not text.strip():
            errors.append(f"{where}: text must be a non-empty string")
        else:
            errors.extend(f"{where}: {h}" for h in text_hazards(text))
            if text != text.strip():
                warnings.append(f"{where}: leading or trailing whitespace in text")
            if "\n" in text:
                warnings.append(f"{where}: line break inside text")
    lang = row.get("lang")
    if "lang" in row and lang not in LANGS:
        errors.append(f"{where}: lang {lang!r} not in {list(LANGS)}")
    uses = row.get("uses")
    if "uses" in row:
        if not isinstance(uses, list) or not uses:
            errors.append(f"{where}: uses must be a non-empty list")
        else:
            bad = [u for u in uses if u not in USES]
            if bad:
                errors.append(f"{where}: uses contains {bad}; allowed {list(USES)}")
            if len(set(map(str, uses))) != len(uses):
                warnings.append(f"{where}: duplicate entries in uses")
            if "barge" in uses and "truncation_points" not in row:
                warnings.append(f"{where}: barge use without truncation_points")
    if isinstance(text, str) and text.strip() and lang in LANGS:
        u = text_units(text)
        if lang == "zh" and u["latin_words"]:
            warnings.append(f"{where}: lang zh but Latin words present (zh-en?)")
        if lang == "zh-en" and not (u["latin_words"] and u["cjk"]):
            warnings.append(f"{where}: lang zh-en but the line is not mixed")
        if lang == "en" and (u["cjk"] or u["kana"]):
            warnings.append(f"{where}: lang en but CJK or kana present")
        if lang == "ja" and not u["kana"]:
            warnings.append(f"{where}: lang ja but no kana")
    for key in ("truncation_points", "pause_marks"):
        if key in row:
            validate_offsets(row, key, where, errors, warnings)
    if "notes" in row and not isinstance(row["notes"], str):
        errors.append(f"{where}: notes must be a string")
    return len(errors) == before


def _ids_from(x):
    if isinstance(x, list):
        if all(isinstance(i, str) for i in x):
            return list(x)
        if all(isinstance(i, dict) and isinstance(i.get("id"), str) for i in x):
            return [i["id"] for i in x]
    return None


def parse_listening_set(obj):
    """Return ({group: ids}, shape). The corpus agent's shape is {"blind_pick": {"ids"}, "long_listen": {"ids"}};
    plain lists or a top-level ids/items list count as blind_pick."""
    got = _ids_from(obj)
    if got is not None:
        return {"blind_pick": got}, "list"
    if isinstance(obj, dict):
        for key in ("ids", "items", "set", "listening_set", "listen"):
            got = _ids_from(obj.get(key))
            if got is not None:
                return {"blind_pick": got}, f"object.{key}"
        source = obj["sets"] if isinstance(obj.get("sets"), dict) else obj
        groups = {}
        for name, value in source.items():
            part = _ids_from(value) if not isinstance(value, dict) else _ids_from(value.get("ids", value.get("items")))
            if part is not None:
                groups[name] = part
            elif source is obj.get("sets"):
                raise ValueError(f"listening-set sets.{name} has no id list")
        if groups:
            return groups, "object.groups"
    raise ValueError("unrecognised listening-set shape; expected id lists, {id} lists, or groups such as blind_pick/long_listen with ids")


def load_corpus(corpus_dir, errors, warnings):
    corpus_dir = Path(corpus_dir)
    path = corpus_dir / CORPUS_FILE
    if not path.is_file():
        raise InputMissing(f"corpus not found: {rel(path)} (being written by the corpus agent; test with --corpus-dir fixtures/corpus-fixture)")
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        errors.append(f"{CORPUS_FILE}: not UTF-8 ({error})")
        text = ""
    if text.startswith("﻿"):
        warnings.append(f"{CORPUS_FILE}: UTF-8 BOM present")
        text = text[1:]
    rows, seen = [], {}
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        where = f"{CORPUS_FILE}:{lineno}"
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            errors.append(f"{where}: invalid JSON ({error.msg})")
            continue
        if not isinstance(row, dict):
            errors.append(f"{where}: line is not a JSON object")
            continue
        ok = validate_row(row, where, errors, warnings)
        rid = row.get("id")
        if isinstance(rid, str):
            if rid in seen:
                errors.append(f"{where}: duplicate id {rid!r} (first at line {seen[rid]})")
                ok = False
            else:
                seen[rid] = lineno
        if ok:
            rows.append(row)
    valid = {r["id"] for r in rows}

    def checked(ids, label):
        dedup = list(dict.fromkeys(ids))
        if len(dedup) != len(ids):
            warnings.append(f"{label}: duplicate ids removed")
        missing = [i for i in dedup if i not in seen]
        if missing:
            errors.append(f"{label}: ids not in the corpus: {missing}")
        invalid = [i for i in dedup if i in seen and i not in valid]
        if invalid:
            errors.append(f"{label}: ids refer to invalid corpus rows: {invalid}")
        return [i for i in dedup if i in valid]

    listening = {"path": None, "sha256": None, "shape": None, "groups": {}}
    lpath = corpus_dir / LISTENING_FILE
    if lpath.is_file():
        listening.update(path=rel(lpath), sha256=sha256_file(lpath))
        try:
            groups, shape = parse_listening_set(json.loads(lpath.read_text(encoding="utf-8-sig")))
            listening["shape"] = shape
            listening["groups"] = {name: checked(ids, f"{LISTENING_FILE}:{name}") for name, ids in groups.items()}
            if not listening["groups"].get("blind_pick"):
                errors.append(f"{LISTENING_FILE}: no blind_pick ids; the finalist stage cannot be planned")
        except (ValueError, json.JSONDecodeError) as error:
            errors.append(f"{LISTENING_FILE}: {error}")
    else:
        errors.append(f"{LISTENING_FILE} not found next to the corpus; the finalist stage cannot be planned")
    preflight = {"path": None, "sha256": None, "ids": []}
    ppath = corpus_dir / PREFLIGHT_FILE
    if ppath.is_file():
        preflight.update(path=rel(ppath), sha256=sha256_file(ppath))
        try:
            entries = json.loads(ppath.read_text(encoding="utf-8-sig")).get("entries", [])
            preflight["ids"] = checked([e["id"] for e in entries], PREFLIGHT_FILE)
        except (ValueError, KeyError, TypeError, AttributeError, json.JSONDecodeError) as error:
            errors.append(f"{PREFLIGHT_FILE}: unreadable ({error!r})")
    else:
        warnings.append(f"{PREFLIGHT_FILE} not found; the teacher go/no-go renders are not planned")
    corpus = {"path": rel(path), "sha256": sha256_bytes(raw), "rows_total": len(seen), "rows_valid": len(rows)}
    return rows, corpus, listening, preflight


# ---------------------------------------------------------------- configs

def validate_candidates(cand, rows, errors, warnings):
    if cand.get("schema") != SCHEMA_CANDIDATES:
        errors.append(f"candidates.json: schema must be {SCHEMA_CANDIDATES}")
        return
    required = ("content_boundaries", "runtime", "models", "sampling", "max_new_tokens_policy", "language_param_map",
                "instruct_texts", "design_descriptions", "seeds", "arms", "prescreen_subset", "b2_subset",
                "finalist_slots", "user_pick", "reference_clips", "long_listen", "loudness", "planning_estimates")
    absent = [k for k in required if k not in cand]
    if absent:
        errors.append(f"candidates.json: missing sections {absent}")
        return
    terms = cand["content_boundaries"]["forbidden_style_terms"]
    if cand.get("event_phase") != EVENT_PHASE or cand["content_boundaries"].get("phase_A_no_tags") is not True:
        errors.append("candidates.json: must declare event_phase A and phase_A_no_tags (lock events.phase_A)")
    models = cand["models"]
    for key, m in models.items():
        if not HEX40.match(str(m.get("revision", ""))):
            errors.append(f"candidates.json models.{key}: revision must be a 40-hex commit")
        if m.get("tts_model_type") not in ("custom_voice", "voice_design", "base"):
            errors.append(f"candidates.json models.{key}: unknown tts_model_type")
        for fname, w in m.get("weights", {}).items():
            if not HEX64.match(str(w.get("sha256", ""))):
                errors.append(f"candidates.json models.{key}.weights[{fname}]: sha256 must be 64-hex")
    master = cand["reference_clips"].get("master", {})
    ref_instructs = cand["reference_clips"].get("instructs", {})
    if not {"REF-M", "REF-M-SOFT"} <= set(ref_instructs) or master.get("text_key") not in cand["reference_clips"]["texts"]:
        errors.append("candidates.json reference_clips: master.text_key and instructs REF-M, REF-M-SOFT are required")
    for table, entries in (("instruct_texts", cand["instruct_texts"]), ("design_descriptions", cand["design_descriptions"]),
                           ("reference_clips.instructs", ref_instructs)):
        for key, variants in entries.items():
            for lang, text in variants.items():
                if not isinstance(text, str) or not text.strip():
                    errors.append(f"candidates.json {table}.{key}.{lang}: empty text")
                    continue
                hits = forbidden_hits(text, terms)
                if hits:
                    errors.append(f"candidates.json {table}.{key}.{lang}: forbidden style terms {hits}")
                if "[" in text or "]" in text:
                    errors.append(f"candidates.json {table}.{key}.{lang}: no bracket tags in phase A")
    arm_ids = set()
    for arm in cand["arms"] + cand.get("optional_probe_arms", []):
        aid = arm.get("id")
        where = f"candidates.json arm {aid!r}"
        if not (isinstance(aid, str) and ID_RE.match(aid)) or aid in arm_ids:
            errors.append(f"{where}: id missing, unsafe or duplicated")
            continue
        arm_ids.add(aid)
        m = models.get(arm.get("model"))
        if m is None:
            errors.append(f"{where}: unknown model {arm.get('model')!r}")
            continue
        call = arm.get("call")
        if call not in CALLS or CALL_TYPE[call] != m["tts_model_type"]:
            errors.append(f"{where}: call {call!r} does not match model type {m['tts_model_type']!r}")
        if call == "generate_voice_clone":
            errors.append(f"{where}: clone arms are not pre-screen arms (bridge path only)")
        if not isinstance(arm.get("non_streaming_mode"), bool) or not isinstance(arm.get("finalist_eligible"), bool):
            errors.append(f"{where}: non_streaming_mode and finalist_eligible must be booleans")
        if arm.get("stage") not in ("prescreen", "probe"):
            errors.append(f"{where}: stage must be prescreen or probe")
        key = arm.get("instruct")
        if call == "generate_custom_voice":
            if arm.get("speaker") not in m.get("speakers", {}):
                errors.append(f"{where}: speaker {arm.get('speaker')!r} not among the model's verified speakers")
            if key is not None and key not in cand["instruct_texts"]:
                errors.append(f"{where}: instruct key {key!r} not in instruct_texts")
            if key is not None and m.get("tts_model_size") == "0b6":
                errors.append(f"{where}: the SDK silently drops instruct for 0.6B CustomVoice")
        if call == "generate_voice_design" and key not in cand["design_descriptions"]:
            errors.append(f"{where}: VoiceDesign needs a description key from design_descriptions")
        if key is not None and arm.get("instruct_lang") not in ("zh", "en"):
            errors.append(f"{where}: instruct_lang must be zh or en")
    for name, seeds in cand["seeds"].items():
        if not (isinstance(seeds, list) and seeds and all(isinstance(s, int) and not isinstance(s, bool) for s in seeds)):
            errors.append(f"candidates.json seeds.{name}: must be a non-empty list of integers")
    missing_langs = [l for l in LANGS if l not in cand["language_param_map"]]
    if missing_langs:
        errors.append(f"candidates.json language_param_map lacks {missing_langs}")
    slots = cand["finalist_slots"]
    names = [s.get("slot") for s in slots]
    if names != ["F1", "F2", "F3"]:
        errors.append("candidates.json finalist_slots must be exactly F1, F2, F3")
    eligible = {a["id"] for a in cand["arms"] if a.get("finalist_eligible")}
    picked = [s.get("arm_id") for s in slots if s.get("arm_id") != PENDING]
    for arm_id in picked:
        if arm_id not in eligible:
            errors.append(f"candidates.json finalist slot arm {arm_id!r} is not a finalist-eligible arm")
    if len(set(picked)) != len(picked):
        errors.append("candidates.json finalist slots repeat an arm")
    pick = cand.get("user_pick", {}).get("slot")
    if pick != "PENDING_BLIND_PICK" and not any(s.get("slot") == pick and s.get("arm_id") != PENDING for s in slots):
        errors.append(f"candidates.json user_pick.slot {pick!r} must be PENDING_BLIND_PICK or a resolved finalist slot")
    spec = cand["prescreen_subset"]
    if sum(spec["quota_by_lang"].values()) != spec["size"]:
        warnings.append("candidates.json prescreen_subset quotas do not sum to size")
    for lang, text in cand["reference_clips"]["texts"].items():
        if lang not in LANGS:
            errors.append(f"candidates.json reference text language {lang!r} unknown")
        errors.extend(f"candidates.json reference text {lang}: {h}" for h in text_hazards(text))
        hits = forbidden_hits(text, terms)
        if hits:
            errors.append(f"candidates.json reference text {lang}: forbidden terms {hits}")
        n_ref = normalized(text)
        for row in rows:
            n_row = normalized(row["text"])
            if n_ref and n_row and (n_ref in n_row or n_row in n_ref):
                errors.append(f"candidates.json reference text {lang} overlaps corpus line {row['id']} (reference leakage)")
    if "EQ of any kind" not in cand["loudness"]["forbidden"]:
        errors.append("candidates.json loudness.forbidden must keep the EQ prohibition")
    policy, est = cand["max_new_tokens_policy"], cand["planning_estimates"]
    for row in rows:
        units = text_units(row["text"])
        cap, clipped = frames_cap(units, policy)
        if clipped:
            warnings.append(f"corpus line {row['id']}: frame cap clipped at the ceiling {policy['ceiling_frames']}")
        if estimate_seconds(units, est) / policy["frame_seconds"] > 0.8 * cap:
            warnings.append(f"corpus line {row['id']}: estimated length is close to the frame cap")


def validate_fish(fish, cand, rows, errors, warnings):
    if fish.get("schema") != SCHEMA_FISH:
        errors.append(f"fish-s2pro.json: schema must be {SCHEMA_FISH}")
        return
    model = fish["model"]
    if not HEX40.match(model.get("revision", "")) or not HEX40.match(model.get("code_revision", "")):
        errors.append("fish-s2pro.json: model revision and code_revision must be 40-hex commits")
    for name, digest in model.get("files_sha256", {}).items():
        if not HEX64.match(digest):
            errors.append(f"fish-s2pro.json: files_sha256[{name}] must be 64-hex")
    ctx = fish["runtime"].get("max_seq_len_override")
    if not (isinstance(ctx, int) and 3072 <= ctx <= 32768):
        errors.append("fish-s2pro.json: max_seq_len_override must be an integer in [3072, 32768]")
    sampling = fish["sampling"]
    if not (0 < sampling["temperature"] < 2 and 0 < sampling["top_p"] <= 1 and sampling["top_k"] >= 1):
        errors.append("fish-s2pro.json: sampling values outside the generator's asserted ranges")
    longest = max((text_units(r["text"])["utf8_bytes"] for r in rows), default=0)
    if sampling["chunk_length"] <= longest:
        errors.append(f"fish-s2pro.json: chunk_length {sampling['chunk_length']} must exceed the longest line ({longest} UTF-8 bytes) so each line is one batch")
    ref = fish["reference"]
    if ref.get("provenance") != "synthetic" or ref.get("never_real_person") is not True:
        errors.append("fish-s2pro.json: reference must be synthetic and never a real person")
    slots = {s["slot"] for s in cand["finalist_slots"]}
    if ref.get("source_slot") not in slots | {"USER_PICK"} or not set(ref.get("prerender_for_slots", [])) <= slots:
        errors.append("fish-s2pro.json: reference slots must be finalist slots or USER_PICK")
    if ref.get("text_key") not in cand["reference_clips"]["texts"]:
        errors.append("fish-s2pro.json: reference text_key not in candidates.json reference_clips.texts")
    clip = ref.get("clip_sha256", {})
    if not isinstance(clip, dict) or set(clip) != set(ref.get("prerender_for_slots", [])):
        errors.append("fish-s2pro.json: clip_sha256 must map every pre-render slot")
    if fish.get("event_phase") != EVENT_PHASE:
        errors.append("fish-s2pro.json: must declare event_phase A (lock events.phase_A)")
    ids = set()
    for arm in fish["arms"]:
        if not ID_RE.match(arm.get("id", "")) or arm["id"] in ids:
            errors.append(f"fish-s2pro.json: arm id {arm.get('id')!r} unsafe or duplicated")
        ids.add(arm.get("id"))
        if arm.get("leading_tag") is not None:
            errors.append(f"fish-s2pro.json: arm {arm['id']} has a tag; phase A allows no tags of any kind")
    if not any(a.get("leading_tag") is None for a in fish["arms"]):
        errors.append("fish-s2pro.json: an untagged FISH-PLAIN arm is required")
    lic = fish["licence"]
    for name in ("gate_weights", "gate_code_facl"):
        gate = lic.get(name, {})
        if gate.get("status") not in ("PASSED_PER_USER", "DECIDED_BY_USER") or not gate.get("user_verbatim"):
            warnings.append(f"fish-s2pro.json: licence.{name} has no recorded user decision")


# ---------------------------------------------------------------- planning

def order_key(seed, rid):
    return sha256_text(f"{seed}:{rid}")


def select_subset(rows, spec):
    """Deterministic stratified pick: per language, round-robin over categories, listen-first then sha256 order."""
    seed, prefer = spec["selection_seed"], set(spec["prefer_uses"])

    def key(r):
        return (0 if prefer & set(r["uses"]) else 1, order_key(seed, r["id"]))

    chosen, shortfall = [], 0
    for lang in LANGS:
        quota = spec["quota_by_lang"].get(lang, 0)
        buckets = {}
        for r in rows:
            if r["lang"] == lang:
                buckets.setdefault(r["category"], []).append(r)
        for items in buckets.values():
            items.sort(key=key)
        picked, cats = [], sorted(buckets)
        while len(picked) < quota and any(buckets[c] for c in cats):
            for c in cats:
                if buckets[c] and len(picked) < quota:
                    picked.append(buckets[c].pop(0))
        chosen += picked
        shortfall += quota - len(picked)
    taken = {r["id"] for r in chosen}
    for lang in LANGS:
        if shortfall <= 0:
            break
        rest = sorted((r for r in rows if r["lang"] == lang and r["id"] not in taken), key=key)[:shortfall]
        chosen += rest
        taken |= {r["id"] for r in rest}
        shortfall -= len(rest)
    return chosen, max(0, shortfall)


def probe_subset(subset, size):
    by_lang = {l: [r for r in subset if r["lang"] == l] for l in LANGS}
    out = []
    while len(out) < size and any(by_lang.values()):
        for lang in LANGS:
            if by_lang[lang] and len(out) < size:
                out.append(by_lang[lang].pop(0))
    return out


def long_listen_playlist(rows, spec, est, head_ids=(), exclude_ids=()):
    """Head = the corpus long_listen monologue in its own order (fixed gap); then other lines, never ones the user
    hears in blind_pick, B2 or preflight, until the target length. Identical for every arm."""
    by_id = {r["id"]: r for r in rows}
    rng = random.Random(spec["inter_utterance_gap"]["seed"])
    gap = spec["inter_utterance_gap"]
    entries, gaps, total = [], [], 0.0

    def push(rid, seed, p, block):
        nonlocal total
        if entries:
            g = spec["head_gap_s"] if block == "head" else round(rng.uniform(gap["low_s"], gap["high_s"]), 3)
            gaps.append(g)
            total += g
        entries.append({"position": len(entries), "corpus_id": rid, "seed": seed, "pass": p, "block": block})
        total += estimate_seconds(text_units(by_id[rid]["text"]), est)

    for rid in head_ids:
        push(rid, spec["pass_seeds"][0], 1, "head")
    skip = set(head_ids) | set(exclude_ids)
    eligible = [r for r in rows if set(r["uses"]) & set(spec["uses_any"]) and r["id"] not in skip]
    for p, seed in enumerate(spec["pass_seeds"]):
        if total >= spec["target_seconds"]:
            break
        for r in sorted(eligible, key=lambda r: order_key(f"{spec['playlist_seed']}:{p}", r["id"])):
            if total >= spec["target_seconds"]:
                break
            push(r["id"], seed, p + 1, "extension")
    status = "OK" if total >= spec["min_seconds"] else "SHORT"
    return {"entries": entries, "gaps_s": gaps, "estimated_seconds": round(total, 1), "status": status,
            "head_ids": list(head_ids), "excluded_ids": sorted(set(exclude_ids)), "declaration": spec["declaration"]}


GEN_KEYS = ("engine", "model_key", "call", "speaker", "instruct_key", "instruct_lang", "instruct_sha256", "language",
            "text_sha256", "seed", "max_new_tokens", "non_streaming_mode", "sampling_sha256", "leading_tag",
            "reference_slot")


def generation_key(job):
    """Identical generation parameters => one render; a resolved slot reuses the matching pre-screen render."""
    params = {k: job.get(k) for k in GEN_KEYS}
    params["voice"] = job.get("resolved_arm_id") or job["arm_id"]
    return sha256_bytes(canonical(params))


class Planner:
    def __init__(self, cand, fish, rows, groups, preflight_ids):
        self.cand, self.fish, self.rows = cand, fish, rows
        self.by_id = {r["id"]: r for r in rows}
        self.blind_ids = groups.get("blind_pick", [])
        self.head_ids = groups.get("long_listen", [])
        self.preflight_ids = preflight_ids
        self.jobs, self.seen = [], {}
        self.arms = {a["id"]: a for a in cand["arms"] + cand.get("optional_probe_arms", [])}
        self.slot_arm = {s["slot"]: (None if s["arm_id"] == PENDING else s["arm_id"]) for s in cand["finalist_slots"]}
        picked = cand.get("user_pick", {}).get("slot")
        self.pick_slot = picked if picked in self.slot_arm else "USER_PICK"  # Fish LLF/PF use the picked slot's reference
        self.qwen_sampling_sha = sha256_bytes(canonical(cand["sampling"]["qwen_default"]))
        fs = {k: fish["sampling"][k] for k in ("temperature", "top_p", "top_k", "chunk_length", "iterative_prompt")}
        fs["max_seq_len"] = fish["runtime"]["max_seq_len_override"]
        self.fish_sampling_sha = sha256_bytes(canonical(fs))

    def instruct(self, arm, override=None):
        """(key, lang, text, sha) for a call; override = a reference-master instruct key (REF-M, REF-M-SOFT)."""
        if override is not None:
            text = self.cand["reference_clips"]["instructs"][override]["zh"]
            return override, "zh", text, sha256_text(text)
        if arm["instruct"] is None:
            return None, None, None, None
        table = "design_descriptions" if arm["call"] == "generate_voice_design" else "instruct_texts"
        text = self.cand[table][arm["instruct"]][arm["instruct_lang"]]
        return arm["instruct"], arm["instruct_lang"], text, sha256_text(text)

    @staticmethod
    def master_override(arm):
        """Lock voice.clone_reference.master: preset L0/L1 masters use REF-M; L2/L3 and VoiceDesign keep their own."""
        if arm is not None and arm["call"] == "generate_custom_voice" and arm["instruct"] in (None, "L1"):
            return "REF-M"
        return None

    def add(self, stage, label, item_id, lang, text, seed, *, arm=None, fish_arm=None, ref_slot=None,
            synthesis_unit="corpus_line", extra=None, id_prefix=None, instruct_override=None):
        units = text_units(text)
        est = estimate_seconds(units, self.cand["planning_estimates"])
        job = {"job_id": f"{id_prefix or PREFIX[stage]}-{label}-{item_id}-s{seed}", "stage": stage, "arm_id": label,
               "resolved_arm_id": None, "engine": None, "model_key": None, "call": None, "speaker": None,
               "instruct_key": None, "instruct_lang": None, "instruct_sha256": None, "corpus_id": item_id,
               "corpus_lang": lang, "language": self.cand["language_param_map"][lang], "text_sha256": sha256_text(text),
               "seed": seed, "max_new_tokens": None, "non_streaming_mode": None, "sampling_sha256": None,
               "leading_tag": None, "reference_slot": ref_slot, "estimated_audio_seconds": est, "resolvable": False,
               "synthesis": {"unit": synthesis_unit, "calls": 1, "splice": False, "inserted_silence": False,
                             "derived_from": None}}
        if fish_arm is not None:
            cap, _ = frames_cap(units, self.fish["sampling"]["max_new_tokens_policy"])
            clip = self.fish["reference"]["clip_sha256"].get(ref_slot, "PENDING")
            job.update(engine="fish-speech", model_key="fish-s2pro", call="generate_long", max_new_tokens=cap,
                       sampling_sha256=self.fish_sampling_sha, leading_tag=fish_arm.get("leading_tag"),
                       resolvable=bool(HEX64.match(str(clip))), reference_sha256=clip)
        elif arm is not None:
            cap, _ = frames_cap(units, self.cand["max_new_tokens_policy"])
            key_i, lang_i, text_i, sha_i = self.instruct(arm, instruct_override)
            job.update(resolved_arm_id=arm["id"], engine="qwen-tts", model_key=arm["model"], call=arm["call"],
                       speaker=arm.get("speaker"), instruct_key=key_i, instruct_lang=lang_i,
                       instruct_sha256=sha_i, max_new_tokens=cap, non_streaming_mode=arm["non_streaming_mode"],
                       sampling_sha256=self.qwen_sampling_sha, resolvable=True,
                       instruct_chars=len(text_i) if text_i else 0)
        elif instruct_override is not None:
            job["instruct_key"] = instruct_override  # placeholder slot: planned contingency, resolved later
        job["event_phase"] = EVENT_PHASE
        job["rendered_text_sha256"] = sha256_text(text)  # phase A: the text sent is exactly the line, no tags
        if extra:
            job.update(extra)
        key = generation_key(job)
        job["generation_sha256"] = key
        if key in self.seen:
            job["reuse_of"] = self.seen[key]
        else:
            self.seen[key] = job["job_id"]
            job["reuse_of"] = None
        self.jobs.append(job)
        return job

    def slot_arm_record(self, slot):
        arm_id = self.slot_arm.get(slot)
        return self.arms.get(arm_id) if arm_id else None

    def lines(self, ids, stage, label, seeds, **kw):
        for rid in ids:
            r = self.by_id[rid]
            for seed in seeds:
                self.add(stage, label, rid, r["lang"], r["text"], seed, **kw)

    def plan(self, stages):
        cand, info = self.cand, {}
        subset, short = select_subset(self.rows, cand["prescreen_subset"])
        info["prescreen_subset"] = {"ids": [r["id"] for r in subset], "unfilled": short}
        heard = set(self.blind_ids) | set(self.head_ids) | set(self.preflight_ids)
        b2_rows, b2_short = select_subset([r for r in self.rows if r["id"] not in heard], cand["b2_subset"])
        b2_ids = [r["id"] for r in b2_rows]
        info["b2_subset"] = {"ids": b2_ids, "unfilled": b2_short, "disjoint_from": ["blind_pick", "long_listen", "preflight"]}
        info["blind_pick"] = list(self.blind_ids)
        info["preflight"] = list(self.preflight_ids)
        if "prescreen" in stages:
            for arm in cand["arms"]:
                for r in subset:
                    for seed in cand["seeds"]["prescreen"]:
                        self.add("prescreen", arm["id"], r["id"], r["lang"], r["text"], seed, arm=arm)
        if "probe" in stages:
            probe = probe_subset(subset, cand["prescreen_subset"]["probe_subset_size"])
            info["probe_subset"] = [r["id"] for r in probe]
            for arm in cand.get("optional_probe_arms", []):
                for r in probe:
                    self.add("probe", arm["id"], r["id"], r["lang"], r["text"], cand["seeds"]["prescreen"][0], arm=arm)
        slots = [s["slot"] for s in cand["finalist_slots"]]
        if "finalist" in stages:  # B1 short sessions: blind_pick x seeds 17/29/41
            for slot in slots:
                self.lines(self.blind_ids, "finalist", slot, cand["seeds"]["finalist"], arm=self.slot_arm_record(slot))
        if "reference" in stages:
            master_key = cand["reference_clips"]["master"]["text_key"]
            for slot in slots:
                arm = self.slot_arm_record(slot)
                for lang, text in cand["reference_clips"]["texts"].items():
                    is_master = lang == master_key
                    for seed in cand["seeds"]["reference_clip"]:
                        self.add("reference", slot, f"ref-{lang}", lang, text, seed, arm=arm,
                                 synthesis_unit="reference_master" if is_master else "reference_text",
                                 instruct_override=self.master_override(arm) if is_master else None)
                # Contingency for the adjust-master step: preset slots (or slots not yet resolved) get REF-M-SOFT masters.
                if arm is None or arm["call"] == "generate_custom_voice":
                    text = cand["reference_clips"]["texts"][master_key]
                    for seed in cand["seeds"]["reference_clip"]:
                        self.add("reference", f"{slot}.SOFT", f"ref-{master_key}", master_key, text, seed, arm=arm,
                                 synthesis_unit="reference_master_soft", instruct_override="REF-M-SOFT",
                                 extra={"contingency": "adjust_master; planned only for preset slots"})
        exclude = set(self.blind_ids) | set(self.preflight_ids) | set(b2_ids)
        playlist = long_listen_playlist(self.rows, cand["long_listen"], cand["planning_estimates"], self.head_ids, exclude)
        info["long_listen"] = playlist
        if "long-listen" in stages:
            for slot in slots:
                for e in playlist["entries"]:
                    r = self.by_id[e["corpus_id"]]
                    self.add("long-listen", slot, r["id"], r["lang"], r["text"], e["seed"], arm=self.slot_arm_record(slot),
                             extra={"programme_position": e["position"]})
        if "b2" in stages:  # Qwen side of B2 for every slot, so B2 can follow B1 at once
            for slot in slots:
                self.lines(b2_ids, "b2", slot, self.fish["seeds"], arm=self.slot_arm_record(slot))
        if "fish" in stages:  # phase A: the untagged FISH-PLAIN arm only
            plain = next(a for a in self.fish["arms"] if a["leading_tag"] is None)
            for slot in self.fish["reference"]["prerender_for_slots"]:
                self.lines(b2_ids, "fish", f"{plain['id']}.{slot}", self.fish["seeds"], fish_arm=plain, ref_slot=slot)
            for e in playlist["entries"]:
                r = self.by_id[e["corpus_id"]]
                self.add("fish", f"{plain['id']}.PICK", r["id"], r["lang"], r["text"], e["seed"], fish_arm=plain,
                         ref_slot=self.pick_slot, extra={"programme_position": e["position"]},
                         id_prefix=PREFIX["fish-long-listen"])
            # Timbre preflight (corpus preflight-10, untagged): decides the 2x A100 launch (lock pre_distillation_checks).
            self.lines(self.preflight_ids, "fish", f"{plain['id']}.PICK", self.fish["seeds"][:1], fish_arm=plain,
                       ref_slot=self.pick_slot, id_prefix=PREFIX["preflight"])
        info["timbre_preflight"] = list(self.preflight_ids)
        return info


def summarise(jobs, cand, fish):
    rtf = cand["planning_estimates"]["rtf_assumption"]
    loads = cand["planning_estimates"]["load_seconds_assumption"]
    by_stage, by_arm = {}, {}
    for j in jobs:
        s = by_stage.setdefault(j["stage"], {"jobs": 0, "unique_renders": 0, "resolvable": 0, "placeholders": 0,
                                             "estimated_audio_seconds": 0.0, "estimated_gpu_seconds": 0.0, "models": set()})
        s["jobs"] += 1
        by_arm[j["arm_id"]] = by_arm.get(j["arm_id"], 0) + 1
        if j["reuse_of"]:
            continue
        s["unique_renders"] += 1
        s["resolvable" if j["resolvable"] else "placeholders"] += 1
        s["estimated_audio_seconds"] += j["estimated_audio_seconds"]
        model = j["model_key"] or "qwen3-tts-1.7b-customvoice"
        factor = rtf.get(model, 1.0)
        s["estimated_gpu_seconds"] += j["estimated_audio_seconds"] * factor
        s["models"].add(model)
    for s in by_stage.values():
        s["estimated_gpu_seconds"] += sum(loads.get(m, 30) for m in s["models"])
        s["models"] = sorted(s["models"])
        s["estimated_audio_seconds"] = round(s["estimated_audio_seconds"], 1)
        s["estimated_gpu_seconds"] = round(s["estimated_gpu_seconds"], 1)
    return {"jobs_total": len(jobs), "by_stage": by_stage, "by_arm": by_arm,
            "estimate_label": cand["planning_estimates"]["label"],
            "estimate_basis": cand["planning_estimates"]["basis"]}


def build_plan(candidates_path, fish_path, corpus_dir, stages, lock_path=None, metrics_path=None):
    errors, warnings = [], []
    cand = load_json(candidates_path, "candidates.json")
    fish = load_json(fish_path, "fish-s2pro.json")
    rows, corpus, listening, preflight = load_corpus(corpus_dir, errors, warnings)
    corpus_is_real = Path(corpus_dir).resolve() == (HERE / "corpus").resolve()
    lock = lock_binding(lock_path or HERE / LOCK_FILE, metrics_path or HERE / METRICS_FILE, fish, corpus,
                        corpus_is_real, errors)
    config_errors = []
    for name, check in (("candidates.json", lambda: validate_candidates(cand, rows, config_errors, warnings)),
                        ("fish-s2pro.json", lambda: validate_fish(fish, cand, rows, config_errors, warnings))):
        try:
            check()
        except (KeyError, TypeError, AttributeError) as error:
            config_errors.append(f"{name}: malformed structure ({error!r})")
    errors.extend(config_errors)
    # Corpus errors exclude the bad rows but still plan the valid ones; config errors plan nothing.
    jobs, info = [], {}
    if not config_errors:
        planner = Planner(cand, fish, rows, listening["groups"], preflight["ids"])
        info = planner.plan(stages)
        jobs = planner.jobs
        for name in ("prescreen_subset", "b2_subset"):
            if info[name]["unfilled"]:
                warnings.append(f"{name} short by {info[name]['unfilled']} lines (not enough eligible corpus lines)")
        ll = info["long_listen"]
        if "long-listen" in stages and ll["status"] != "OK":
            warnings.append(f"long-listen programme estimated at {ll['estimated_seconds']} s, below the {cand['long_listen']['min_seconds']} s minimum")
    inputs = {"candidates": {"path": rel(candidates_path), "sha256": sha256_file(candidates_path)},
              "fish": {"path": rel(fish_path), "sha256": sha256_file(fish_path)},
              "corpus": corpus,
              "listening_set": dict({k: v for k, v in listening.items() if k != "groups"},
                                    groups={k: len(v) for k, v in listening["groups"].items()}),
              "timbre_preflight": {k: v for k, v in preflight.items() if k != "ids"},
              "corpus_source": "corpus" if corpus_is_real else "fixture_or_other",
              "lock": lock,
              "script_sha256": sha256_file(Path(__file__).resolve())}
    manifest = {
        "schema": SCHEMA_MANIFEST,
        "mode": "dry-run",
        "status": "DRY_RUN_VALIDATION_FAILED" if errors else "DRY_RUN_PLANNED_NOT_RENDERED",
        "lock_sha256": lock["sha256"],
        "metric_spec_sha256": lock["metric_spec"]["sha256"],
        "event_phase": EVENT_PHASE,
        "stages": list(stages),
        "inputs": inputs,
        "validation": {"errors": errors, "warnings": warnings},
        "plan": info,
        "summary": summarise(jobs, cand, fish) if jobs else {"jobs_total": 0},
        "jobs_sha256": sha256_bytes(b"".join(canonical(j) + b"\n" for j in jobs)),
        "job_samples": {s: [j for j in jobs if j["stage"] == s][:2] for s in dict.fromkeys(j["stage"] for j in jobs)},
        "red_line_process_conformance": {
            "one_call_per_corpus_line": all(j["synthesis"]["calls"] == 1 for j in jobs),
            "splices": sum(j["synthesis"]["splice"] for j in jobs),
            "inserted_silence_inside_utterances": sum(j["synthesis"]["inserted_silence"] for j in jobs),
            "inter_utterance_gaps": "declared in plan.long_listen only, between whole lines"},
        "deployment_note": "prefill budget for a FastTalker port: TMAX 1024 static positions minus CAP 400 frames; instruct_chars per job is recorded for that check",
        "quality_acceptance": "NOT_ASSESSED (nothing rendered)",
    }
    return manifest, jobs, cand, fish, rows


def write_outputs(out_dir, manifest, jobs, write_jobs):
    """plan-manifest.json always; the full jobs.jsonl only on request (re-planning reproduces it exactly)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    if write_jobs:
        with open(out_dir / "jobs.jsonl", "wb") as f:
            for j in jobs:
                f.write(canonical(j) + b"\n")
    manifest = dict(manifest, created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    jobs_file="jobs.jsonl" if write_jobs else None)
    (out_dir / "plan-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- GPU mode (UNTESTED)

def gpu_run(args, manifest, jobs, cand, fish, rows):
    """UNTESTED. Runs only on the edge in a booked window; mirrors run_candidate.py's finite protocol."""
    import gc
    import os
    import signal
    # Weights are local and hash-verified; never reach the Hub during a run (set before transformers is imported).
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import numpy as np
    import resource
    import soundfile as sf
    import torch

    bound = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if bound.get("jobs_sha256") != manifest["jobs_sha256"] or bound.get("inputs", {}).get("corpus", {}).get("sha256") != manifest["inputs"]["corpus"]["sha256"]:
        raise SystemExit("re-planned jobs or corpus differ from the bound dry-run manifest (use the same --stages)")
    if bound.get("lock_sha256") != manifest["lock_sha256"] or bound.get("metric_spec_sha256") != manifest["metric_spec_sha256"]:
        raise SystemExit("voice_profile.lock or METRICS changed since the bound dry run; re-run the dry run")
    weights = dict(w.split("=", 1) for w in args.weights)
    texts = {r["id"]: r["text"] for r in rows}
    texts.update({f"ref-{k}": v for k, v in cand["reference_clips"]["texts"].items()})
    todo = [j for j in jobs if j["stage"] in args.stage and j["resolvable"] and not j["reuse_of"]]
    if args.arms:
        todo = [j for j in todo if j["arm_id"] in args.arms]
    if args.limit:
        todo = todo[:args.limit]
    missing = sorted({j["model_key"] for j in todo if j["model_key"] != "fish-s2pro" and j["model_key"] not in weights})
    if missing or (any(j["model_key"] == "fish-s2pro" for j in todo) and not (args.fish_weights and args.fish_source)):
        raise SystemExit(f"missing --weights for {missing} or --fish-weights/--fish-source")
    needed = {j["reference_slot"] for j in todo if j["model_key"] == "fish-s2pro"}
    supplied = {item.split("=", 1)[0] for item in args.fish_reference}
    if needed - supplied:
        raise SystemExit(f"missing --fish-reference for slots {sorted(needed - supplied)}")

    def expired(signum, frame):
        raise TimeoutError("per-job 300 s limit")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    receipt = {"mode": "gpu", "status": "RUNNING", "untested_code_path": True, "manifest_jobs_sha256": manifest["jobs_sha256"],
               "lock_sha256": manifest["lock_sha256"], "metric_spec_sha256": manifest["metric_spec_sha256"],
               "event_phase": EVENT_PHASE, "inputs": manifest["inputs"], "started": time.time(), "models": {}, "jobs": []}

    def instruct_text(job):
        key, lang = job["instruct_key"], job["instruct_lang"]
        if key is None:
            return None
        if key in cand["reference_clips"].get("instructs", {}):
            text = cand["reference_clips"]["instructs"][key][lang]
        else:
            table = "design_descriptions" if job["call"] == "generate_voice_design" else "instruct_texts"
            text = cand[table][key][lang]
        if sha256_text(text) != job["instruct_sha256"]:
            raise RuntimeError("instruct text changed after planning")
        return text

    def save():
        tmp = out / "receipt.tmp"
        tmp.write_text(json.dumps(receipt, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(out / "receipt.json")

    def seed_all(seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    def verify(directory, expected):
        for name, digest in expected.items():
            if sha256_file(Path(directory) / name) != digest:
                raise SystemExit(f"weights hash mismatch: {name}")

    def load(model_key):
        if model_key == "fish-s2pro":
            return load_fish()
        m = cand["models"][model_key]
        verify(weights[model_key], {k: v["sha256"] for k, v in m["weights"].items()})
        from qwen_tts import Qwen3TTSModel
        model = Qwen3TTSModel.from_pretrained(weights[model_key], device_map="cuda:0", dtype=torch.bfloat16,
                                              attn_implementation=cand["runtime"]["attn_implementation"],
                                              local_files_only=True)
        inner = model.model
        if getattr(inner, "tts_model_type", None) != m["tts_model_type"] or getattr(inner, "tts_model_size", None) != m["tts_model_size"]:
            raise SystemExit(f"{model_key}: checkpoint type/size differ from candidates.json")
        sampling = {k: v for k, v in cand["sampling"]["qwen_default"].items() if k != "source"}

        def emit(job, text):
            kw = dict(text=text, language=job["language"], non_streaming_mode=job["non_streaming_mode"],
                      max_new_tokens=job["max_new_tokens"], **sampling)
            instruct = instruct_text(job)  # the job's own key: arm instruct, description, or REF-M / REF-M-SOFT
            if job["call"] == "generate_custom_voice":
                wavs, sr = model.generate_custom_voice(speaker=job["speaker"], instruct=instruct, **kw)
            elif job["call"] == "generate_voice_design":
                wavs, sr = model.generate_voice_design(instruct=instruct, **kw)
            else:
                raise RuntimeError("clone jobs are not planned in this scheme")
            frames = round(len(wavs[0]) / QWEN_FRAME_SAMPLES)
            return wavs[0], sr, {"frames_inferred": frames, "cap_hit_inferred": frames >= job["max_new_tokens"] - 1,
                                 "termination": "SDK_NOT_EXPOSED"}
        info = {"kind": "qwen-tts SDK batch, one call per line", "speakers": model.get_supported_speakers(),
                "streaming": False}
        return model, emit, info

    def load_fish():
        verify(args.fish_weights, fish["model"]["files_sha256"])
        sys.path.insert(0, str(args.fish_source))
        from fish_speech.models.text2semantic.inference import init_model, load_codec_model, encode_audio, decode_to_audio, generate_long
        from loguru import logger
        status = []
        sink = logger.add(lambda msg: status.append(str(msg)) if "Model weights loaded - Status:" in str(msg) else None)
        old = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.bfloat16)
            model, decode = init_model(Path(args.fish_weights), "cuda", torch.bfloat16, compile=False)
        finally:
            torch.set_default_dtype(old)
            logger.remove(sink)
        if len(status) != 1 or "All keys matched successfully" not in status[0]:
            raise SystemExit("Fish checkpoint keys not all matched")
        model.config.max_seq_len = int(fish["runtime"]["max_seq_len_override"])
        with torch.device("cuda"):
            model.setup_caches(max_batch_size=1, max_seq_len=model.config.max_seq_len, dtype=torch.bfloat16)
        model._cache_setup_done = True
        codec = load_codec_model(Path(args.fish_weights) / "codec.pth", "cuda", torch.bfloat16)
        refs = {}
        for item in args.fish_reference:
            slot, path = item.split("=", 1)
            if sha256_file(path) != fish["reference"]["clip_sha256"].get(slot):
                raise SystemExit(f"Fish reference for {slot} does not match fish-s2pro.json")
            refs[slot] = encode_audio(path, codec, "cuda").cpu()
        ref_text = cand["reference_clips"]["texts"][fish["reference"]["text_key"]]
        s = fish["sampling"]

        def emit(job, text):
            if job.get("leading_tag"):
                raise RuntimeError("phase A: no tags of any kind (lock events.phase_A)")
            rendered = text
            if sha256_text(rendered) != job["rendered_text_sha256"]:
                raise RuntimeError("rendered text differs from the planned line")
            chunks = []
            for response in generate_long(model=model, device="cuda", decode_one_token=decode, text=rendered, num_samples=1,
                                          max_new_tokens=job["max_new_tokens"], top_p=s["top_p"], top_k=s["top_k"],
                                          temperature=s["temperature"], compile=False, iterative_prompt=False,
                                          chunk_length=s["chunk_length"], prompt_text=[ref_text],
                                          prompt_tokens=[refs[job["reference_slot"]]]):
                if response.action == "sample":
                    chunks.append(response.codes)
                elif response.action != "next":
                    raise RuntimeError(f"unexpected Fish response {response.action}")
            if len(chunks) != 1:
                raise RuntimeError(f"Fish split one line into {len(chunks)} batches; one-shot synthesis required (R1, R4)")
            wave = decode_to_audio(chunks[0].to("cuda"), codec).cpu().float().numpy()
            return wave, codec.sample_rate, {"code_frames": int(chunks[0].shape[1]), "termination": "GENERATOR_NOT_EXPOSED",
                                             "rendered_text_sha256": sha256_text(rendered)}
        return model, emit, {"kind": "fish-speech generate_long, eager BF16, reduced context",
                             "context": model.config.max_seq_len, "streaming": False}

    save()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        for model_key in dict.fromkeys(j["model_key"] for j in todo):
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            with torch.inference_mode():
                model, emit, info = load(model_key)
            torch.cuda.synchronize()
            receipt["models"][model_key] = dict(info, load_seconds=time.perf_counter() - start,
                                                load_peak_allocated=torch.cuda.max_memory_allocated(),
                                                load_peak_reserved=torch.cuda.max_memory_reserved(),
                                                resident_allocated=torch.cuda.memory_allocated(),
                                                torch=torch.__version__, gpu=torch.cuda.get_device_name())
            save()
            for job in (j for j in todo if j["model_key"] == model_key):
                row = {"job_id": job["job_id"], "generation_sha256": job["generation_sha256"], "status": "RUNNING",
                       "lock_sha256": manifest["lock_sha256"], "event_phase": EVENT_PHASE,
                       "rendered_text_sha256": job["rendered_text_sha256"]}
                receipt["jobs"].append(row)
                save()
                signal.signal(signal.SIGALRM, expired)
                signal.alarm(300)
                text = texts[job["corpus_id"]]
                if sha256_text(text) != job["text_sha256"]:
                    raise RuntimeError("text changed after planning")
                seed_all(job["seed"])
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.inference_mode():
                    wave, sr, detail = emit(job, text)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0
                signal.alarm(0)
                wave = np.asarray(wave, dtype=np.float32).reshape(-1)
                if not len(wave) or not np.isfinite(wave).all():
                    raise ValueError("empty or non-finite audio")
                path = out / f"{job['job_id']}.wav"
                sf.write(path, wave, sr, subtype="FLOAT")
                seconds = len(wave) / sr
                row.update(status="GENERATED", file=path.name, sha256=sha256_file(path), sample_rate=sr, samples=len(wave),
                           audio_seconds=seconds, batch_ready_seconds=elapsed, rtf=elapsed / seconds,
                           streaming_first_pcm_seconds=None, peak=float(np.max(np.abs(wave))),
                           clipped_fraction=float(np.mean(np.abs(wave) >= 1)),
                           gpu_peak_allocated=torch.cuda.max_memory_allocated(),
                           gpu_peak_reserved=torch.cuda.max_memory_reserved(),
                           process_max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                           synthesis=job["synthesis"], **detail)
                save()
            del model, emit
            gc.collect()
            torch.cuda.empty_cache()
        receipt["status"] = "GENERATED_NOT_QUALITY_ASSESSED"
    except BaseException as error:  # keep partial evidence, never regenerate silently
        import traceback
        receipt.update(status="FAILED", error=repr(error), traceback=traceback.format_exc())
        if receipt["jobs"] and receipt["jobs"][-1]["status"] == "RUNNING":
            receipt["jobs"][-1].update(status="FAILED", error=repr(error))
    finally:
        signal.alarm(0)
        receipt["ended"] = time.time()
        save()
    return 0 if receipt["status"].startswith("GENERATED") else 1


# ---------------------------------------------------------------- CLI

def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--gpu", action="store_true", help="UNTESTED; edge booked window only")
    ap.add_argument("--candidates", type=Path, default=HERE / "candidates.json")
    ap.add_argument("--fish", type=Path, default=HERE / "fish-s2pro.json")
    ap.add_argument("--corpus-dir", type=Path, default=HERE / "corpus")
    ap.add_argument("--lock", type=Path, default=HERE / LOCK_FILE)
    ap.add_argument("--metrics", type=Path, default=HERE / METRICS_FILE)
    ap.add_argument("--stages", default=",".join(DEFAULT_STAGES))
    ap.add_argument("--include-probes", action="store_true")
    ap.add_argument("--write-jobs", action="store_true", help="dry run: also write the full jobs.jsonl")
    ap.add_argument("--out", type=Path, required=True, help="new directory; must not exist")
    ap.add_argument("--confirm-booked-window", action="store_true")
    ap.add_argument("--manifest", type=Path, help="dry-run plan-manifest.json that binds a GPU run")
    ap.add_argument("--stage", nargs="*", default=[], help="GPU mode: stages to render")
    ap.add_argument("--arms", nargs="*", default=[])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--weights", nargs="*", default=[], help="model_key=path")
    ap.add_argument("--fish-weights", type=Path)
    ap.add_argument("--fish-source", type=Path)
    ap.add_argument("--fish-reference", nargs="*", default=[], help="SLOT=path to a synthetic finalist reference")
    args = ap.parse_args(argv)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    if args.include_probes and "probe" not in stages:
        stages.insert(1, "probe")
    bad = [s for s in stages if s not in STAGES]
    if bad:
        ap.error(f"unknown stages {bad}; choose from {list(STAGES)}")
    args.stages = tuple(stages)
    return args


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.gpu and not (args.confirm_booked_window and args.manifest and args.stage):
        print("GPU mode is UNTESTED and needs --confirm-booked-window, --manifest from a dry run and --stage", file=sys.stderr)
        return 2
    try:
        manifest, jobs, cand, fish, rows = build_plan(args.candidates, args.fish, args.corpus_dir, args.stages,
                                                      args.lock, args.metrics)
    except InputMissing as error:
        print(f"INPUT_MISSING: {error}", file=sys.stderr)
        return 2
    if args.gpu:
        if manifest["validation"]["errors"]:
            print("refusing GPU run: validation errors", file=sys.stderr)
            return 1
        return gpu_run(args, manifest, jobs, cand, fish, rows)
    write_outputs(args.out, manifest, jobs, args.write_jobs)
    v = manifest["validation"]
    print(json.dumps({"status": manifest["status"], "errors": len(v["errors"]), "warnings": len(v["warnings"]),
                      "jobs_total": manifest["summary"]["jobs_total"], "jobs_sha256": manifest["jobs_sha256"],
                      "lock_sha256": manifest["lock_sha256"], "metric_spec_sha256": manifest["metric_spec_sha256"],
                      "out": rel(args.out)}, ensure_ascii=False))
    for line in v["errors"]:
        print("ERROR", line, file=sys.stderr)
    return 1 if v["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
