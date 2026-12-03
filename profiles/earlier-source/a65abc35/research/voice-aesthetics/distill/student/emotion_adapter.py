# coding=utf-8
# Galatea G7-EMO (DRAFT, pending the user's and Root's review of lock 1.5.0): the student-side emotion channel of the
# G6 student (Qwen3-TTS-12Hz-1.7B fine-tuned with the 4-D style adapter). Design: EMOTION-PLAN.zh-CN.md r1 sections
# 1.1-1.7 and its draft STYLE-SPACE section 11 (11.3, 11.5, 11.9, 11.10); deployment: two checkpoints, the gentle
# student stays bit-identical and the emotion checkpoint is used on demand (user 2026-11-26, decision 6). Used by the
# G6 scripts (dataset.py, sft_12hz.py) only with --emotion_adapter, and by emotion_infer.py.
"""Emotion codes and training labels, the zero-initialised emotion adapter, its level-dependent norm penalty,
student-text event markers, the v3 sidecar with its cell whitelist, and the emotion section of the run receipt.

Codes.  5 categories x 3 levels = 15 cells, code = category_index * 3 + (level - 1).  none is code -1: it has no row,
its offset is an exact zero, and the training call site leaves none rows untouched (add_emotion_offset), so a none
line takes the G6 4-D path bit for bit.

Training labels (the `emotion` field of a training line): {"category": <category>, "level": 1|2|3}; absent, null or
{"category": "none"} is none.  Anything else (unknown category, level outside 1-3, wrong type or keys, a level given
for none) is unusable, and so is a line whose event markers do not pair with its label (EMOTION-PLAN 1.2).  Same
policy as the style labels (lock check R3.P2): sft_12hz.py refuses to start unless --allow_emotion_none_fallback is
given; then such lines train as plain none lines (code -1, event markers removed), logged by line index only and
counted in the run receipt.  Text is never logged.

Event markers exist in the student text only and are inserted only by the brainstem or the corpus packer
(insert_event_markers).  Every ASCII square bracket of the content becomes full-width first (escape_content_brackets),
so the content channel cannot smuggle a marker.  Escape after any text normalisation: an NFKC fold would turn the
full-width brackets back into ASCII (NFC keeps them; the repo's zh_numnorm and ja_numnorm leave them as they are).
"""
from __future__ import annotations

import json
import logging
import math
import numbers
import os
import re
import statistics
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from style_adapter import (
    HIDDEN_DIM,
    SIDECAR_SCHEMA,
    SPEAKER_ROW,
    SPEAKER_SLOT,
    STYLE_DIM,
    TRAIN_LABEL_RANGE,
    StyleRunReceipt,
    _plain_file_name,
    load_style_adapter,
    row_sha256_by_dtype,
    sha256_file,
    verify_checkpoint,
)

LOG = logging.getLogger("g6.style.emotion")  # child of the style logger: same handlers, same test capture

CATEGORIES: Tuple[str, ...] = ("joy", "sad", "anger", "fear", "surprise")
LEVELS: Tuple[int, ...] = (1, 2, 3)  # mild, clear, strong
NONE = "none"
NONE_CODE = -1
N_CODES = len(CATEGORIES) * len(LEVELS)
CODE_LAYOUT = (
    "code = category_index * 3 + (level - 1), categories in the listed order; none = -1 has no row and adds an exact zero"
)
# Norm bound ||style(s) + emo(c, i)|| <= rho_i * ||spk|| (draft STYLE-SPACE 11.3).  none keeps the style bound 0.5,
# which the style adapter's own penalty already enforces, so the emotion penalty covers the emotion rows only.
RHO_NONE = 0.5
RHO_BY_LEVEL: Dict[int, float] = {1: 0.5, 2: 0.6, 3: 0.7}
WHITELIST_MIN_LINES = 40  # verified training lines per cell before acceptance may whitelist it (draft 11.5)
CARRIER_CLAMP = 0.2  # c != none: each style axis within carrier +- 0.2 (EMOTION-PLAN 1.5 item 2)
CARRIER_BREATH_CLOSE_MAX = 0.0  # c != none: breath_close <= 0, no close-mic breathiness on top of an emotion
SOURCES: Tuple[str, ...] = ("EXPLICIT_USER_REQUEST", "PERFORMANCE", "SELF_AFFECT")  # EMOTION-PLAN 1.1

EVENT_TYPES: Tuple[str, ...] = ("laugh", "sob", "gasp", "shout")
EVENT_MARKERS: Dict[str, str] = {
    "laugh:1": "[轻笑]",
    "laugh:2": "[笑]",
    "laugh:3": "[大笑]",
    "sob": "[抽泣]",
    "gasp": "[倒吸气]",
    "shout": "[喊]",  # whole line: line start only
}
EVENT_KEYS: Tuple[str, ...] = tuple(EVENT_MARKERS)
MAX_EVENTS_PER_LINE = 2
MAX_PER_TYPE: Dict[str, int] = {"laugh": 2, "sob": 2, "gasp": 1, "shout": 1}
# Which line emotions each event may come with: {event: {category: line levels}}, line level 0 = none
# (EMOTION-PLAN 1.2: laugh with none, joy or surprise, surprise only laugh 1-2; sob with sad >= 2; gasp with fear or
# surprise >= 2; shout with joy, anger, fear or surprise at level 3).
EVENT_PAIRS: Dict[str, Dict[str, Tuple[int, ...]]] = {
    "laugh:1": {NONE: (0,), "joy": LEVELS, "surprise": LEVELS},
    "laugh:2": {NONE: (0,), "joy": LEVELS, "surprise": LEVELS},
    "laugh:3": {NONE: (0,), "joy": LEVELS},
    "sob": {"sad": (2, 3)},
    "gasp": {"fear": (2, 3), "surprise": (2, 3)},
    "shout": {"joy": (3,), "anger": (3,), "fear": (3,), "surprise": (3,)},
}

EMOTION_SIDECAR_SCHEMA = "galatea.voice.emotion_adapter.v3"
EMOTION_RECEIPT_SCHEMA = "galatea.voice.g7_emo_receipt.v1"
EMOTION_WEIGHTS = "emotion_adapter.safetensors"
EMOTION_SIDECAR = "emotion_adapter.json"
EMO_SOURCES = ("emotion_adapter.py", "emotion_infer.py", "dataset.py", "sft_12hz.py")

# Exit codes of sft_12hz.py with --emotion_adapter (each also written to the run receipt as `outcome`).
EXIT_UNUSABLE_EMOTION_LABELS = 8
EXIT_INIT_STYLE_ADAPTER = 9  # T3: --init_style_adapter does not load, verify or match the loaded checkpoint

OK = "ok"
MALFORMED = "malformed"
UNKNOWN_CATEGORY = "unknown_category"
OUT_OF_RANGE = "out_of_range"
LEVEL_FOR_NONE = "level_for_none"
BAD_EVENTS = "bad_events"
EMOTION_STATUSES: Tuple[str, ...] = (OK, MALFORMED, UNKNOWN_CATEGORY, OUT_OF_RANGE, LEVEL_FOR_NONE, BAD_EVENTS)

_SHA256_RE = re.compile(r"[0-9a-f]{64}")


def _is_int(x: Any) -> bool:
    return isinstance(x, numbers.Integral) and not isinstance(x, bool)


def _is_real(x: Any) -> bool:
    return isinstance(x, numbers.Real) and not isinstance(x, bool)


# --------------------------------------------------------------------------- codes


def emotion_code(category: str, level: int) -> int:
    """Code of a cell; ("none", anything) is NONE_CODE."""
    if category == NONE:
        return NONE_CODE
    if not isinstance(category, str) or category not in CATEGORIES:
        raise ValueError("unknown emotion category")
    if not _is_int(level) or level not in LEVELS:
        raise ValueError("emotion level must be one of %s" % (LEVELS,))
    return CATEGORIES.index(category) * len(LEVELS) + (int(level) - 1)


def code_cell(code: int) -> Tuple[str, int]:
    """(category, level) of a code; NONE_CODE is ("none", 0)."""
    if not _is_int(code):
        raise ValueError("emotion code must be an integer")
    code = int(code)
    if code == NONE_CODE:
        return NONE, 0
    if not 0 <= code < N_CODES:
        raise ValueError("emotion code %d outside %d..%d" % (code, NONE_CODE, N_CODES - 1))
    return CATEGORIES[code // len(LEVELS)], LEVELS[code % len(LEVELS)]


def cell_key(category: str, level: int) -> str:
    return NONE if category == NONE else "%s:%d" % (category, level)


def code_key(code: int) -> str:
    return cell_key(*code_cell(code))


CELL_KEYS: Tuple[str, ...] = tuple(cell_key(c, lv) for c in CATEGORIES for lv in LEVELS)  # in code order
COUNT_KEYS: Tuple[str, ...] = (NONE,) + CELL_KEYS


def key_code(key: str) -> int:
    """Inverse of code_key ("none" -> -1, "joy:1" -> 0, ...)."""
    if key == NONE:
        return NONE_CODE
    if not isinstance(key, str) or key not in CELL_KEYS:
        raise ValueError("unknown emotion cell key")
    return CELL_KEYS.index(key)


def emotion_cell(emotion: Any) -> Tuple[str, int]:
    """(category, level) of an emotion given as a code (-1..14), None (none), a (category, level) pair or a training
    label dict; none is ("none", 0).  Raises ValueError for anything else."""
    if emotion is None:
        return NONE, 0
    if _is_int(emotion):
        return code_cell(int(emotion))
    if isinstance(emotion, (tuple, list)) and len(emotion) == 2:
        category, level = emotion
        if category == NONE:
            return NONE, 0
        return code_cell(emotion_code(category, level))
    if isinstance(emotion, dict):
        code, status, detail = coerce_emotion(emotion)
        if status != OK:
            raise ValueError("emotion label %s (%s)" % (status, detail))
        return code_cell(code)
    raise ValueError("emotion must be a code, None, a (category, level) pair or a label dict")


# --------------------------------------------------------------------------- training labels


def coerce_emotion(raw: Any) -> Tuple[int, str, str]:
    """Check one `emotion` value.  Returns (code, status, detail); code is NONE_CODE unless status is OK.  detail is a
    short tag for logs and never contains the raw content."""
    if raw is None:
        return NONE_CODE, OK, ""
    if not isinstance(raw, dict):
        return NONE_CODE, MALFORMED, "type_" + type(raw).__name__
    if "category" not in raw or not set(raw) <= {"category", "level"}:
        return NONE_CODE, MALFORMED, "dict_keys"
    category = raw["category"]
    if not isinstance(category, str):
        return NONE_CODE, MALFORMED, "category_type"
    if category == NONE:
        if "level" in raw:
            return NONE_CODE, LEVEL_FOR_NONE, "level_given"
        return NONE_CODE, OK, ""
    if category not in CATEGORIES:
        return NONE_CODE, UNKNOWN_CATEGORY, "category"
    if "level" not in raw:
        return NONE_CODE, MALFORMED, "level_missing"
    level = raw["level"]
    if not _is_int(level):
        return NONE_CODE, MALFORMED, "level_type"
    if level not in LEVELS:
        return NONE_CODE, OUT_OF_RANGE, "level"
    return emotion_code(category, int(level)), OK, ""


def parse_train_emotion(item: Any) -> Tuple[int, str, str]:
    """The emotion of one training line: its label (coerce_emotion) and, when the label is usable, its event markers
    (structure and pairing with the label).  Returns (code_used, status, detail); unusable lines get NONE_CODE."""
    if not isinstance(item, dict):
        return NONE_CODE, MALFORMED, "line_type"
    code, status, detail = coerce_emotion(item.get("emotion"))
    if status != OK:
        return NONE_CODE, status, detail
    text = item.get("text")
    if isinstance(text, str):
        try:
            content, events = parse_event_markers(sanitize_student_text(text))
            validate_events(events, code, len(content))
        except EventError as exc:
            return NONE_CODE, BAD_EVENTS, exc.code
    return code, OK, ""


def parse_train_emotions(data_list: Sequence[Any], max_logged: int = 20) -> Tuple[List[int], List[str]]:
    """Check every training line once.  Unusable lines get NONE_CODE and are logged (line index and status only,
    never text); the first `max_logged` individually, then one summary.  All indices go to the run receipt."""
    codes: List[int] = []
    statuses: List[str] = []
    n_bad = 0
    for index, item in enumerate(data_list):
        code, status, detail = parse_train_emotion(item)
        codes.append(code)
        statuses.append(status)
        if status != OK:
            n_bad += 1
            if n_bad <= max_logged:
                LOG.warning(
                    "[G7-EMO][R3.P2] emotion %s (%s) at line index %d: unusable label (a plain none line if allowed)",
                    status,
                    detail,
                    index,
                )
    if n_bad:
        LOG.warning(
            "[G7-EMO][R3.P2] %d of %d training lines have unusable emotion labels %s; all line indices are in the run receipt",
            n_bad,
            len(statuses),
            json.dumps(emotion_unusable_summary(statuses), sort_keys=True),
        )
    return codes, statuses


def emotion_unusable_summary(statuses: Sequence[str]) -> Dict[str, int]:
    """Counts of unusable emotion labels by status (empty when every line is usable)."""
    return {k: v for k, v in sorted(Counter(statuses).items()) if k != OK}


# --------------------------------------------------------------------------- event markers


class EventError(ValueError):
    """An invalid event list or marked text.  .code is a short enum-like tag (no content), safe to log."""

    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


_MARKER_RE = re.compile("|".join(re.escape(m) for m in sorted(EVENT_MARKERS.values(), key=len, reverse=True)))
_MARKER_KEY = {marker: key for key, marker in EVENT_MARKERS.items()}


def event_key(event: Dict[str, Any]) -> str:
    """"laugh:<level>" for a laugh, else the event type."""
    return "laugh:%d" % event["level"] if event["type"] == "laugh" else event["type"]


def _event_from_key(key: str, at: int) -> Dict[str, Any]:
    if key.startswith("laugh:"):
        return {"type": "laugh", "level": int(key.split(":")[1]), "at": at}
    return {"type": key, "at": at}


def escape_content_brackets(text: str) -> str:
    """Every ASCII [ and ] of the content becomes full-width (U+FF3B, U+FF3D).  Length-preserving and idempotent, so
    offsets into the content are offsets into the escaped content."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    return text.replace("[", "［").replace("]", "］")


def sanitize_student_text(text: str) -> str:
    """A training text with its recognised event markers kept and every other ASCII square bracket made full-width
    (EMOTION-PLAN 7.1 row 13).  Identity on a text without stray brackets."""
    out, pos = [], 0
    for m in _MARKER_RE.finditer(text):
        out.append(escape_content_brackets(text[pos : m.start()]))
        out.append(m.group(0))
        pos = m.end()
    out.append(escape_content_brackets(text[pos:]))
    return "".join(out)


def strip_event_markers(text: str) -> str:
    """The text without its event markers (everything else unchanged)."""
    return _MARKER_RE.sub("", text)


def student_training_text(text: str, status: str = OK) -> str:
    """What dataset.py tokenises with --emotion_adapter: sanitize_student_text(text), and for an unusable line (trained
    as a plain none line) without its markers."""
    clean = sanitize_student_text(text)
    return clean if status == OK else strip_event_markers(clean)


def _canonical_event(event: Any, text_length: Optional[int]) -> Dict[str, Any]:
    if not isinstance(event, dict) or "type" not in event or "at" not in event or not set(event) <= {"type", "level", "at"}:
        raise EventError("event_keys")
    kind = event["type"]
    if not isinstance(kind, str) or kind not in EVENT_TYPES:
        raise EventError("event_type")
    at = event["at"]
    if not _is_int(at):
        raise EventError("event_at_type")
    if at < 0 or (text_length is not None and at > text_length):
        raise EventError("event_at_range")
    if kind == "laugh":
        level = event.get("level")
        if not _is_int(level) or level not in LEVELS:
            raise EventError("laugh_level")
        return {"type": kind, "level": int(level), "at": int(at)}
    if "level" in event:
        raise EventError("level_for_" + kind)
    return {"type": kind, "at": int(at)}


def _pairing_error(key: str, category: str, level: int) -> Optional[str]:
    if level in EVENT_PAIRS[key].get(category, ()):
        return None
    return "pairing_%s_with_%s" % (key.replace(":", "_"), cell_key(category, level).replace(":", "_"))


def validate_events(events: Any, emotion: Any, text_length: int) -> List[Dict[str, Any]]:
    """Check the events of one line whose emotion is `emotion` (see emotion_cell) and whose escaped content has
    text_length characters; returns canonical copies ({"type", "at"}, plus "level" for laugh) in the given order.

    An event is laugh (level 1-3), sob, gasp or shout; `at` is an insertion offset 0..text_length into the escaped
    content.  At most MAX_EVENTS_PER_LINE events per line and MAX_PER_TYPE of a type; shout only at 0 (it covers the
    whole line); every event must pair with the line's emotion (EVENT_PAIRS).  Raises EventError."""
    category, level = emotion_cell(emotion)
    if not isinstance(events, (list, tuple)):
        raise EventError("events_type")
    out = [_canonical_event(event, text_length) for event in events]
    if len(out) > MAX_EVENTS_PER_LINE:
        raise EventError("too_many_events")
    for kind, n in Counter(event["type"] for event in out).items():
        if n > MAX_PER_TYPE[kind]:
            raise EventError("too_many_" + kind)
    for event in out:
        if event["type"] == "shout" and event["at"] != 0:
            raise EventError("shout_not_at_line_start")
        error = _pairing_error(event_key(event), category, level)
        if error:
            raise EventError(error)
    return out


def insert_event_markers(text: str, events: Any, emotion: Any) -> str:
    """The student text: the escaped content with a marker at each event's offset (validate_events).  Events at the
    same offset keep their given order, except that a shout always opens the line."""
    content = escape_content_brackets(text)
    checked = validate_events(events, emotion, len(content))
    order = sorted(range(len(checked)), key=lambda i: (checked[i]["at"], checked[i]["type"] != "shout", i))
    out, pos = [], 0
    for i in order:
        event = checked[i]
        out.append(content[pos : event["at"]])
        out.append(EVENT_MARKERS[event_key(event)])
        pos = event["at"]
    out.append(content[pos:])
    return "".join(out)


def paired_events(events: Any, emotion: Any) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Split requested events into canonical copies of those that pair with the emotion actually used (after any
    downgrade by resolve_emotion) and the reason codes of the dropped ones (logged; enums only).  Positions and
    per-line counts are left to insert_event_markers."""
    category, level = emotion_cell(emotion)
    if not isinstance(events, (list, tuple)):
        LOG.warning("[G7-EMO] events dropped: events_type")
        return [], ["events_type"]
    kept: List[Dict[str, Any]] = []
    dropped: List[str] = []
    for event in events:
        try:
            canonical = _canonical_event(event, None)
        except EventError as exc:
            dropped.append(exc.code)
            continue
        error = _pairing_error(event_key(canonical), category, level)
        if error:
            dropped.append(error)
        else:
            kept.append(canonical)
    for reason in dropped:
        LOG.warning("[G7-EMO] event dropped: %s", reason)
    return kept, dropped


def parse_event_markers(text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Inverse of insert_event_markers: (escaped content, events with offsets into it, in text order).  Structure only
    (use validate_events for counts and pairing).  Raises EventError on an ASCII bracket that is not part of a marker
    or on a shout marker that does not open the text."""
    if not isinstance(text, str):
        raise EventError("text_type")
    content: List[str] = []
    events: List[Dict[str, Any]] = []
    pos = length = 0
    for m in _MARKER_RE.finditer(text):
        segment = text[pos : m.start()]
        if "[" in segment or "]" in segment:
            raise EventError("stray_bracket")
        content.append(segment)
        length += len(segment)
        key = _MARKER_KEY[m.group(0)]
        if key == "shout" and m.start() != 0:
            raise EventError("shout_not_at_line_start")
        events.append(_event_from_key(key, length))
        pos = m.end()
    tail = text[pos:]
    if "[" in tail or "]" in tail:
        raise EventError("stray_bracket")
    content.append(tail)
    return "".join(content), events


# --------------------------------------------------------------------------- adapter


class EmotionAdapter(nn.Module):
    """emo(c): a 15 x d_model table, zero at init.  none (code -1) has no row: its output is an exact zero (masked,
    never a learned or near-zero row).  Computes in its own parameter dtype (fp32), also inside a bf16 autocast."""

    def __init__(self, d_model: int, n_codes: int = N_CODES):
        super().__init__()
        self.d_model = int(d_model)
        self.n_codes = int(n_codes)
        self.weight = nn.Parameter(torch.zeros(self.n_codes, self.d_model))  # zeros: no draw from any RNG

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        codes = torch.as_tensor(codes, dtype=torch.long).to(self.weight.device)
        if codes.numel() and (int(codes.min()) < NONE_CODE or int(codes.max()) >= self.n_codes):
            raise ValueError("emotion codes must lie in %d..%d" % (NONE_CODE, self.n_codes - 1))
        with torch.autocast(device_type=self.weight.device.type, enabled=False):
            rows = F.embedding(codes.clamp_min(0), self.weight)
            zero = torch.zeros((), dtype=rows.dtype, device=rows.device)
            return torch.where((codes >= 0).unsqueeze(-1), rows, zero)


def build_emotion_adapter(d_model: int) -> EmotionAdapter:
    """The zero-initialised adapter.  It draws nothing from the RNG; the fork is a guard so the data order of the G6
    script stays identical to the official one whatever the constructor does."""
    with torch.random.fork_rng(devices=[]):
        return EmotionAdapter(d_model)


def add_emotion_offset(slot: torch.Tensor, emotion_embedding: torch.Tensor, codes: torch.Tensor) -> torch.Tensor:
    """slot + emo(c) on the emotion rows; none rows (code -1) are returned untouched, bit for bit (torch.where)."""
    rows = (codes.to(slot.device) >= 0).unsqueeze(-1)
    return torch.where(rows, slot + emotion_embedding.to(device=slot.device, dtype=slot.dtype), slot)


def code_levels(codes: torch.Tensor) -> torch.Tensor:
    """Level per code (0 for none)."""
    return torch.where(codes >= 0, codes.clamp_min(0) % len(LEVELS) + 1, torch.zeros_like(codes))


def emotion_norm_penalty(
    style_embedding: torch.Tensor, emotion_embedding: torch.Tensor, speaker_embedding: torch.Tensor, codes: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Squared hinge on ||style(s) + emo(c)|| above rho_level * ||spk|| for the emotion rows, mean over the batch.

    none rows add an exact 0: their bound (rho 0.5 on ||style(s)||) is the style adapter's own penalty.  Returns
    (penalty, over_bound, norm_ratio) like style_norm_penalty; only the adapters receive its gradient (spk is
    detached).  norm_ratio is ||style + emo|| / ||spk|| for every row (the style ratio for none rows), detached."""
    codes = codes.to(style_embedding.device)
    rows = codes >= 0
    rho_table = torch.tensor([RHO_NONE] + [RHO_BY_LEVEL[lv] for lv in LEVELS], dtype=torch.float32, device=codes.device)
    rho = rho_table[code_levels(codes)]
    norm = torch.linalg.vector_norm(style_embedding.float() + emotion_embedding.float(), dim=-1)
    spk_norm = torch.linalg.vector_norm(speaker_embedding.detach().float(), dim=-1)
    excess = torch.where(rows, torch.relu(norm - rho * spk_norm), torch.zeros_like(norm))
    penalty = excess.pow(2).mean()
    norm_ratio = norm.detach() / spk_norm.clamp_min(torch.finfo(torch.float32).tiny)
    return penalty, excess.detach() > 0, norm_ratio


# --------------------------------------------------------------------------- T3: continue the first student


class InitRowSpeakerEncoder(nn.Module):
    """T3 stand-in for the speaker encoder: the init checkpoint's row 3000 for every reference.

    The first student is a custom_voice checkpoint, and qwen_tts builds a speaker encoder only for tts_model_type
    "base" (speaker_encoder is None otherwise; the official save also drops its weights).  Its row 3000 is the speaker
    embedding the official save wrote (the first batch's embedding of the master, which is the ref_audio of every G6
    line), so it is the speaker the first student trained with, as saved.  The row is a non-persistent buffer: nothing
    of it reaches a saved state dict, and .to(dtype) casts it like the encoder it replaces."""

    def __init__(self, row: torch.Tensor):
        super().__init__()
        self.register_buffer("row", row.detach().clone().reshape(-1), persistent=False)

    def forward(self, mels: torch.Tensor) -> torch.Tensor:
        return self.row.unsqueeze(0).expand(mels.shape[0], -1).clone()


def load_init_style_adapter(
    directory: str, init_model_path: str, *, pin_origin: bool, alignment: str
) -> Tuple[nn.Module, Dict[str, Any], Dict[str, Any]]:
    """T3: the first student's style adapter from `directory`, verified against that directory's checkpoint and
    against --init_model_path (the model the run continues).  Its construction runs under a forked RNG (StyleAdapter
    draws its initial weights before they are replaced), so the data order is unchanged.  Returns (adapter, sidecar,
    lineage); raises ValueError (or OSError for unreadable files)."""
    with torch.random.fork_rng(devices=[]):
        adapter, sidecar = load_style_adapter(directory)
    verify_checkpoint(directory, sidecar)
    if os.path.abspath(directory) != os.path.abspath(init_model_path):
        verify_checkpoint(init_model_path, sidecar)
    if bool(sidecar.get("pin_origin")) != bool(pin_origin):
        raise ValueError("the init style adapter has pin_origin %r; the run asks for %r" % (sidecar.get("pin_origin"), pin_origin))
    if int(sidecar.get("hidden_dim", -1)) != HIDDEN_DIM:
        raise ValueError("the init style adapter has hidden_dim %r, expected %d" % (sidecar.get("hidden_dim"), HIDDEN_DIM))
    if sidecar.get("alignment") != alignment:
        raise ValueError("the init style adapter was trained with alignment %r; the run uses %r" % (sidecar.get("alignment"), alignment))
    lineage = {
        "style_adapter_dir": os.path.abspath(directory),
        "style_adapter_sha256": sidecar.get("weights_sha256"),
        "checkpoint": dict(sidecar.get("checkpoint") or {}),
        "speaker_row_sha256": dict((sidecar.get("speaker_row") or {}).get("sha256") or {}),
        "alignment": sidecar.get("alignment"),
        "g6_code_commit": sidecar.get("g6_code_commit"),
    }
    return adapter, sidecar, lineage


# --------------------------------------------------------------------------- corpus summary


def _median_vector(rows: Sequence[Sequence[float]]) -> List[float]:
    """Per-axis median (statistics.median: the mean of the middle two for an even count)."""
    return [float(statistics.median(column)) for column in zip(*rows)]


def emotion_corpus_summary(
    data_list: Sequence[Any], codes: Sequence[int], statuses: Sequence[str], style_values: Sequence[Sequence[float]]
) -> Dict[str, Any]:
    """Per-cell line counts and carriers, event counts of the texts as trained, and the lines whose content brackets
    were escaped (indices only).  The carrier of a cell is the per-axis median of the style values its lines train
    with (the carrier labels, EMOTION-PLAN 1.4; origin for style-fallback lines); None for a cell without lines."""
    lines_by_cell = {key: 0 for key in COUNT_KEYS}
    cell_styles: Dict[str, List[Sequence[float]]] = {key: [] for key in CELL_KEYS}
    events = {key: 0 for key in EVENT_KEYS}
    lines_with_events = 0
    escaped: List[int] = []
    for index, (item, code, status) in enumerate(zip(data_list, codes, statuses)):
        key = code_key(code)
        lines_by_cell[key] += 1
        if code != NONE_CODE:
            cell_styles[key].append(style_values[index])
        text = item.get("text") if isinstance(item, dict) else None
        if not isinstance(text, str):
            continue
        if sanitize_student_text(text) != text:
            escaped.append(index)
        if status == OK:
            _, line_events = parse_event_markers(sanitize_student_text(text))
            for event in line_events:
                events[event_key(event)] += 1
            lines_with_events += bool(line_events)
    return {
        "lines_by_cell": lines_by_cell,
        "carrier": {key: (_median_vector(rows) if rows else None) for key, rows in cell_styles.items()},
        "events": events,
        "lines_with_events": lines_with_events,
        "escaped_bracket_line_index": escaped,
    }


def rho_table() -> Dict[str, float]:
    return {NONE: RHO_NONE, **{str(lv): RHO_BY_LEVEL[lv] for lv in LEVELS}}


# --------------------------------------------------------------------------- run receipt


class EmotionRunReceipt(StyleRunReceipt):
    """The G6 run receipt plus an `emotion` section (labels, per-cell counts and carriers, events, T3 lineage) and
    per-epoch emotion statistics.  sft_12hz.py builds it from the G6 receipt with extend()."""

    @classmethod
    def extend(
        cls, receipt: StyleRunReceipt, codes: Sequence[int], statuses: Sequence[str], *, corpus: Dict[str, Any],
        penalty_coef: float = 1.0, freeze_style_adapter: bool = False,
    ) -> "EmotionRunReceipt":
        new = cls.__new__(cls)
        new.__dict__.update(receipt.__dict__)
        new.emotion_codes = [int(c) for c in codes]
        new.emotion_statuses = list(statuses)
        new.emotion_corpus = corpus
        new.emotion_penalty_coef = float(penalty_coef)
        new.freeze_style_adapter = bool(freeze_style_adapter)
        new.emotion_init = None  # T3 lineage (load_init_style_adapter), set by sft_12hz.py
        new.speaker_embedding_source = "speaker_encoder"
        return new

    def start_epoch(self, epoch: int) -> None:
        super().start_epoch(epoch)
        self.epochs[-1]["emotion"] = {
            "samples_by_cell": {key: 0 for key in COUNT_KEYS},
            "norm_samples": 0,
            "norm_over_bound_samples": 0,
            "penalty_sum": 0.0,
            "penalty_max": 0.0,
            "norm_ratio_max_by_level": {str(lv): 0.0 for lv in LEVELS},
        }

    def record_emotion_batch(
        self, codes: torch.Tensor, over_bound: torch.Tensor, norm_ratio: torch.Tensor, penalty: torch.Tensor
    ) -> None:
        e = self.epochs[-1]["emotion"]
        codes = codes.detach().to("cpu").reshape(-1)
        for code in codes.tolist():
            e["samples_by_cell"][code_key(int(code))] += 1
        rows = codes >= 0
        e["norm_samples"] += int(rows.sum().item())
        e["norm_over_bound_samples"] += int((over_bound.detach().to("cpu").reshape(-1) & rows).sum().item())
        value = float(penalty.detach().item())
        e["penalty_sum"] += value
        e["penalty_max"] = max(e["penalty_max"], value)
        levels = code_levels(codes)
        ratio = norm_ratio.detach().to("cpu").reshape(-1)
        for lv in LEVELS:
            selected = levels == lv
            if bool(selected.any()):
                key = str(lv)
                e["norm_ratio_max_by_level"][key] = max(e["norm_ratio_max_by_level"][key], float(ratio[selected].max().item()))

    @staticmethod
    def _summary(e: Dict[str, Any]) -> Dict[str, Any]:
        out = StyleRunReceipt._summary(e)
        if "emotion" in e:
            em = dict(e["emotion"])
            em["samples_by_cell"] = dict(em["samples_by_cell"])
            em["norm_ratio_max_by_level"] = dict(em["norm_ratio_max_by_level"])
            em["norm_over_bound_frac"] = em["norm_over_bound_samples"] / em["norm_samples"] if em["norm_samples"] else 0.0
            em["penalty_mean"] = em["penalty_sum"] / e["batches"] if e["batches"] else 0.0
            out["emotion"] = em
        return out

    def progress_line(self) -> str:
        line = super().progress_line()
        if not self.epochs:
            return line
        em = self._summary(self.epochs[-1])["emotion"]
        return line + " | emotion penalty mean %.4g max %.4g | emotion rows over level bound %d/%d" % (
            em["penalty_mean"], em["penalty_max"], em["norm_over_bound_samples"], em["norm_samples"]
        )

    def to_dict(self) -> Dict[str, Any]:
        out = super().to_dict()
        counts = Counter(self.emotion_statuses)
        out["emotion"] = {
            "schema": EMOTION_RECEIPT_SCHEMA,
            "status": "DRAFT_lock_1.4.0_not_approved",
            "categories": list(CATEGORIES),
            "levels": list(LEVELS),
            "none_code": NONE_CODE,
            "code_layout": CODE_LAYOUT,
            "norm_bound_ratio_by_level": rho_table(),
            "penalty_coef": self.emotion_penalty_coef,
            "lines_by_status": {s: counts.get(s, 0) for s in EMOTION_STATUSES},
            "unusable_line_index": {
                s: [i for i, st in enumerate(self.emotion_statuses) if st == s] for s in EMOTION_STATUSES if s != OK
            },
            "lines_by_cell": dict(self.emotion_corpus["lines_by_cell"]),
            "carrier": dict(self.emotion_corpus["carrier"]),
            "events": dict(self.emotion_corpus["events"]),
            "lines_with_events": self.emotion_corpus["lines_with_events"],
            "escaped_bracket_line_index": list(self.emotion_corpus["escaped_bracket_line_index"]),
            "freeze_style_adapter": self.freeze_style_adapter,
            "speaker_embedding_source": self.speaker_embedding_source,
            "init": self.emotion_init,
            "whitelist": [],  # never set by training: acceptance (draft 11.10) fills the sidecar with set_whitelist()
        }
        return out


# --------------------------------------------------------------------------- sidecar v3


def _layout() -> Dict[str, Any]:
    return {
        "categories": list(CATEGORIES),
        "levels": list(LEVELS),
        "none_code": NONE_CODE,
        "n_codes": N_CODES,
        "code_layout": CODE_LAYOUT,
        "cells": {key: code for code, key in enumerate(CELL_KEYS)},
        "event_markers": dict(EVENT_MARKERS),
    }


def emo_source_sha256(directory: Optional[str] = None) -> Dict[str, str]:
    """sha256 of the files that implement the emotion channel, as run."""
    directory = directory or os.path.dirname(os.path.abspath(__file__))
    out = {}
    for name in EMO_SOURCES:
        path = os.path.join(directory, name)
        if os.path.isfile(path):
            out[name] = sha256_file(path)
    return out


def save_emotion_adapter(
    adapter: EmotionAdapter,
    out_dir: str,
    *,
    checkpoint: Dict[str, Any],
    speaker_row: torch.Tensor,
    style_sidecar: Dict[str, Any],
    corpus: Dict[str, Any],
    init: Optional[Dict[str, Any]] = None,
    code_commit: str = "uncommitted",
    run: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Write emotion_adapter.safetensors and its v3 sidecar into out_dir (next to the style adapter); returns the sidecar.

    checkpoint and speaker_row bind it to the model saved in out_dir exactly like the style sidecar; style_sidecar is
    the style adapter saved with it (the one it was trained with).  corpus is emotion_corpus_summary().  The whitelist
    starts empty: acceptance fills it later with set_whitelist()."""
    from safetensors.torch import save_file

    os.makedirs(out_dir, exist_ok=True)
    weights_path = os.path.join(out_dir, EMOTION_WEIGHTS)
    state = {k: v.detach().to("cpu").contiguous() for k, v in adapter.state_dict().items()}
    save_file(state, weights_path, metadata={"schema": EMOTION_SIDECAR_SCHEMA})
    sidecar = {
        "schema": EMOTION_SIDECAR_SCHEMA,
        "status": "DRAFT_lock_1.4.0_not_approved",
        "weights_file": EMOTION_WEIGHTS,
        "weights_sha256": sha256_file(weights_path),
        "weights_dtype": str(adapter.weight.dtype).replace("torch.", ""),
        "d_model": adapter.d_model,
        "zero_init": True,
        **_layout(),
        "norm_bound_ratio_by_level": rho_table(),
        "norm_bound": "||style(s) + emo(c, i)|| <= rho_i * ||spk||; none rows: the style adapter's own bound",
        "carrier_clamp": CARRIER_CLAMP,
        "carrier_breath_close_max": CARRIER_BREATH_CLOSE_MAX,
        "sources": list(SOURCES),
        "whitelist_min_lines": WHITELIST_MIN_LINES,
        "whitelist": [],
        "whitelist_evidence_sha256": None,
        "training_counts": dict(corpus["lines_by_cell"]),
        "carrier": dict(corpus["carrier"]),
        "events": dict(corpus["events"]),
        "speaker_row": {
            "index": SPEAKER_ROW,
            "slot": SPEAKER_SLOT,
            "saved_dtype": str(speaker_row.dtype).replace("torch.", ""),
            "sha256": row_sha256_by_dtype(speaker_row),
        },
        "checkpoint": dict(checkpoint),
        "style_adapter": {
            "weights_file": style_sidecar.get("weights_file"),
            "weights_sha256": style_sidecar.get("weights_sha256"),
            "schema": style_sidecar.get("schema"),
        },
        "init": init,
        "g7_emo_code_commit": code_commit,
        "g7_emo_source_sha256": emo_source_sha256(),
        "run": dict(run or {}),
    }
    write_emotion_sidecar(os.path.join(out_dir, EMOTION_SIDECAR), sidecar)
    return sidecar


def write_emotion_sidecar(path: str, sidecar: Dict[str, Any]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(sidecar, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


def _sidecar_path(path: str) -> str:
    return path if str(path).endswith(".json") else os.path.join(path, EMOTION_SIDECAR)


def _check_carrier(value: Any) -> bool:
    lo, hi = TRAIN_LABEL_RANGE
    return (
        isinstance(value, list)
        and len(value) == STYLE_DIM
        and all(_is_real(v) and math.isfinite(v) and lo <= v <= hi for v in value)
    )


def check_emotion_sidecar(sidecar: Dict[str, Any]) -> None:
    """Raise ValueError unless the sidecar has this code's schema, code layout and markers, a valid bound table,
    counts and carriers, and a whitelist whose every cell has >= WHITELIST_MIN_LINES lines and a carrier (a non-empty
    whitelist also needs its evidence sha256)."""
    if sidecar.get("schema") != EMOTION_SIDECAR_SCHEMA:
        raise ValueError("unknown emotion adapter schema %r" % (sidecar.get("schema"),))
    for name, expected in _layout().items():
        if sidecar.get(name) != expected:
            raise ValueError("emotion adapter %s %r != %r" % (name, sidecar.get(name), expected))
    rho = sidecar.get("norm_bound_ratio_by_level")
    if not isinstance(rho, dict) or set(rho) != set(rho_table()) or not all(
        _is_real(v) and math.isfinite(v) and v > 0 for v in rho.values()
    ):
        raise ValueError("emotion adapter norm_bound_ratio_by_level %r is not a bound per level" % (rho,))
    counts = sidecar.get("training_counts")
    if not isinstance(counts, dict) or set(counts) != set(COUNT_KEYS) or not all(_is_int(v) and v >= 0 for v in counts.values()):
        raise ValueError("emotion adapter training_counts must count every cell and none")
    carrier = sidecar.get("carrier")
    if not isinstance(carrier, dict) or set(carrier) != set(CELL_KEYS) or not all(
        v is None or _check_carrier(v) for v in carrier.values()
    ):
        raise ValueError("emotion adapter carrier must give every cell None or 4 finite numbers in [-1, 1]")
    if sidecar.get("whitelist_min_lines") != WHITELIST_MIN_LINES:
        raise ValueError("emotion adapter whitelist_min_lines %r != %d" % (sidecar.get("whitelist_min_lines"), WHITELIST_MIN_LINES))
    whitelist = sidecar.get("whitelist")
    if not isinstance(whitelist, list) or len(set(map(str, whitelist))) != len(whitelist):
        raise ValueError("emotion adapter whitelist must be a list of distinct cells")
    for key in whitelist:
        if key not in CELL_KEYS:
            raise ValueError("emotion adapter whitelist has an unknown cell")
        if counts[key] < WHITELIST_MIN_LINES:
            raise ValueError("whitelisted cell %s has %d training lines (< %d)" % (key, counts[key], WHITELIST_MIN_LINES))
        if carrier[key] is None:
            raise ValueError("whitelisted cell %s has no carrier" % key)
    evidence = sidecar.get("whitelist_evidence_sha256")
    if whitelist and not (isinstance(evidence, str) and _SHA256_RE.fullmatch(evidence)):
        raise ValueError("a non-empty whitelist needs whitelist_evidence_sha256 (the acceptance report's sha256)")


def load_emotion_adapter(path: str, map_location: Any = "cpu") -> Tuple[EmotionAdapter, Dict[str, Any]]:
    """Load the emotion adapter from its directory (or sidecar path).  Refuses another schema, code layout, marker
    set, an invalid bound table, counts, carriers or whitelist, a weights file outside the directory or not matching
    the recorded sha256, and weights of another shape or dtype.  Use verify_checkpoint() and
    verify_emotion_binding() for the model weights and the style adapter it belongs to."""
    from safetensors.torch import load_file

    sidecar_path = _sidecar_path(path)
    with open(sidecar_path, "r", encoding="utf-8") as f:
        sidecar = json.load(f)
    check_emotion_sidecar(sidecar)
    name = sidecar.get("weights_file")
    if not _plain_file_name(name):
        raise ValueError("invalid weights_file %r" % (name,))
    weights_path = os.path.join(os.path.dirname(os.path.abspath(sidecar_path)), name)
    digest = sha256_file(weights_path)
    if digest != sidecar.get("weights_sha256"):
        raise ValueError("emotion adapter weights sha256 %s != sidecar %s" % (digest, sidecar.get("weights_sha256")))
    state = load_file(weights_path)
    d_model = sidecar.get("d_model")
    weight = state.get("weight")
    if set(state) != {"weight"} or not _is_int(d_model) or tuple(weight.shape) != (N_CODES, d_model):
        raise ValueError("emotion adapter weights must be one %d x d_model table" % N_CODES)
    if weight.dtype != torch.float32:
        raise ValueError("emotion adapter weights are %s, expected float32" % (weight.dtype,))
    adapter = EmotionAdapter(int(d_model))
    adapter.load_state_dict(state, strict=True)
    adapter.to(map_location)
    adapter.eval()
    return adapter, sidecar


def set_whitelist(path: str, cells: Sequence[Any], evidence_sha256: str) -> Dict[str, Any]:
    """Acceptance (draft 11.10) only: rewrite the sidecar's whitelist to `cells` ("joy:1" keys or (category, level)
    pairs) with the sha256 of the acceptance evidence.  Each cell needs >= WHITELIST_MIN_LINES training lines and a
    carrier.  The weights and every other field stay as they are.  Returns the new sidecar."""
    sidecar_path = _sidecar_path(path)
    with open(sidecar_path, "r", encoding="utf-8") as f:
        sidecar = json.load(f)
    check_emotion_sidecar(sidecar)
    keys = []
    for cell in cells:
        if isinstance(cell, (tuple, list)) and len(cell) == 2:
            category, level = cell
            if category == NONE:
                raise ValueError("none is not a whitelist cell")
            cell = cell_key(*code_cell(emotion_code(category, level)))
        if cell not in CELL_KEYS:
            raise ValueError("unknown emotion cell in the whitelist")
        keys.append(cell)
    if len(set(keys)) != len(keys):
        raise ValueError("the whitelist lists a cell twice")
    if not (isinstance(evidence_sha256, str) and _SHA256_RE.fullmatch(evidence_sha256)):
        raise ValueError("evidence_sha256 must be 64 lowercase hex digits")
    sidecar["whitelist"] = sorted(keys, key=key_code)
    sidecar["whitelist_evidence_sha256"] = evidence_sha256
    check_emotion_sidecar(sidecar)  # counts and carriers of the new cells
    write_emotion_sidecar(sidecar_path, sidecar)
    return sidecar


def verify_emotion_binding(emotion_sidecar: Dict[str, Any], style_sidecar: Dict[str, Any]) -> None:
    """Raise ValueError unless both sidecars bind the same checkpoint (model file and sha256, FP32 copy, row-3000
    hashes) and the emotion adapter was saved with this style adapter (weights sha256)."""
    ec = emotion_sidecar.get("checkpoint") or {}
    sc = style_sidecar.get("checkpoint") or {}
    if not ec.get("model_sha256") or (ec.get("model_file"), ec.get("model_sha256")) != (sc.get("model_file"), sc.get("model_sha256")):
        raise ValueError("the emotion and style adapters are bound to different checkpoints")
    if ec.get("model_fp32_sha256") != sc.get("model_fp32_sha256"):
        raise ValueError("the emotion and style adapters record different FP32 checkpoints")
    erow = (emotion_sidecar.get("speaker_row") or {}).get("sha256")
    if not erow or erow != (style_sidecar.get("speaker_row") or {}).get("sha256"):
        raise ValueError("the emotion and style adapters record different row-%d hashes" % SPEAKER_ROW)
    if (emotion_sidecar.get("style_adapter") or {}).get("weights_sha256") != style_sidecar.get("weights_sha256"):
        raise ValueError("the emotion adapter was saved with another style adapter")
    if (emotion_sidecar.get("style_adapter") or {}).get("schema") != SIDECAR_SCHEMA:
        raise ValueError("the emotion adapter records a style adapter of another schema")


def whitelist_codes(sidecar: Dict[str, Any]) -> List[int]:
    return [key_code(key) for key in sidecar.get("whitelist") or []]


def carrier_of(sidecar: Dict[str, Any], code: int) -> Tuple[float, ...]:
    value = (sidecar.get("carrier") or {}).get(code_key(code))
    if value is None or not _check_carrier(value):
        raise ValueError("cell %s has no valid carrier" % code_key(code))
    return tuple(float(v) for v in value)
