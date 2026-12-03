# coding=utf-8
# Galatea G7-EMO (DRAFT, pending the user's and Root's review of lock 1.5.0): inference with the emotion checkpoint
# (EMOTION-PLAN.zh-CN.md 1.3 and 1.5; draft STYLE-SPACE 11.5). A module of its own, so the gentle student's inference
# path (style_infer.py) and its recorded source hash stay exactly as they are.
"""Use the emotion checkpoint (T3) with its style adapter and emotion adapter.

Deployment (user 2026-11-26, decision 6): two checkpoints.  The gentle student stays bit-identical and takes every
line with emotion none and no event (style_infer.py), and every Japanese line; the emotion checkpoint takes the
others (uses_emotion_checkpoint).  For one utterance its row 3000 becomes row3000 + style(s') + emo(c) and is
restored exactly afterwards, where

- c comes from resolve_emotion(request, sidecar): only a discrete request whose source is EXPLICIT_USER_REQUEST,
  PERFORMANCE or SELF_AFFECT, and only whitelisted cells; a cell outside the whitelist falls to the highest
  whitelisted level of its category below the requested one, else to none; every downgrade is logged (numbers and
  enums only) and returned in the info dict;
- s' is s clipped to the target box and, when c != none, each axis clamped to the cell's carrier +- 0.2 with
  breath_close <= 0 (EMOTION-PLAN 1.5 item 2);
- with c = none the row is exactly the G6 4-D row (style_infer.styled_speaker_row), bit for bit.

Both sidecars must bind the same checkpoint, and row 3000 is checked against the hash recorded for the dtype the model
was loaded in.  The swap edits the model in place: one utterance at a time per model, and generate_fn must return
finished outputs.

    style_adapter, style_sidecar = load_style_adapter(ckpt_dir, map_location="cuda:0")
    emotion_adapter, emotion_sidecar = load_emotion_adapter(ckpt_dir, map_location="cuda:0")
    verify_checkpoint(ckpt_dir, style_sidecar)
    verify_emotion_binding(emotion_sidecar, style_sidecar)
    tts = Qwen3TTSModel.from_pretrained(ckpt_dir, device_map="cuda:0", dtype=torch.bfloat16)
    code, info = resolve_emotion({"category": "joy", "level": 2, "source": "PERFORMANCE"}, emotion_sidecar)
    events, dropped = paired_events([{"type": "laugh", "level": 1, "at": 5}], code)
    if not uses_emotion_checkpoint(code, events, text=content):
        ...  # the gentle student (style_infer.py) with the plain content
    text = insert_event_markers(content, events, code)
    wavs, sr = generate_with_emotion(tts, style_adapter, emotion_adapter, s, code, tts.generate_custom_voice,
                                     text=text, speaker="speaker_test",
                                     style_sidecar=style_sidecar, emotion_sidecar=emotion_sidecar)

Not here (the brainstem's envelope, EMOTION-PLAN 1.5 and 1.6): rate limits, windows and quiet scenes, the read-out
head 1-E, and the SELF_AFFECT direction check against the affect core (its interface is pending Root).
"""
from __future__ import annotations

import contextlib
import inspect
import logging
import re
from typing import Any, Callable, Dict, Iterator, Sequence, Tuple

import torch

from emotion_adapter import (
    CARRIER_BREATH_CLOSE_MAX,
    CARRIER_CLAMP,
    CATEGORIES,
    LEVELS,
    NONE,
    NONE_CODE,
    SOURCES,
    EmotionAdapter,
    _is_int,
    carrier_of,
    code_cell,
    code_key,
    emotion_code,
    insert_event_markers,  # noqa: F401  (re-exported for callers)
    paired_events,  # noqa: F401  (re-exported for callers)
    verify_emotion_binding,
    whitelist_codes,
)
from style_adapter import COORDS, NORM_BOUND_RATIO, SPEAKER_ROW, StyleAdapter, clip_to_target_box
from style_infer import (
    _is_lazy,
    codec_embedding_of,
    resolve_style,
    styled_speaker_row,
    verify_speaker_row,
    warn_if_not_inference_alignment,
)

LOG = logging.getLogger("g6.style.emotion")
_BREATH_CLOSE = COORDS.index("breath_close")
_KANA = re.compile("[ぁ-ゖァ-ヺｦ-ｯｱ-ﾝ]")  # hiragana, katakana, half-width katakana
JA_LANGUAGE_NAMES = frozenset({"japanese", "ja", "jp", "jpn", "ja-jp", "ja_jp", "日本語", "にほんご", "日语", "日文", "日本语"})


def _refused(info: Dict[str, Any], status: str) -> Tuple[int, Dict[str, Any]]:
    info["status"] = status
    LOG.warning("[G7-EMO] emotion request %s: using none", status)
    return NONE_CODE, info


def resolve_emotion(request: Any, sidecar: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
    """The emotion code to synthesise with for a request {"category", "level", "source"} (other keys are ignored).

    Returns (code, info).  info["status"] is one of: no_request (request None), none_requested, ok, downgraded (a
    lower whitelisted level of the same category), not_whitelisted (no whitelisted level at or below the request:
    none), source_not_allowed, malformed, unknown_category, out_of_range (all none).  info["requested"] holds only
    validated enums and numbers (a raw value is never echoed), info["used"] the cell used.  Everything but no_request
    and none_requested is logged."""
    whitelist = set(whitelist_codes(sidecar))
    info: Dict[str, Any] = {
        "status": "no_request",
        "requested": {"category": None, "level": None, "source": None},
        "used": {"category": NONE, "level": 0},
        "code": NONE_CODE,
        "downgraded": False,
    }
    if request is None:
        return NONE_CODE, info
    if not isinstance(request, dict):
        return _refused(info, "malformed")
    category = request.get("category")
    if isinstance(category, str) and category == NONE:
        info["requested"]["category"] = NONE
        info["status"] = "none_requested"
        return NONE_CODE, info
    source = request.get("source")
    if not (isinstance(source, str) and source in SOURCES):
        return _refused(info, "source_not_allowed")
    info["requested"]["source"] = source
    if not isinstance(category, str):
        return _refused(info, "malformed")
    if category not in CATEGORIES:
        return _refused(info, "unknown_category")
    info["requested"]["category"] = category
    level = request.get("level")
    if not _is_int(level):
        return _refused(info, "malformed")
    if level not in LEVELS:
        return _refused(info, "out_of_range")
    level = int(level)
    info["requested"]["level"] = level
    for used in range(level, 0, -1):
        code = emotion_code(category, used)
        if code in whitelist:
            info.update(code=code, used={"category": category, "level": used}, downgraded=used != level,
                        status="ok" if used == level else "downgraded")
            if used != level:
                LOG.warning("[G7-EMO] emotion %s level %d is not whitelisted: using level %d", category, level, used)
            return code, info
    info.update(status="not_whitelisted", downgraded=True)
    LOG.warning("[G7-EMO] emotion %s level %d: no whitelisted level <= %d in this category: using none", category, level, level)
    return NONE_CODE, info


def clamp_to_carrier(values: Sequence[float], carrier: Sequence[float]) -> Tuple[Tuple[float, ...], bool]:
    """For c != none (EMOTION-PLAN 1.5 item 2): each axis within carrier +- CARRIER_CLAMP, then breath_close <=
    CARRIER_BREATH_CLOSE_MAX, then the target box again (a no-op unless the carrier lies within 0.2 of the box edge;
    the box is the outer envelope).  Returns (values, changed)."""
    out = [min(max(float(v), c - CARRIER_CLAMP), c + CARRIER_CLAMP) for v, c in zip(values, carrier)]
    out[_BREATH_CLOSE] = min(out[_BREATH_CLOSE], CARRIER_BREATH_CLOSE_MAX)
    clamped = clip_to_target_box(tuple(out))
    return clamped, clamped != tuple(float(v) for v in values)


def require_whitelisted(code: Any, sidecar: Dict[str, Any]) -> int:
    """The code itself when it is none or a whitelisted cell, else ValueError (resolve requests with resolve_emotion)."""
    if not _is_int(code):
        raise ValueError("emotion code must be an integer (resolve_emotion returns it)")
    code = int(code)
    code_cell(code)  # range check
    if code != NONE_CODE and code not in whitelist_codes(sidecar):
        raise ValueError("emotion cell %s is not whitelisted; resolve the request with resolve_emotion()" % code_key(code))
    return code


def is_japanese(text: Any) -> bool:
    """True for a line with a hiragana or katakana letter, half-width included; the long-vowel mark alone does not
    count. This is how the student itself tells Japanese: JA-PLAN 1.7 gives every Japanese training line kana and keeps
    the language entry on Auto. check_seed_ja's E_JA_NOKANA also counts the long-vowel and iteration marks; on
    corpus-ja-v1, natural-flow and corpus-emo-v1 the two give the same answer for every line (2026-11-27). A Chinese
    line quoting one kana (の, a kaomoji) counts as Japanese and goes to the gentle student without emotion."""
    return isinstance(text, str) and _KANA.search(text) is not None


def _strings(value: Any) -> Sequence[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [v for v in value if isinstance(v, str)]
    return []


def uses_emotion_checkpoint(code: int, events: Sequence[Any], *, text: str) -> bool:
    """Two-checkpoint routing: the emotion checkpoint for c != none or any event marker, else the gentle student.

    A Japanese line (is_japanese) always goes to the gentle student, with emotion none and without event markers. The
    emotion batch has no Japanese, and a checkpoint trained on further data without Japanese can lose it: the first
    student (zh/en only) read the natural-flow Japanese lines at a Whisper error rate of median 1.5 at its edge
    acceptance (2026-11-27). A Japanese line that asked for emotion or events is logged (no text). text must be the
    line's content (str): TypeError otherwise, so a missing text cannot route a Japanese line by default."""
    if not isinstance(text, str):
        raise TypeError("uses_emotion_checkpoint needs the line's text as a str")
    wants = int(code) != NONE_CODE or bool(events)
    if is_japanese(text):
        if wants:
            LOG.warning("[G7-EMO] Japanese line: the emotion checkpoint has no Japanese; gentle student, emotion none, no events")
        return False
    return wants


@torch.no_grad()
def emotion_speaker_row(
    row3000: torch.Tensor,
    style_adapter: StyleAdapter,
    emotion_adapter: EmotionAdapter,
    s: Any,
    code: int,
    *,
    emotion_sidecar: Dict[str, Any],
    norm_bound_ratio: float = NORM_BOUND_RATIO,
    return_info: bool = False,
):
    """row3000 + style(s') + emo(c) in row3000's dtype and device (sum formed in fp32, in the training order).

    c must be none or whitelisted.  With c = none this is styled_speaker_row(row3000, style_adapter, s) itself."""
    code = require_whitelisted(code, emotion_sidecar)
    if code == NONE_CODE:
        out, style_info = styled_speaker_row(row3000, style_adapter, s, norm_bound_ratio=norm_bound_ratio, return_info=True)
        info = {"code": NONE_CODE, "cell": NONE, "style": style_info, "norm_ratio": style_info["norm_ratio"],
                "norm_bound_ratio": float(norm_bound_ratio), "over_norm_bound": style_info["over_norm_bound"]}
        return (out, info) if return_info else out
    _, level = code_cell(code)
    used, style_info = resolve_style(s)
    carrier = carrier_of(emotion_sidecar, code)
    clamped, changed = clamp_to_carrier(used, carrier)
    if changed:
        LOG.info("[G7-EMO] style clamped to the %s carrier: %s -> %s", code_key(code), list(used), list(clamped))
    style_info.update(used=list(clamped), carrier=list(carrier), carrier_clamped=changed)
    weight = style_adapter.fc1.weight
    style_offset = style_adapter(torch.tensor([clamped], dtype=weight.dtype, device=weight.device))[0]
    emotion_offset = emotion_adapter(torch.tensor([code], dtype=torch.long, device=emotion_adapter.weight.device))[0]
    base = row3000.detach().float()
    style_offset = style_offset.to(device=base.device, dtype=torch.float32)
    emotion_offset = emotion_offset.to(device=base.device, dtype=torch.float32)
    out = ((base + style_offset) + emotion_offset).to(row3000.dtype)
    rho = float(emotion_sidecar["norm_bound_ratio_by_level"][str(level)])
    ratio = float(torch.linalg.vector_norm(style_offset + emotion_offset) / torch.linalg.vector_norm(base).clamp_min(1e-12))
    over = ratio > rho
    if over:
        LOG.warning("[G7-EMO] ||style(s) + emo(c)|| / ||row3000|| = %.3f exceeds the trained level-%d bound %.2f", ratio, level, rho)
    info = {"code": code, "cell": code_key(code), "style": style_info, "norm_ratio": ratio, "norm_bound_ratio": rho,
            "over_norm_bound": over}
    return (out, info) if return_info else out


@contextlib.contextmanager
def emotion_row_swapped(
    model: Any,
    style_adapter: StyleAdapter,
    emotion_adapter: EmotionAdapter,
    s: Any,
    code: int,
    *,
    style_sidecar: Dict[str, Any],
    emotion_sidecar: Dict[str, Any],
    row_index: int = SPEAKER_ROW,
) -> Iterator[Dict[str, Any]]:
    """For one utterance: row_index <- row + style(s') + emo(c); restored exactly on exit, also on error.  Refuses
    (before touching the model) sidecars bound to different checkpoints, a row that is not the checkpoint's, and a
    code that is not whitelisted."""
    if style_sidecar is None or emotion_sidecar is None:
        raise ValueError("emotion_row_swapped needs both sidecars (load_style_adapter and load_emotion_adapter return them)")
    verify_emotion_binding(emotion_sidecar, style_sidecar)
    warn_if_not_inference_alignment(style_sidecar)
    weight = codec_embedding_of(model).weight
    original = weight.detach()[row_index].clone()
    verify_speaker_row(original, style_sidecar)
    ratio = float(style_sidecar.get("norm_bound_ratio", NORM_BOUND_RATIO))
    new_row, info = emotion_speaker_row(
        original, style_adapter, emotion_adapter, s, code, emotion_sidecar=emotion_sidecar, norm_bound_ratio=ratio,
        return_info=True,
    )
    with torch.no_grad():
        weight[row_index].copy_(new_row)
    try:
        yield info
    finally:
        with torch.no_grad():
            weight[row_index].copy_(original)


def generate_with_emotion(
    model: Any,
    style_adapter: StyleAdapter,
    emotion_adapter: EmotionAdapter,
    s: Any,
    code: int,
    generate_fn: Callable[..., Any],
    *args: Any,
    style_sidecar: Dict[str, Any],
    emotion_sidecar: Dict[str, Any],
    **kwargs: Any,
) -> Any:
    """Run generate_fn(*args, **kwargs) for one utterance with the combined row 3000 swapped in.  Raises TypeError if
    generate_fn returns a generator or another lazy iterator or awaitable (it would run after the row is restored), and
    ValueError, before touching the model, for Japanese: a text with kana (the `text` keyword or the first positional
    argument, a str or a list or tuple of them), or a language naming Japanese (the `language` keyword or any later
    positional argument equal to one of JA_LANGUAGE_NAMES); uses_emotion_checkpoint sends those lines to the gentle
    student."""
    texts = list(_strings(kwargs.get("text"))) + (list(_strings(args[0])) if args else [])
    names = [v.strip().lower() for v in list(_strings(kwargs.get("language"))) + [s for a in args[1:] for s in _strings(a)]]
    if any(is_japanese(t) for t in texts) or any(v in JA_LANGUAGE_NAMES for v in names):
        raise ValueError("a Japanese line goes to the gentle student (uses_emotion_checkpoint), not the emotion checkpoint")
    with emotion_row_swapped(
        model, style_adapter, emotion_adapter, s, code, style_sidecar=style_sidecar, emotion_sidecar=emotion_sidecar
    ):
        result = generate_fn(*args, **kwargs)
        if _is_lazy(result):
            close = getattr(result, "close", None)
            if callable(close) and not inspect.isasyncgen(result):
                close()
            raise TypeError(
                "generate_fn returned a lazy %s, which would run after row %d is restored; return finished outputs "
                "(e.g. wavs, sr)" % (type(result).__name__, SPEAKER_ROW)
            )
        return result
