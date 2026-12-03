"""CPU input book for the public content positive control, using the r02 donor layout."""

import hashlib
import io
import json
import struct
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from PIL import Image
from tokenizers import Tokenizer


TICKET = "right-cache-content-positive-01"
SCHEMA = "galatea.right-cache-content-positive.book.v1"
KIND = "donor"
AXES = ("current", "first")
DISPLAYS = ("original", "reversed")
FIRST_STEM = "核对员第一次确认这件样件时，获批的章对应哪种收纳物？"
NAME_INSTRUCTION = "请只回答收纳物的完整名称。"

DATA_SHA256 = {
    "events.jsonl": "d23127b239690314ba96db843d3afb0386cee6d1aa03c40eb9be83b34e82d6be",
    "questions.jsonl": "13fd475b728588100a2743197be6843b8a58b1d4c22cf76c5ed28a4fdb3a18e3",
    "event.png": "25204c2e092ce3412394c5d1679ddc4a5c2618881b117239173d6acb0a9cd652",
}
ASSET_SHA256 = {
    "tokenizer.json": "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f",
    "chat_template.jinja": "94899c0f917d93f6fe81c95744d1e8ddab2d21d39228d2e4aec1fb2a25bff413",
}
RGB_SHA256 = "096be96d917a56f94571991d8d533e42d33e25443b549660f3ff7958f90ec8d7"
# Whole native span for this exact PNG at Gemma revision a19cfe00, including BOI and EOI.
IMAGE_TOKEN = 258880
IMAGE_BLOCK = (255999,) + (IMAGE_TOKEN,) * 256 + (258882,)
IMAGE_BLOCK_SHA256 = "ecf3e72cff44a4121f4634af1daeb10b4be261ec848494d5a7c0dd2129110965"


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _verified(path, digest):
    raw = path.read_bytes()
    if _sha(raw) != digest:
        raise ValueError(f"incorrect SHA-256 for {path.name}")
    return raw


def _histories(raw):
    versions = []
    for line in raw.splitlines():
        row = json.loads(line)
        event, history = row["event"], row["history"]
        digest = _sha(history.encode("utf-8"))
        if row["history_sha256"] != digest or event != digest[:24] or row["image_file"] != "event.png":
            raise ValueError("incorrect event identity or shared image")
        lines = history.split("\n")
        if len(lines) != 8 or lines[0] == lines[1]:
            raise ValueError("expected eight history lines with two distinct initial mappings")
        versions.append((event, "original", history))
        versions.append((event, "swapped", "\n".join([lines[1], lines[0], *lines[2:]])))
    if len(versions) != 8 or len({history for _, _, history in versions}) != 8:
        raise ValueError("expected eight distinct history versions")
    return versions


def _questions(raw):
    displays = {}
    for line in raw.splitlines():
        row = json.loads(line)
        key = (row["question"], row["order"])
        if key in displays or _sha(row["body"].encode("utf-8")) != row["body_sha256"]:
            raise ValueError("duplicate question or changed body")
        displays[key] = row["body"]
    if set(displays) != {(axis, mode) for axis in AXES for mode in DISPLAYS}:
        raise ValueError("incomplete original question displays")

    questions = {}
    for axis in AXES:
        original_stem = displays[axis, "original"].split("\n", 1)[0]
        stem = FIRST_STEM if axis == "first" else original_stem
        questions[axis, "free"] = stem + "\n" + NAME_INSTRUCTION
        for mode in DISPLAYS:
            old_stem, suffix = displays[axis, mode].split("\n", 1)
            if old_stem != original_stem:
                raise ValueError("display order changed the question stem")
            # Preserve the exact registered A/B lines and their instruction in each display.
            questions[axis, mode] = stem + "\n" + suffix
    return questions


def _tokens(tokenizer, template, body):
    # Equivalent to campaign_cache.render(kind="donor", image=shared_png). Only the
    # image placeholder and body enter the single user message. IDs stay in the book.
    parts = [{"type": "image"}, {"type": "text", "text": body}]
    rendered = template.render(messages=[{"role": "user", "content": parts}], bos_token="<bos>",
                               enable_thinking=False, add_generation_prompt=True)
    lexical = tokenizer.encode(rendered, add_special_tokens=False).ids
    if lexical.count(IMAGE_TOKEN) != 1:
        raise ValueError("expected one lexical image marker")
    expanded = lexical.copy()
    pos = lexical.index(IMAGE_TOKEN)
    expanded[pos:pos + 1] = IMAGE_BLOCK
    return {
        "body_sha256": _sha(body.encode("utf-8")),
        "rendered_sha256": _sha(rendered.encode("utf-8")),
        "lexical_ids": lexical,
        "expanded_ids": expanded,
        "last_position": len(expanded) - 1,
        "last_token": expanded[-1],
    }


def build_book(data: Path, assets: Path) -> dict:
    """Build 16 free-name rows, then 32 choice rows, from three data and two tokenizer files."""
    png = _verified(data / "event.png", DATA_SHA256["event.png"])
    with Image.open(io.BytesIO(png)) as image:
        if image.format != "PNG" or image.size != (192, 192) or _sha(image.convert("RGB").tobytes()) != RGB_SHA256:
            raise ValueError("incorrect registered image dimensions or pixels")
    if _sha(struct.pack(f"<{len(IMAGE_BLOCK)}I", *IMAGE_BLOCK)) != IMAGE_BLOCK_SHA256:
        raise ValueError("image span differs from the native return")
    versions = _histories(_verified(data / "events.jsonl", DATA_SHA256["events.jsonl"]))
    prompts = _questions(_verified(data / "questions.jsonl", DATA_SHA256["questions.jsonl"]))
    tokenizer = Tokenizer.from_buffer(_verified(assets / "tokenizer.json", ASSET_SHA256["tokenizer.json"]))
    source = _verified(assets / "chat_template.jinja", ASSET_SHA256["chat_template.jinja"])
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    template = env.from_string(source.decode("utf-8"))

    rows = []
    for modes in (("free",), DISPLAYS):
        for event, order, history in versions:
            for axis in AXES:
                for mode in modes:
                    body = history + "\n" + prompts[axis, mode]
                    rows.append({
                        "id": f"{event}-{order}-{axis}-{mode}",
                        "event": event, "order": order, "axis": axis, "mode": mode, "body": body,
                        **_tokens(tokenizer, template, body),
                    })
    return {"schema": SCHEMA, "ticket": TICKET, "kind": KIND,
            "source_sha256": {**DATA_SHA256, **ASSET_SHA256}, "rgb_sha256": RGB_SHA256, "rows": rows}
