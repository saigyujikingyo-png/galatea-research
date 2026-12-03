"""Registered public two-question inputs. Install the pinned source kit before build_tokens."""

import hashlib
import io
import json
from itertools import combinations
from pathlib import Path

from fixed_o300_records import require
from receiver_order_data import ORDERS, utf8_sha


REGISTRATION_SHA256 = "7240ff39bc9d78b4e01756f067b25c528be9cc6cbf9d2992b85bb2d1b48072ae"
FACES = tuple(f"{question}-{order}" for question in ("current", "first") for order in ORDERS)

# o300-fit12-teacher-cross-01, capture/66ef01bfdb75ff3f03230dc6.pt
# SHA c9f67a5f1b8d42cee0ff6c9dae6f2c3905bacabca228687dec25d2d8a90d6b85.
# Both members, all three layouts: expanded IDs [4:262] enclose image rows 5..260.
# The block digest uses the kit's little-endian uint32 ids_sha.
_IMAGE_PNG_SHA256 = "25204c2e092ce3412394c5d1679ddc4a5c2618881b117239173d6acb0a9cd652"
_IMAGE_ROWS = 256
_IMAGE_BLOCK_SHA256 = "ecf3e72cff44a4121f4634af1daeb10b4be261ec848494d5a7c0dd2129110965"


def _verified_bytes(path, expected):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, f"incorrect SHA-256 for {path.name}")
    return raw


def _registration(data):
    return json.loads(_verified_bytes(data / "registration.json", REGISTRATION_SHA256))


def _registered_bytes(data, registration, name):
    record = registration["files"][name]
    raw = _verified_bytes(data / name, record["sha256"])
    require(len(raw) == record["bytes"], f"incorrect byte count for {name}")
    return raw


def neighbors(events: dict) -> dict:
    """Resolve each single-factor swap from the histories, independent of event order or labels."""
    require(len(events) == 4, "expected four distinct events")
    histories = {}
    for event, row in events.items():
        require(set(row) == {"event", "history", "history_sha256", "image_file"}
                and row["image_file"] == "event.png", "incorrect event fields or image")
        digest = utf8_sha(row["history"])
        require(row["history_sha256"] == digest and event == row["event"] == digest[:24],
                "history does not match its registered identity")
        lines = row["history"].split("\n")
        require(len(lines) == 8 and all(lines), "expected eight history lines")
        histories[event] = lines

    # Only line 3 (first) and line 6 (current) may change in this registered context.
    adjacent = {event: {} for event in events}
    for a, b in combinations(histories, 2):
        changed = [i for i, (left, right) in enumerate(zip(histories[a], histories[b], strict=True))
                   if left != right]
        if changed == [2, 5]:
            continue
        require(changed in ([2], [5]), "events coincide or differ outside the two factors")
        axis = "swap_current" if changed == [5] else "swap_first"
        require(axis not in adjacent[a] and axis not in adjacent[b], "duplicate factor neighbor")
        adjacent[a][axis] = b
        adjacent[b][axis] = a
    require(all(set(edges) == {"swap_first", "swap_current"} for edges in adjacent.values()),
            "incomplete two-by-two event grid")
    return adjacent


def _event_inputs(data):
    from PIL import Image

    registration = _registration(data)
    events = {}
    for line in _registered_bytes(data, registration, "events.jsonl").splitlines():
        row = json.loads(line)
        event = row["event"]
        require(event not in events, "duplicate registered event")
        events[event] = row
    neighbors(events)

    png = _registered_bytes(data, registration, "event.png")
    png_sha = registration["files"]["event.png"]["sha256"]
    pixels = registration["image_pixels"]
    require(png_sha == _IMAGE_PNG_SHA256, "image differs from the native expansion reference")
    with Image.open(io.BytesIO(png)) as source:
        require(source.format == "PNG" and source.size == tuple(pixels["size"]) == (192, 192),
                "incorrect registered image format or dimensions")
        image = source.convert("RGB")
    require(hashlib.sha256(image.tobytes()).hexdigest() == pixels["rgb_sha256"],
            "incorrect registered RGB pixels")
    return events, image, {"png_sha256": png_sha, "pixel_sha256": pixels["rgb_sha256"]}


def load_events(data: Path) -> dict:
    """Read registration, event histories and their shared PNG in the event-only stage."""
    events, _, _ = _event_inputs(data)
    return events


def load_questions(data: Path) -> dict:
    """Read only registration and the four question displays. Preserve each original row."""
    questions = {}
    for line in _registered_bytes(data, _registration(data), "questions.jsonl").splitlines():
        row = json.loads(line)
        require(set(row) == {"question", "order", "body", "body_sha256"}
                and utf8_sha(row["body"]) == row["body_sha256"], "incorrect question fields or body SHA")
        face = f"{row['question']}-{row['order']}"
        require(face in FACES and face not in questions, "unknown or duplicate question display")
        questions[face] = row
    require(set(questions) == set(FACES), "missing question display")
    for question in ("current", "first"):
        lines = questions[f"{question}-original"]["body"].split("\n")
        require(len(lines) == 4, "incorrect question body shape")
        stem, a, b, instruction = lines
        require(stem and a.startswith("A. ") and b.startswith("B. ") and a[3:] and b[3:]
                and a[3:] != b[3:] and instruction == "请只答 A 或 B。", "incorrect displayed options")
        reversed_body = f"{stem}\nA. {b[3:]}\nB. {a[3:]}\n{instruction}"
        require(questions[f"{question}-reversed"]["body"] == reversed_body, "incorrect option reversal")
    return questions


def _token_record(tokenizer, kind, body, ident, image_block, member=None, image=None):
    from campaign_cache import render
    from campaign_model import current_boundary
    from pilot_inputs import CHOICES, IMAGE, check_expansion

    prompt = render(tokenizer, kind, body, ident, member=member, image=image)
    lexical = prompt.lexical
    require(lexical.count(IMAGE) == int(image is not None), "incorrect lexical image marker count")
    if image is None:
        expanded = lexical.copy()
    else:
        i = lexical.index(IMAGE)
        expanded = lexical[:i] + image_block + lexical[i + 1:]
    check_expansion(prompt, expanded)
    if kind in ("donor", "question"):
        for letter, choice in zip("AB", CHOICES, strict=True):
            actual = tokenizer(prompt.rendered + letter, add_special_tokens=False).input_ids
            require(actual == lexical + [choice], "incorrect contextual single-token choice")
    return {
        "body_sha256": utf8_sha(body),
        "rendered_sha256": utf8_sha(prompt.rendered),
        "lexical_ids": lexical,
        "expanded_ids": expanded,
        "boundary": current_boundary(tokenizer, prompt.rendered, expanded) if kind == "question" else None,
        "last_position": len(expanded) - 1,
        "last_token": expanded[-1],
    }


def build_tokens(data: Path, assets: Path) -> dict:
    """Build the prospective input book on CPU from the two pinned tokenizer assets."""
    from pilot_inputs import ASSETS, BOI, EOI, IMAGE, ids_sha
    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerFast

    events, image, image_metadata = _event_inputs(data)
    questions = load_questions(data)
    raw = _verified_bytes(assets / "tokenizer.json", ASSETS["tokenizer.json"])
    template = _verified_bytes(assets / "chat_template.jinja", ASSETS["chat_template.jinja"])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_buffer(raw), bos_token="<bos>",
                                        chat_template=template.decode("utf-8"))
    image_block = [BOI] + [IMAGE] * _IMAGE_ROWS + [EOI]
    require(ids_sha(image_block) == _IMAGE_BLOCK_SHA256, "image tokens differ from native capture")

    right = {}
    direct = {}
    for event, row in events.items():
        member = {"event": event, "target": None, **image_metadata}
        history = row["history"]
        right[event] = _token_record(tokenizer, "right", history, event, image_block, member, image)
        direct[event] = {}
        for face, question in questions.items():
            body = history + "\n" + question["body"]
            direct[event][face] = _token_record(tokenizer, "donor", body, event, image_block, member, image)
    bare = {face: _token_record(tokenizer, "question", question["body"], face, image_block)
            for face, question in questions.items()}
    return {"events": right, "direct": direct, "questions": bare}
