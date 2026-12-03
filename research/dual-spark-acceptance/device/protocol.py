"""Render the public receiver question and identify source bytes. No answer table."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CHOICE = "仅答 A、B；没有可用依据时答「依据不足」。"
OPEN = "给出有据可查的短语；没有可用依据时答「依据不足」。"


def canonical(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def rows(name):
    return [json.loads(line) for line in (ROOT / (name + ".jsonl")).read_bytes().splitlines()]


def display_text(question, display):
    shown, = [d for d in question["displays"] if d["display"] == display]
    return f"{question['text']}\nA. {shown['A']}\nB. {shown['B']}\n{CHOICE}"


def probe_text(probe):
    return probe["text"] + "\n" + OPEN


def event_text(events):
    return "\n".join(f"[{e['id']}] {e['text']}" for e in events)
