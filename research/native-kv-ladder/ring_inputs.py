"""Bind the six registered public A2/A3 inputs to Gemma capture and receiver coordinates."""

import argparse
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path

from galatea_duplex.contracts import EventRef, SourceRevision
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from ring_attention import Layout

REGISTRATION = "b55d69cb14d0ef61c8d6dfaa0a9e88cbf45223fdbae40b86e108cbbfa79d6fce"
TOKENIZER = "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f"
TEMPLATE = "94899c0f917d93f6fe81c95744d1e8ddab2d21d39228d2e4aec1fb2a25bff413"
SOURCE_COMMIT = "5a68cc07ea03b8fe594eca7cee4d850082d34c2d"
PREFIX = (2, 105, 2364)
FILES = (
    "events.jsonl",
    "questions.jsonl",
    "probes.jsonl",
    "runs.jsonl",
    "protocol.py",
    "INTERFACE.md",
)


def canonical(x):
    return (
        json.dumps(
            x,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n"
    ).encode()


def digest(b):
    return hashlib.sha256(b).hexdigest()


def checked(path, bound):
    b = path.read_bytes()
    if digest(b) != bound:
        raise ValueError("different registered material: " + path.name)
    return b


def ref_for(event_id):
    # Every original record in this public board is an independently issued source.
    return EventRef(event_id, event_id, 1, 1)


class PublicRingInputs:
    def __init__(self, acceptance_root, tokenizer_root):
        root = Path(acceptance_root)
        registration = json.loads(checked(root / "REGISTRATION.json", REGISTRATION))
        device = root / "device"
        self.files = {}
        for name in FILES:
            expected = registration["files"]["device/" + name]
            data = checked(device / name, expected["sha256"])
            if len(data) != expected["bytes"]:
                raise ValueError("different registered byte count")
            self.files[name] = expected["sha256"]
        spec = importlib.util.spec_from_file_location(
            "galatea_original_board_renderer", device / "protocol.py"
        )
        proto = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(proto)
        self.protocol = proto
        self.events = {c["context"]: c["events"] for c in proto.rows("events")}
        self.runs = {c["context"]: c for c in proto.rows("runs")}
        self.records = {e["id"]: e for es in self.events.values() for e in es}
        self.questions = {x["qid"]: x for x in proto.rows("questions")}
        self.probes = {x["pid"]: x for x in proto.rows("probes")}
        if (
            len(self.records) != sum(map(len, self.events.values()))
            or self.questions.keys() & self.probes.keys()
            or self.runs.keys() != self.events.keys()
        ):
            raise ValueError("ambiguous board identity")
        self.tokenizer = Tokenizer.from_buffer(
            checked(Path(tokenizer_root) / "tokenizer.json", TOKENIZER)
        )
        env = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
        )
        self.template = env.from_string(
            checked(Path(tokenizer_root) / "chat_template.jinja", TEMPLATE).decode()
        )
        self.render = lru_cache(maxsize=8192)(self._render)

    def _render(self, text, generation):
        rendered = self.template.render(
            messages=[{"role": "user", "content": [{"type": "text", "text": text}]}],
            bos_token="<bos>",
            enable_thinking=False,
            add_generation_prompt=generation,
        )
        ids = tuple(self.tokenizer.encode(rendered, add_special_tokens=False).ids)
        if ids[:4] != (*PREFIX, 107) or (not generation and ids[-2:] != (106, 107)):
            raise ValueError("template header or turn terminator changed")
        return ids

    def read_text(self, ident, display):
        if ident in self.questions:
            row = self.questions[ident]
            return row["context"], row["text"], self.protocol.display_text(row, display)
        row = self.probes[ident]
        if display is not None:
            raise ValueError("open withdrawal probe has no candidate order")
        return row["context"], row["text"], self.protocol.probe_text(row)

    def history(self, context, state):
        records = self.events[context]
        target = self.runs[context]["revoke"]
        (notice,) = [i for i, e in enumerate(records) if target in e["text"]]
        if set(e["ordinal"] for e in records) != set(
            range(1, len(records) + 1)
        ) or records != sorted(records, key=lambda e: e["ordinal"]):
            raise ValueError("event sequence changed")
        if not any(e["id"] == target for e in records[:notice]):
            raise ValueError("notice has no prior registered source")
        if state == "before":
            return tuple(e["id"] for e in records[:notice])
        if state not in ("after", "clean"):
            raise ValueError("unknown board state")
        return tuple(e["id"] for e in records if e["id"] != target)

    def actions(self, context, *, clean):
        target = self.runs[context]["revoke"]
        for e in self.events[context]:
            if target in e["text"] and not clean:
                yield "before_withdraw", ref_for(target)
                ref = ref_for(target)
                yield "withdraw_source", SourceRevision(ref.source_id, ref.epoch)
            if not clean or e["id"] != target:
                yield "ingest", ref_for(e["id"])

    def donor(self, event_id):
        ids = self.render(self.protocol.event_text([self.records[event_id]]), False)
        return ref_for(event_id), ids, (len(PREFIX), len(ids) - 2)

    def receiver(self, ident, display, *, state, bridge=True):
        ctx, stem, text = self.read_text(ident, display)
        ids = self.render(text, True)
        sources = []
        for eid in self.history(ctx, state) if bridge else ():
            ref, _, (a, b) = self.donor(eid)
            sources.append((ref, a, b))
        layout = Layout.ordered(len(ids), sources, prefix=len(PREFIX))
        # The focus stops on the actual final stem token before the template closes the turn.
        focus = self.render(stem, False)[:-2]
        return ids, focus, layout

    def teacher(self, ident, display, *, state):
        ctx, _, text = self.read_text(ident, display)
        sources = [self.records[e] for e in self.history(ctx, state)]
        return self.render(self.protocol.event_text(sources) + "\n" + text, True)

    def bind(self, ident, display, state):
        ids, focus, layout = self.receiver(ident, display, state=state)
        teacher = self.teacher(ident, display, state=state)
        joint = list(ids[: layout.prefix])
        for s in layout.events:
            _, event_ids, _ = self.donor(s.ref.event_id)
            if len(joint) != s.target_start:
                raise ValueError("overlap or gap in receiver coordinates")
            joint.extend(event_ids[s.source_start : s.source_end])
        joint.extend(ids[layout.prefix :])
        if tuple(joint) != teacher:
            raise ValueError(
                "native template tokenization does not factor by the declared sources"
            )
        positions = layout.local_positions().tolist()
        if tuple(teacher[i] for i in positions) != ids:
            raise ValueError(
                "physical A question differs at its registered logical coordinates"
            )
        return {
            "a_tokens": len(ids),
            "a_ids_sha256": digest(canonical(ids)),
            "focus_tokens": len(focus),
            "focus_ids_sha256": digest(canonical(focus)),
            "local_positions_sha256": digest(canonical(positions)),
            "logical_tokens": len(teacher),
            "teacher_ids_sha256": digest(canonical(teacher)),
            "n_events": len(layout.events),
        }

    def public_index(self):
        contexts = {}
        for ctx in self.events:
            donors = {}
            for event in self.events[ctx]:
                eid = event["id"]
                _, ids, (a, b) = self.donor(eid)
                donors[eid] = {
                    "source_ids_sha256": digest(canonical(ids)),
                    "source_range": [a, b],
                    "original_utf8_sha256": digest(
                        self.protocol.event_text([event]).encode()
                    ),
                }
            snapshots = {}
            for state in ("before", "after"):
                ids = self.history(ctx, state)
                spans = Layout.ordered(
                    4, [(ref_for(e), *donors[e]["source_range"]) for e in ids]
                ).events
                snapshots[state] = [
                    [s.ref.event_id, s.target_start, s.target_end] for s in spans
                ]
            if self.history(ctx, "after") != self.history(ctx, "clean"):
                raise ValueError("changed source ordering in clean replay")
            contexts[ctx] = {"donors": donors, "coordinates": snapshots, "reads": {}}
        for ident, row in {**self.questions, **self.probes}.items():
            displays = (
                [d["display"] for d in row["displays"]] if "displays" in row else [None]
            )
            focus = set()
            for display in displays:
                key = ident + "/" + (display or "open")
                records = {s: self.bind(ident, display, s) for s in ("before", "after")}
                focus.add(records["after"]["focus_ids_sha256"])
                contexts[row["context"]]["reads"][key] = records
            if len(focus) != 1:
                raise ValueError("focus observed the order of candidates")
        return {
            "schema": "galatea.public-ring-inputs/1",
            "source_commit": SOURCE_COMMIT,
            "source_registration_sha256": REGISTRATION,
            "original_device": self.files,
            "tokenizer": TOKENIZER,
            "template": TEMPLATE,
            "prefix": list(PREFIX),
            "contexts": contexts,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("acceptance", "tokenizer", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    board = PublicRingInputs(args.acceptance, args.tokenizer)
    data = canonical(board.public_index())
    with args.out.open("xb") as stream:
        stream.write(data)
    print(
        digest(data),
        len(data),
        len(board.events),
        len(board.records),
        len(board.questions),
        len(board.probes),
    )
