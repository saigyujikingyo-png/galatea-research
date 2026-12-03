"""Register whole contexts from Bohr's public dispatch and the side author's token book."""
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

from ring_inputs import FILES, REGISTRATION, PublicRingInputs, canonical, digest

ARCHIVE = "89fdf57fb963847d1c19ad6fb05a06c729dd5dc5ec5bceb793e0f7ee7b50e7df"
SCIENCE = "5dc5f5b511184db9ff3341dd2b65ab5f9b26806d27703869948d028cf9b27e05"
ATTENTION = "637ff4bb556b117d794f9bd24691d63c7479e90633167828e3314c34cb9ec89e"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha_file(path):
    with Path(path).open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def verify_science():
    import ring_attention
    import ring_inputs
    src = Path(ring_inputs.__file__).resolve().parent
    require(Path(ring_attention.__file__).resolve().parent == src, "split science source")
    manifest = src.parent / "MANIFEST.json"
    require(sha_file(manifest) == SCIENCE, "science manifest identity")
    data = json.loads(manifest.read_bytes())
    require(data["abi"] == ring_attention.ABI_VERSION and data["git"] ==
            "ccd9fd197d8472abd14151cfb7547f759f7ea265", "science ABI or revision")
    for name in ("ring_inputs", "ring_attention", "ring_prefill", "event_index", "bridge_index",
                 "native_attention", "relocate"):
        from importlib.util import find_spec
        path = Path(find_spec(name).origin).resolve()
        require(path == src / (name + ".py") and sha_file(path) == data["files"]["source/"+path.name]["sha256"],
                "executing a different science module: " + name)


def open_board(archive, registration, tokenizer, prepared):
    """Materialize six byte-checked files in a new root; registration is an external digest."""
    verify_science()
    import ring_attention
    require(sha_file(ring_attention.__file__) == ATTENTION and
            ring_attention.ABI_VERSION == "galatea.native-ring/1", "ring operator revision")
    require(sha_file(archive) == ARCHIVE and sha_file(registration) == REGISTRATION, "public board identity")
    root = Path(prepared)
    root.mkdir(exist_ok=False)
    (root / "REGISTRATION.json").write_bytes(Path(registration).read_bytes())
    device = root / "device"
    device.mkdir()
    with ZipFile(archive) as z:
        require(sorted(z.namelist()) == sorted("device/" + n for n in FILES), "six public members")
        for name in FILES:
            (device / name).write_bytes(z.read("device/" + name))
    return PublicRingInputs(root, tokenizer)


def identity(*parts):
    return digest(canonical(list(parts)))[:32]


def scene_rows(board, ticket, context):
    run = board.runs[context]
    choices = [q for q in board.questions.values() if q["context"] == context]
    retained = run["retained_queries"]
    followups = run["followups"]
    require(len(choices) == 5 and len(set(retained)) == len(retained) == 4
            and set(retained) <= {q["qid"] for q in choices}, "retained choice dispatch")
    require(len(set(followups)) == len(followups) == 2
            and all(board.probes[i]["context"] == context for i in followups), "two open dispatches")

    def row(lane, arm, ident, display):
        return dict(lane=lane, context=context, arm=arm, id=ident, display=display,
                    uid=identity(ticket, lane, arm, context, ident, display))

    for q in choices:
        for shown in q["displays"]:
            for arm in ("teacher", "bridge", "off"):
                yield row("A2", arm, q["qid"], shown["display"])
    for i in followups:
        yield row("A3", "withdrawn", i, "open")
    for arm in ("after", "clean"):
        for i in retained:
            for shown in board.questions[i]["displays"]:
                yield row("A3", arm, i, shown["display"])


def plan(board, ticket, contexts, generation):
    require(isinstance(ticket, str) and re.fullmatch(r"[a-z0-9][a-z0-9-]{0,95}", ticket), "ticket identity")
    contexts = list(contexts)
    selected = set(contexts)
    require(contexts and contexts == [c for c in board.runs if c in selected], "ordered whole-context selection")
    sampling(generation)
    rows = [x for c in contexts for x in scene_rows(board, ticket, c)]
    require(len({x["uid"] for x in rows}) == 48 * len(contexts), "ambiguous read identity")
    # Each context's concrete displays/opens are checked before starting a model. Reuse the
    # author's factorization and RoPE index proof rather than rebuilding a token book.
    bound = {}
    for row in rows:
        label = row["id"] + "/" + row["display"]
        if label not in bound:
            show = None if row["display"] == "open" else row["display"]
            record = board.bind(row["id"], show, "after")
            require(record["logical_tokens"]+generation["max_tokens"]-1 <= 1024, "book exceeds target context")
            bound[label] = record
    from .donors import PUBLIC_INDEX, capture_schedule
    return dict(schema="galatea.public-run/1", ticket=ticket, registration_sha256=REGISTRATION,
                donor_index_sha256=PUBLIC_INDEX, donor_schedule=capture_schedule(board, ticket, contexts),
                bound_input_count=len(bound), bound_inputs_sha256=digest(canonical(bound)),
                device_zip_sha256=ARCHIVE, science_manifest_sha256=SCIENCE, ring_attention_sha256=ATTENTION, contexts=contexts,
                generation=generation, rows=rows)


def sampling(spec):
    # Values are supplied by the signing owner. Keep originals and off on the same generation profile.
    require(isinstance(spec, dict) and set(spec) == {"max_tokens", "temperature", "ignore_eos", "stop_token_ids"}
            and type(spec["max_tokens"]) is int and 2 <= spec["max_tokens"] <= 1024 and
            spec["temperature"] == 0 and spec["ignore_eos"] is False and isinstance(spec["stop_token_ids"], list)
            and all(type(i) is int and 0 <= i < 262144 for i in spec["stop_token_ids"])
            and len(set(spec["stop_token_ids"])) == len(spec["stop_token_ids"]), "generation settings")
    return dict(spec)


def verify_plan(board, raw, expected):
    require(digest(raw) == expected, "allocation SHA")
    data = json.loads(raw)
    rebuilt = plan(board, data["ticket"], data["contexts"], data["generation"])
    require(canonical(rebuilt) == raw, "allocation differs from registered public dispatch")
    return rebuilt


def originals(board, ids):
    return [board.records[i] for i in ids]
