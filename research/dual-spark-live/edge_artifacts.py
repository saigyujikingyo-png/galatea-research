"""Bind the edge owner's first observation to the public book and the two original register receipts."""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
from uuid import uuid4

from model.live_look import canonical, digest


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_bytes():
    here = Path(__file__).resolve().parent
    files = {name: file_digest(here / name) for name in (
        "edge_artifacts.py", "public_edge.py", "resident_vision.py", "public_core.mjs", "public_scene.py",
        "look_handover.py", "realtime_edge.py", "warmup_pattern.py")}
    from warmup_pattern import startup_image
    files["generated-warmup.ppm"] = digest(startup_image())
    for name in ("core_link", "look_frame", "edge_tower", "live_projection", "projected_input",
                 "model.live_look", "station.context", "galatea_duplex.contracts"):
        files[name] = file_digest(Path(find_spec(name).origin))
    src = here.parents[1] / "src"
    typescript = {str(path.relative_to(src)): file_digest(path) for path in sorted(src.rglob("*.ts"))}
    if "perceptual-cycle.ts" not in typescript or "committed-look.ts" not in typescript:
        raise ValueError("missing Core sources used by the public owner")
    return canonical(dict(kind="public-live-edge-source/1", files=files, core_ts_files=len(typescript),
                          core_ts_sha256=digest(canonical(typescript))))


def binding(args, book):
    common = dict(ticket=book["ticket"], public_live_book_sha256=args.book_sha256,
                  edge_source_sha256=digest(source_bytes()))
    paths = [args.issue, args.issue_sha256, args.bindings, args.bindings_sha256, args.central]
    if not any(paths) and args.device == "cpu":
        return dict(**common, scope="cpu", session=uuid4().hex, issue_sha256=None, package_sha256=None), lambda: True
    if args.device == "cpu":
        raise ValueError("CPU evidence uses a separate local rehearsal scope")
    if not all(paths):
        raise ValueError("physical edge startup requires the original register pair")
    from duplex_contract import certificate, fields, hexd, live_book, live_fields, parse, read_pin, validate_physical_source

    live_book(args.book.read_bytes())
    issue = parse(read_pin(args.issue, args.issue_sha256))
    validate_physical_source(issue)
    fields(issue, ticket=common["ticket"], edge_source_sha256=common["edge_source_sha256"], **live_fields(book))
    pair = parse(read_pin(args.bindings, args.bindings_sha256))
    fields(pair, ticket=common["ticket"], issue_sha256=args.issue_sha256)
    startup = (args.central / "once.json").read_bytes()
    once = parse(startup)
    fields(once, ticket=common["ticket"], scope="physical", binding=pair, issue_sha256=args.issue_sha256)
    register = {role: parse((args.central / f"register-{role}.json").read_bytes()) for role in ("A", "B")}
    register_pin = certificate(register, pair, once["session"], args.issue_sha256, "register")
    for row in register.values():
        fields(row, scope="physical")
    start, end = (datetime.fromisoformat(once[key]) for key in ("common_utc", "common_until"))
    def live():
        now = datetime.now(timezone.utc)
        return (start <= now < end and (end-now).total_seconds() > issue["return_reserve_seconds"]
                and (args.central / "once.json").read_bytes() == startup
                and not any((args.central / f).exists() for f in ("intent-stop.json", "terminal.json", "STOP")))
    if not live():
        raise ValueError("public live edge intersection has closed")
    return dict(**common, scope="physical", session=once["session"], issue_sha256=args.issue_sha256,
                package_sha256=hexd(pair["package_sha256"]), register_sha256=register_pin), live


def _member(path, root):
    return dict(path=str(path.relative_to(root)), bytes=path.stat().st_size, sha256=file_digest(path))


def seal(run, output):
    """Preserve returned calls and any last durable intent. The latter has no measured start or latency."""
    def read(path):
        return json.loads(path.read_bytes())
    bound = read(run / "edge-binding.json")
    vision = run / "vision"
    opened = vision / "startup-once.json"
    ident = read(opened) if opened.is_file() else None
    process = {k: ident[k] for k in ("pid", "birth_ticks", "boot_id")} if ident else None
    expected = {f"call-{i}-{suffix}.json" for i in range(4) for suffix in ("intent", "result")}
    if any(p.name not in expected for p in vision.glob("call-*.json")):
        raise ValueError("unregistered extra encode call")
    if ident and Path("/proc/sys/kernel/random/boot_id").read_text().strip() == ident["boot_id"]:
        try:
            stat = Path("/proc") / str(ident["pid"]) / "stat"
            birth = stat.read_text().rsplit(")", 1)[1].split()[19]
        except FileNotFoundError:
            birth = None
        if birth == ident["birth_ticks"]:
            raise ValueError("edge producer has not exited")
    rows = []
    for i in range(4):
        intent = vision / f"call-{i}-intent.json"
        returned = vision / f"call-{i}-result.json"
        if not intent.exists():
            if returned.exists():
                raise ValueError("encode result without its original intent")
            continue
        if i != len(rows) or rows and rows[-1]["outcome"] != "returned":
            raise ValueError("different encode prefix")
        item = read(intent)
        if item["index"] != i or item["process"] != process or item["tower_instance"] != ident["resident"]:
            raise ValueError("different resident or encode ordinal")
        if returned.exists():
            row = read(returned)
            if (any(row[k] != v for k, v in item.items() if k != "intent_ns")
                    or row["start_ns"] < item["intent_ns"]):
                raise ValueError("returned encode differs from its first intent")
        else:
            row = dict(item, start_ns=None, end_ns=None, outcome="unknown", timing_basis="durable_intent_only")
        rows.append(row)
    output.mkdir(mode=0o700)
    calls = output / "encode-calls.jsonl"
    with calls.open("xb") as stream:
        for row in rows:
            stream.write(canonical(row))
    edge = run / "edge-receipt.json"
    projected = None
    observed = run / "observed.json"
    if observed.exists():
        data = edge.read_bytes()
        if read(observed)["edge_receipt_sha256"] != digest(data):
            raise ValueError("different observed edge receipt")
        if len(rows) != 4 or any(row["outcome"] != "returned" for row in rows):
            raise ValueError("observed projection lacks its two completed pairs")
        projected = output / edge.name
        with projected.open("xb") as stream:
            stream.write(data)
    result = dict(**bound, outcome="complete" if projected else "partial", process=process,
                  tower_instance=ident["resident"] if ident else None, calls=_member(calls, output),
                  projection=_member(projected, output) if projected else None)
    path = output / "EDGE-RETURN.json"
    with path.open("xb") as stream:
        stream.write(canonical(result))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_subparsers(dest="operation", required=True)
    m = group.add_parser("source")
    m.add_argument("--out", type=Path, required=True)
    r = group.add_parser("seal")
    r.add_argument("--run", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.operation == "source":
        with args.out.open("xb") as stream:
            stream.write(source_bytes())
        print(file_digest(args.out))
    else:
        print(file_digest(seal(args.run, args.out)))
