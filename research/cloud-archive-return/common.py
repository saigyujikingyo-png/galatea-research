"""Shared contract for a single Vast lease. No provider credentials in the plan."""
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import tempfile


class ReturnError(Exception):
    pass


def require(predicate, reason):
    if not predicate:
        raise ReturnError(reason)


def canonical(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            tmp.write(canonical(value))
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp.close()
            Path(tmp.name).unlink(missing_ok=True)
            raise
    os.replace(tmp.name, path)
    if os.name == "posix":
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def read(path):
    return json.loads(path.read_bytes())


def name(value):
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", value)


def sha_value(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)


def relative(s):
    require(isinstance(s, str) and s and "\\" not in s and ":" not in s, "invalid member path")
    parts = s.split("/")
    require(all(name(part) and not part.startswith(".") for part in parts), "invalid member path")
    return PurePosixPath(s)


def safe_file(root, rel):
    p = root
    for part in relative(rel).parts:
        p = p / part
        require(not p.is_symlink() and not getattr(p, "is_junction", lambda: False)(), "linked member refused")
    if p.exists():
        require(p.is_file() and p.stat().st_nlink == 1, "expected single regular output")
    return p


EXT = {"weight": {".safetensors", ".pt", ".pth"}, "receipt": {".json", ".jsonl"},
       "log": {".log", ".txt"}, "synthetic_audio": {".wav"}}


def load_plan(path, expected):
    raw = path.read_bytes()
    require(sha_value(expected) and digest(raw) == expected, "plan digest mismatch")
    return validate_plan(json.loads(raw))


def validate_plan(p):
    require(p["schema"] == "galatea.cloud-return.v1" and p["scope"] in {"physical", "loopback"}, "wrong plan")
    require(name(p["run"]) and type(p["instance_id"]) is int and p["instance_id"] > 0, "bad lease identity")
    require(name(p["drive_parent"]) and name(p["ssh_alias"]), "invalid destination or SSH alias")
    require(type(p["units"]) is list and p["units"] and all(name(x) for x in p["units"])
            and len(set(p["units"])) == len(p["units"]), "invalid lease units")
    require(all(isinstance(p[k], str) and p[k] for k in ("root", "node_state", "node_script", "node_plan")),
            "missing host locations")
    if p["scope"] == "physical":
        require(all(PurePosixPath(p[k]).is_absolute() and ".." not in PurePosixPath(p[k]).parts
                    for k in ("root", "node_state", "node_script", "node_plan")), "use absolute host paths")
    require(sha_value(p["node_sha256"]) and set(p["node_files"]) == {"common.py", "wire.py"}
            and all(sha_value(v) for v in p["node_files"].values()), "missing frozen rental helper")
    require(set(p["commands"]) == set(p["units"]) and all(sha_value(q["argv_sha256"])
            and sha_value(q["entry_sha256"]) for q in p["commands"].values()), "missing native command binding")
    require(isinstance(p["members"], list), "missing exact member list")
    require(p["members"] and any(m.get("when") in ("on_success", "always") for m in p["members"]),
            "register at least one required business output")
    seen = set()
    for m in p["members"]:
        rel = relative(m["path"])
        require(not {x.casefold() for x in rel.parts} & {"private", "credentials", "secrets", "raw-media",
                "camera", "microphone", "human-recordings"}, "private source is not exportable")
        kind = m["kind"]
        require(kind in EXT and rel.suffix.lower() in EXT[kind] and m["unit"] in p["units"], "invalid member kind or owner")
        require(m["when"] in {"always", "on_success", "if_present"}, "invalid presence rule")
        require(m["path"].casefold() not in seen, "duplicate member")
        seen.add(m["path"].casefold())
        require(type(m.get("min_bytes", 0)) is int and m.get("min_bytes", 0) >= 0 and
                ("expected_sha256" not in m or sha_value(m["expected_sha256"])), "invalid output constraints")
        require(m.get("source") == {"weight": "training-output", "log": "approved-workload-log",
                "receipt": "approved-numeric-receipt", "synthetic_audio": "native-tts-render"}[kind],
                "member provenance missing")
        if kind == "synthetic_audio":
            relative(m["render_receipt"])
            require(sha_value(m["render_plan_sha256"]), "missing native TTS plan")
    receipts = {m["path"] for m in p["members"] if m["kind"] == "receipt"}
    for m in p["members"]:
        link = m.get("sha_from")
        if link is not None:
            require(m["kind"] == "weight" and set(link) == {"receipt", "keys"} and
                    link["receipt"] in receipts and isinstance(link["keys"], list) and link["keys"] and
                    all(isinstance(k, str) and k for k in link["keys"]), "invalid native weight digest reference")
    ordered = set()
    for unit in p["units"]:
        command = p["commands"][unit]
        parents = command.get("after", [])
        require(isinstance(parents, list) and len(parents) == len(set(parents)) and set(parents) <= ordered,
                "dependencies must precede this unit")
        ordered.add(unit)
        if command.get("log"):
            require(any(m["path"] == command["log"] and m["unit"] == unit and m["kind"] == "log"
                        for m in p["members"]), "foreground log must be registered on its unit")
    for m in p.get("private_copies", []):
        path = relative(m["path"])
        require(type(m.get("min_bytes", 1)) is int and m.get("min_bytes", 1) > 0 and
                ("expected_sha256" not in m or sha_value(m["expected_sha256"])), "invalid internal output constraints")
        relative(m["trusted_relative"])
        require(path.suffix.lower() in {".npz", ".npy", ".pt", ".safetensors", ".json", ".jsonl"}
                and m["unit"] in p["units"] and m["when"] in {"always","on_success","if_present"}
                and m["path"].casefold() not in seen, "invalid preexisting internal numerical return")
        seen.add(m["path"].casefold())
    for k in ("host_usd_per_hour", "egress_usd_per_gb", "forecast_mib_per_second", "forecast_stop_seconds"):
        require(type(p[k]) in (float, int) and math.isfinite(p[k]) and p[k] >= 0, "invalid budget")
    require(p["forecast_mib_per_second"] > 0, "missing transfer rate")
    return p


def invalid_outputs(p, manifest):
    issued = {x["path"]: x for x in p["members"]}
    invalid = []
    for row in manifest["files"]:
        spec = issued[row["path"]]
        minimum = max(spec.get("min_bytes", 0), int(row["kind"] in ("weight", "receipt", "synthetic_audio")))
        if row["bytes"] < minimum or spec.get("expected_sha256", row["sha256"]) != row["sha256"]:
            invalid.append(row["path"])
    return invalid

def witnessed_digest(data, keys):
    try:
        current = json.loads(data)
        for key in keys:
            current = current[int(key)] if isinstance(current, list) and key.isdecimal() else current[key]
        return current if sha_value(current) else None
    except (IndexError, KeyError, TypeError, ValueError, UnicodeError):
        return None

def invalid_internal(p, manifest):
    bad = []
    for spec, row in zip(p.get("private_copies", []), manifest["private_copies"], strict=True):
        needed = spec["when"] == "always" or (spec["when"] == "on_success" and manifest["units"][spec["unit"]] == 0)
        if row["sha256"] is None:
            if needed:
                bad.append(spec["path"])
        elif row["bytes"] < spec.get("min_bytes", 1) or row["sha256"] != spec.get("expected_sha256", row["sha256"]):
            bad.append(spec["path"])
    return bad
