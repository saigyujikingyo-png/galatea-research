"""Vast instance half. Wrap each original foreground business command once."""
import argparse
import hashlib
from contextlib import contextmanager, nullcontext
import stat
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from common import ReturnError, atomic, canonical, digest, file_sha, invalid_internal, invalid_outputs, load_plan, read, require, safe_file, sha_value, witnessed_digest
from wire import HTTPError, origin, request


@contextmanager
def open_member(root, rel):
    # The production rental is Linux. Traverse directory descriptors without following links.
    from common import relative
    parts = relative(rel).parts
    if os.name != "posix":
        with safe_file(root, rel).open("rb") as stream:
            yield stream
        return
    flags = os.O_RDONLY | os.O_NOFOLLOW
    directory = os.open(root, flags | os.O_DIRECTORY)
    try:
        for part in parts[:-1]:
            nxt = os.open(part, flags | os.O_DIRECTORY, dir_fd=directory)
            os.close(directory)
            directory = nxt
        fd = os.open(parts[-1], flags | os.O_NONBLOCK, dir_fd=directory)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, "unregistered file alias")
            yield stream
    finally:
        os.close(directory)


def outcomes(plan, fingerprint, state):
    """Preserve real return codes. A failed predecessor can make a dependent unit unreachable."""
    codes, skipped = {}, {}
    for unit in plan["units"]:
        parents = plan["commands"][unit].get("after", [])
        folder = state / unit
        failed = [p for p in parents if p in codes and codes[p] != 0]
        end = folder / "ended.json"
        if end.exists():
            row = read(end)
            require(row["plan"] == fingerprint and row["unit"] == unit and type(row["exit"]) is int
                    and all(codes.get(p) == 0 for p in parents), "wrong unit terminal")
            codes[unit] = row["exit"]
        elif failed and not folder.exists():
            codes[unit], skipped[unit] = None, failed
    return codes, skipped


def materialize(plan, argv):
    resolved = list(argv)
    registered = {x["path"] for x in [*plan["members"], *plan.get("private_copies", [])]}
    for i, arg in enumerate(argv):
        if not arg.startswith("@sha256:"):
            continue
        path = arg[len("@sha256:"):]
        require(i and argv[i - 1] in ("--source-sha256", "--receiver-sha256") and path in registered,
                "unregistered upstream digest")
        with open_member(Path(plan["root"]), path) as stream:
            resolved[i] = hashlib.file_digest(stream, "sha256").hexdigest()
    return resolved


def track(plan, fingerprint, state, unit, argv):
    require(unit in plan["units"] and argv and digest(canonical(argv)) == plan["commands"][unit]["argv_sha256"],
            "unregistered business command")
    spec = plan["commands"][unit]
    codes, _ = outcomes(plan, fingerprint, state)
    require(all(codes.get(parent) == 0 for parent in spec.get("after", [])), "predecessor has not succeeded")
    entry = Path(spec["entry"]).resolve(strict=True)
    require(entry.is_file() and file_sha(entry) == spec["entry_sha256"] and
            entry in [Path(s).resolve() for s in argv if os.path.isabs(s)], "original entry mismatch")
    folder = state / unit
    for member in [*plan["members"], *plan.get("private_copies", [])]:
        if member["unit"] == unit:
            require(not safe_file(Path(plan["root"]), member["path"]).exists(), "unit export output already exists")
    command = materialize(plan, argv)
    folder.mkdir()  # A prior start (including a lost terminal) must never replay the business job.
    atomic(folder / "started.json", {"plan": fingerprint, "started": time.time(), "executed_argv_sha256": digest(canonical(command))})
    env = {k: v for k, v in os.environ.items() if k not in
           {"CONTAINER_API_KEY", "VAST_API_KEY", "GALATEA_VAST_OBSERVER", "GALATEA_DRIVE_BEARER", "GOOGLE_APPLICATION_CREDENTIALS"}}
    log = safe_file(Path(plan["root"]), spec["log"]) if spec.get("log") else None
    with (log.open("xb") if log else nullcontext()) as output:
        try:
            job = subprocess.Popen(command, cwd=spec["cwd"], env=env, close_fds=True,
                                   stdout=output, stderr=subprocess.STDOUT if output else None,
                                   start_new_session=os.name == "posix",
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError:
            job, rc = None, 126
        else:
            rc = job.wait()
        if job is not None and os.name == "posix":
            try:
                os.killpg(job.pid, 0)
            except ProcessLookupError:
                pass
            else:
                raise ReturnError("business process group still active; outcome held")
    atomic(folder / "ended.json", {"plan": fingerprint, "unit": unit, "exit": rc, "finished": time.time()})
    return rc if 0 <= rc <= 255 else 128 + abs(rc)


def synth_source(root, member, sha, scope):
    with open_member(root, member["render_receipt"]) as f:
        proof = json.load(f)
    require(proof.get("schema") == "galatea.ja-trial-render.v1"
            and proof.get("plan_sha256") == member["render_plan_sha256"]
            and (proof.get("scope") == "registered" if scope == "physical" else proof.get("scope") == "cpu_fixture"), "wrong TTS render provenance")
    parent = Path(member["render_receipt"]).parent
    matches = [r for r in proof["rows"] if (parent / str(r["file"])).as_posix() == member["path"]]
    require(len(matches) == 1 and matches[0]["wav_sha256"] == sha
            and matches[0].get("samples", 0) > 0 and sha_value(matches[0].get("codec_sha256")),
            "digital waveform lacks native output witness")


def snapshot(p, fingerprint, state):
    ends, skipped = outcomes(p, fingerprint, state)
    if set(ends) != set(p["units"]):
        return {"pending": True}
    root = Path(p["root"]).resolve(strict=True)
    files, absent, missing = [], [], []
    for member in p["members"]:
        path = safe_file(root, member["path"])
        if not path.exists():
            required = member["when"] == "always" or (member["when"] == "on_success" and ends[member["unit"]] == 0)
            if required:
                missing.append(member["path"])
            absent.append(member["path"])
            continue
        with open_member(root, member["path"]) as fp:
            sha = hashlib.file_digest(fp, "sha256").hexdigest()
            size = os.fstat(fp.fileno()).st_size
        if member["kind"] == "synthetic_audio":
            synth_source(root, member, sha, p["scope"])
        files.append({"path": member["path"], "kind": member["kind"], "unit": member["unit"],
                      "bytes": size, "sha256": sha})
    private = []
    for spec in p.get("private_copies", []):
        path = safe_file(root, spec["path"])
        row = {"path":spec["path"], "bytes":None, "sha256":None}
        if path.exists():
            with open_member(root, spec["path"]) as fd:
                row.update(bytes=os.fstat(fd.fileno()).st_size, sha256=hashlib.file_digest(fd, "sha256").hexdigest())
        private.append(row)
    result = {"private_copies": private, "schema": "galatea.return-manifest.v1", "run": p["run"], "instance": p["instance_id"],
              "plan_sha256": fingerprint, "units": ends, "skipped_after_failure": skipped, "files": files, "absent": absent, "missing_required": missing}
    f = state / "manifest.json"
    if f.exists():
        require(read(f) == result, "sealed output changed")
    else:
        atomic(f, result)
    return result


def serve(p, fingerprint, state, msg):
    action = msg["action"]
    if action == "stop_ready":
        return {"ready": bool(os.environ.get("CONTAINER_API_KEY")), "instance": p["instance_id"]}
    if action == "manifest":
        return snapshot(p, fingerprint, state)
    manifest = read(state / "manifest.json")
    require(msg["manifest"] == digest(canonical(manifest)) and manifest["plan_sha256"] == fingerprint,
            "wrong sealed return")
    if action == "file":
        current = next((x for x in manifest["files"] if x["path"] == msg["path"]), None)
        require(current is not None, "file not registered")
        root = Path(p["root"]).resolve(strict=True)
        count, h = 0, hashlib.sha256()
        with open_member(root, current["path"]) as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                count += len(block)
                h.update(block)
                sys.stdout.buffer.write(block)
        require(count == current["bytes"] and h.hexdigest() == current["sha256"], "source changed during transfer")
        return None
    require(action == "stop" and msg["instance"] == p["instance_id"] and sha_value(msg["remote_verification"]),
            "missing trusted verification")
    require(snapshot(p, fingerprint, state) == manifest, "source no longer sealed")
    require(not manifest["missing_required"] and not invalid_outputs(p, manifest) and not invalid_internal(p, manifest),
            "incomplete rental return")
    by_path = {row["path"]: row for row in manifest["files"]}
    for spec in p["members"]:
        link = spec.get("sha_from")
        if link and spec["path"] in by_path:
            require(link["receipt"] in by_path, "native weight receipt missing")
            with open_member(Path(p["root"]), link["receipt"]) as fd:
                data = fd.read(16 * 1024 * 1024 + 1)
            require(len(data) <= 16 * 1024 * 1024 and digest(data) == by_path[link["receipt"]]["sha256"] and
                    witnessed_digest(data, link["keys"]) == by_path[spec["path"]]["sha256"], "native weight digest mismatch")
    key = os.environ.get("CONTAINER_API_KEY")
    require(bool(key), "instance-provided identity missing")
    marker = state / "stop-issued"
    proof = {"manifest": msg["manifest"], "verification": msg["remote_verification"]}
    if marker.exists():
        require(read(marker) == proof, "different stop request")
        outcome = state / "stop-accepted.json"
        return read(outcome) if outcome.exists() else {"request_accepted": None}
    with marker.open("xb") as mark:
        mark.write(canonical(proof))
        mark.flush()
        os.fsync(mark.fileno())
    try:
        _, _, reply = request(origin(p["scope"], "vast"), "PUT", "/api/v0/instances/" + str(p["instance_id"]),
                              key, body={"state": "stopped"})
        result = {"request_accepted": reply.get("success") is True}
    except HTTPError as exc:
        if exc.status not in (400, 401, 403, 404, 405, 422):
            raise
        result = {"request_accepted": False, "http_status": exc.status}
    atomic(state / "stop-accepted.json", result)
    return result


def main():
    args = argparse.ArgumentParser()
    args.add_argument("mode", choices=("work", "serve"))
    args.add_argument("--plan", type=Path, required=True)
    args.add_argument("--sha256", required=True)
    args.add_argument("--unit")
    args.add_argument("command", nargs="*")
    # Preserve the original argv verbatim after the delimiter.
    cli = sys.argv[1:]
    split = cli.index("--") if "--" in cli else len(cli)
    a = args.parse_args(cli[:split])
    argv = cli[split + 1:]
    p = load_plan(a.plan, a.sha256)
    require(str(p["instance_id"]) == os.environ.get("CONTAINER_ID"), "wrong Vast instance")
    require(file_sha(Path(__file__)) == p["node_sha256"] and all(file_sha(Path(__file__).with_name(n)) == h
            for n, h in p["node_files"].items()), "wrong rental helper release")
    require(Path(a.plan).resolve() == Path(p["node_plan"]).resolve(), "wrong plan location")
    state = Path(p["node_state"]) / p["run"]
    state.mkdir(parents=True, exist_ok=True)
    if a.mode == "work":
        return track(p, a.sha256, state, a.unit, argv)
    msg = json.loads(sys.stdin.buffer.read(8193))
    result = serve(p, a.sha256, state, msg)
    if result is not None:
        sys.stdout.buffer.write(canonical(result))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ReturnError, OSError, ValueError, KeyError, TypeError) as error:
        # Never expose environment values, provider URLs/responses or a business command.
        print(str(error) if isinstance(error, ReturnError) else type(error).__name__, file=sys.stderr)
        sys.exit(4)
