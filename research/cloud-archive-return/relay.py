"""Trusted workstation CLI. Stream only sealed members, verify Drive media, then request self-stop."""
import argparse
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time

from common import ReturnError, atomic, canonical, digest, file_sha, invalid_internal, invalid_outputs, load_plan, read, require, safe_file, sha_value, witnessed_digest
from drive import Drive
from wire import origin, request


@contextmanager
def exclusive(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "lock").open("a+b") as f:
        if os.name == "nt":
            import msvcrt
            if f.tell() == 0:
                f.write(b"0")
                f.flush()
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class Rental:
    def __init__(self, plan, fingerprint):
        self.p = plan
        self.sha = fingerprint

    def argv(self):
        p = self.p
        cmd = ["python3", "-B", p["node_script"], "serve", "--plan", p["node_plan"], "--sha256", self.sha]
        if p["scope"] == "loopback":
            return [sys.executable, *cmd[1:]]
        return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
                "--", p["ssh_alias"], shlex.join(cmd)]

    @contextmanager
    def stream(self, msg):
        env = {k: v for k, v in os.environ.items() if k not in
               {"GALATEA_DRIVE_BEARER", "GALATEA_VAST_OBSERVER", "GOOGLE_APPLICATION_CREDENTIALS", "VAST_API_KEY"}}
        if self.p["scope"] != "loopback":
            env.pop("CONTAINER_API_KEY", None)
        proc = subprocess.Popen(self.argv(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, env=env,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            proc.stdin.write(canonical(msg))
            proc.stdin.close()
            yield proc.stdout
            require(proc.wait(timeout=90) == 0, "rental action did not return a confirmed receipt")
        finally:
            proc.stdout.close()
            if not proc.stdin.closed:
                proc.stdin.close()
            if proc.poll() is None:
                proc.kill()
                proc.wait()

    def control(self, msg):
        with self.stream(msg) as out:
            raw = out.read(16 * 1024 * 1024 + 1)
            require(0 < len(raw) <= 16 * 1024 * 1024, "missing rental receipt")
        return json.loads(raw)


def budget(p, size):
    transfer = size / (p["forecast_mib_per_second"] * 2**20)
    return {"bytes": size, "egress_usd_per_decimal_gb": p["egress_usd_per_gb"],
            "host_egress_usd_estimate": size / 1e9 * p["egress_usd_per_gb"],
            "transfer_seconds_estimate": transfer, "stop_seconds_estimate": p["forecast_stop_seconds"],
            "compute_usd_during_transfer_estimate": transfer / 3600 * p["host_usd_per_hour"],
            "compute_usd_during_stop_estimate": p["forecast_stop_seconds"] / 3600 * p["host_usd_per_hour"],
            "provider_billed_bytes": None, "provider_billed_usd": None}


def observe(p):
    _, _, obj = request(origin(p["scope"], "vast"), "GET", "/api/v0/instances/" + str(p["instance_id"]),
                        os.environ.get("GALATEA_VAST_OBSERVER"))
    row = obj["instances"]
    require(row["id"] == p["instance_id"], "observer returned wrong instance")
    return row.get("actual_status"), row.get("intended_status")


def check_manifest(p, m, fingerprint):
    require(set(m) == {"schema","run","instance","plan_sha256","units","files","absent","missing_required","private_copies","skipped_after_failure"}
            and m["schema"] == "galatea.return-manifest.v1" and m["plan_sha256"] == fingerprint
            and m["run"] == p["run"] and m["instance"] == p["instance_id"]
            and set(m["units"]) == set(p["units"]) and all(c is None or type(c) is int for c in m["units"].values()),
            "unbound source manifest")
    skips = {}
    for unit in p["units"]:
        failed = [q for q in p["commands"][unit].get("after", []) if m["units"][q] != 0]
        if failed:
            skips[unit] = failed
        require((m["units"][unit] is None) == bool(failed), "unit exit does not match dependencies")
    require(m["skipped_after_failure"] == skips, "wrong skipped-unit attribution")
    issued = {x["path"]: x for x in p["members"]}
    present = set()
    for row in m["files"]:
        require(set(row) == {"path","kind","unit","bytes","sha256"} and row["path"] in issued
                and row["path"] not in present, "unregistered or duplicated export")
        spec = issued[row["path"]]
        require(row["unit"] == spec["unit"] and row["kind"] == spec["kind"] and type(row["bytes"]) is int
                and row["bytes"] >= 0 and sha_value(row["sha256"]), "export does not match registration")
        present.add(row["path"])
    absent = set(issued) - present
    need = [x for x in absent if issued[x]["when"] == "always" or
            (issued[x]["when"] == "on_success" and m["units"][issued[x]["unit"]] == 0)]
    require(sorted(m["absent"]) == sorted(absent) and sorted(m["missing_required"]) == sorted(need),
            "source presence rules differ from registration")
    require([x["path"] for x in m["private_copies"]] == [x["path"] for x in p.get("private_copies", [])],
            "internal returns differ from registration")
    for x in m["private_copies"]:
        require(set(x) == {"path","sha256","bytes"} and ((x["sha256"] is None and x["bytes"] is None) or
                (sha_value(x["sha256"]) and type(x["bytes"]) is int and x["bytes"] >= 0)), "invalid internal return")
    return sorted(need), invalid_outputs(p, m)


def settle(p, fingerprint, directory, wait, preserved=None):
    now = time.time
    until = time.monotonic() + wait
    interval = 0.02 if p["scope"] == "loopback" else 5
    journal = directory / "return.json"
    s = read(journal) if journal.exists() else {"plan_sha256": fingerprint, "instance": p["instance_id"],
            "transfer_started": None, "host_payload_bytes_read": 0}
    require(s["plan_sha256"] == fingerprint and s["instance"] == p["instance_id"], "different relay journal")
    def business_rc():
        return 0 if all(v == 0 for v in s["manifest"]["units"].values()) else 3

    if (s.get("status") == "STOPPED_CONFIRMED" and s.get("stopped_observed") and
            s.get("actual_status") == s.get("intended_status") == "stopped" and s.get("remote_verification")):
        return business_rc()
    if s.get("stopped_observed") and (s.get("actual_status"), s.get("intended_status")) != ("stopped", "stopped"):
        s["prior_unconfirmed_observation"] = {k: s.get(k) for k in ("actual_status","intended_status","stopped_observed",
                                                                  "stop_seconds_until_confirmed","stop_compute_usd_estimate")}
        for key in ("stopped_observed", "stop_seconds_until_confirmed", "stop_compute_usd_estimate"):
            s[key] = None

    def save():
        atomic(journal, s)
    node = Rental(p, fingerprint)
    def finish_stop(reconcile=False):
        while True:
            actual, intended = observe(p)
            s["actual_status"], s["intended_status"] = actual, intended
            if reconcile and actual == intended == "running" and s.get("stop_ack") is None and s.get("stop_message"):
                reconcile = False
                try:
                    response = node.control(s["stop_message"])
                    s["stop_ack"] = response.get("request_accepted")
                except (OSError, ReturnError, ValueError, subprocess.SubprocessError):
                    s["stop_ack"] = None
                save()
                continue  # The observed running state predates the recovered dispatch.
            if actual == intended == "stopped":
                if not s.get("stopped_observed"):
                    s["stopped_observed"] = now()
                    s["stop_seconds_until_confirmed"] = s["stopped_observed"] - s["stop_requested"]
                    s["stop_compute_usd_estimate"] = s["stop_seconds_until_confirmed"] / 3600 * p["host_usd_per_hour"]
                s["status"] = "STOPPED_CONFIRMED"
                save()
                return business_rc()
            if s.get("stop_ack") is False:
                s["status"] = "STOP_REFUSED_INSTANCE_RETAINED"
                save()
                return 4
            s["status"] = "STOP_REQUESTED_STATUS_PENDING"
            save()
            if time.monotonic() >= until:
                return 4
            time.sleep(interval)
    # Reconcile the same receipt. The instance makes at most one provider request.
    if s.get("stop_requested"):
        return finish_stop(reconcile=True)
    while True:
        m = node.control({"action": "manifest"})
        if not m.get("pending"):
            break
        s["status"] = "WAITING_FOR_REGISTERED_UNITS"
        save()
        if time.monotonic() >= until:
            return 4
        time.sleep(interval)
    missing, invalid = check_manifest(p, m, fingerprint)
    msha = digest(canonical(m))
    if "manifest" in s:
        require(s["manifest"] == m, "sealed source changed on resume")
    s["manifest"], s["manifest_sha256"] = m, msha
    if s["transfer_started"] is None:
        s["transfer_started"] = now()
    s["status"] = "TRANSFERRING"
    s["budget"] = budget(p, sum(r["bytes"] for r in m["files"]))
    save()
    drive = Drive(p["scope"])
    if "ids" not in s:
        s["ids"] = drive.ids(len(m["files"]) + 2)  # folder, each member, portable manifest
        save()
    folder, *ids = s["ids"]
    drive.folder(folder, p["drive_parent"], p["run"] + "-" + msha[:16])
    items = [dict(r, id=ids[i], name=f"{i:05d}-" + Path(r["path"]).name) for i, r in enumerate(m["files"])]
    exported = {k: v for k, v in m.items() if k != "private_copies"}
    archive = canonical({"source": exported, "source_sha256": digest(canonical(exported)),
                         "lease_manifest_sha256": msha, "folder": folder, "objects": items})
    index = {"id": ids[-1], "name": "return-manifest.json", "bytes": len(archive), "sha256": digest(archive)}
    for item in items:
        if drive.metadata(item["id"]) is None:
            h = hashlib.sha256()
            count = 0
            # Only one member is spooled, on the trusted machine; never a disk file on the rental.
            with tempfile.TemporaryFile(dir=directory) as local:
                try:
                    with node.stream({"action": "file", "manifest": msha, "path": item["path"]}) as src:
                        for block in iter(lambda: src.read(1024 * 1024), b""):
                            count += len(block)
                            h.update(block)
                            local.write(block)
                finally:
                    s["host_payload_bytes_read"] += count
                    s["host_egress_usd_estimate"] = s["host_payload_bytes_read"] / 1e9 * p["egress_usd_per_gb"]
                    save()
                require(count == item["bytes"] and h.hexdigest() == item["sha256"], "source stream mismatch")
                local.seek(0)
                drive.upload(item, folder, local)
    drive.upload(index, folder, io.BytesIO(archive))
    verified = []
    for item in [*items, index]:
        require(drive.verify(item, folder), "missing remote object")
        verified.append({"id": item["id"], "bytes": item["bytes"], "sha256": item["sha256"]})
    by_path = {item["path"]: item for item in items}
    proofs = {}
    for spec in p["members"]:
        link = spec.get("sha_from")
        if not link or spec["path"] not in by_path:
            continue
        path = link["receipt"]
        if path in by_path and path not in proofs:
            proofs[path] = drive.receipt_bytes(by_path[path])
        if path not in proofs or witnessed_digest(proofs[path], link["keys"]) != by_path[spec["path"]]["sha256"]:
            invalid.append(spec["path"])
    drive.private(folder)
    drive.private(p["drive_parent"])
    s["remote_verification"] = {"method": "Drive v3 files.get alt=media SHA-256", "folder": folder,
                                 "manifest_id": index["id"], "files": verified, "verified_at": now()}
    s["transfer_seconds"] = s["remote_verification"]["verified_at"] - s["transfer_started"]
    s["transfer_compute_usd_estimate"] = s["transfer_seconds"] / 3600 * p["host_usd_per_hour"]
    s["status"] = "REMOTE_BYTES_VERIFIED"
    save()
    local_needed = invalid_internal(p, m)
    for spec, row in zip(p.get("private_copies", []), m["private_copies"]):
        needed = spec["when"] == "always" or spec["when"] == "on_success" and m["units"][spec["unit"]] == 0
        if row["sha256"] is None and not needed:
            continue
        dest = safe_file(preserved, spec["trusted_relative"]) if preserved else None
        if not (row["sha256"] and dest and dest.is_file() and dest.stat().st_size == row["bytes"]
                and file_sha(dest) == row["sha256"]):
            local_needed.append(spec["path"])
    local_needed = sorted(set(local_needed))
    s["internal_copies_unconfirmed"] = local_needed
    if local_needed:
        s["status"] = "APPROVED_EXPORT_VERIFIED_INTERNAL_RETURN_PENDING"
        save()
        return 4
    if invalid:
        s["status"] = "PARTIAL_ARCHIVED_INVALID_OUTPUT"
        s["invalid_outputs"] = invalid
        save()
        return 4
    if missing:
        s["status"] = "PARTIAL_ARCHIVED_REQUIRED_OUTPUT_MISSING"
        save()
        return 4
    actual, _ = observe(p)
    require(actual == "running", "instance not observed running before self-stop")
    require(node.control({"action": "stop_ready"}) == {"ready": True, "instance": p["instance_id"]},
            "instance self-stop identity not available")
    s["stop_message"] = {"action": "stop", "instance": p["instance_id"], "manifest": msha,
                          "remote_verification": digest(canonical(s["remote_verification"]))}
    s["stop_requested"], s["status"] = now(), "STOP_OUTCOME_PENDING"
    save()
    try:
        response = node.control(s["stop_message"])
        s["stop_ack"] = response.get("request_accepted")
    except (OSError, ReturnError, ValueError, subprocess.SubprocessError):
        s["stop_ack"] = None
    save()
    return finish_stop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("budget", "settle"))
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--state", type=Path)
    parser.add_argument("--preserved-root", type=Path, help="trusted location of separately returned numerical originals")
    parser.add_argument("--bytes", type=int)
    parser.add_argument("--wait-seconds", type=int, default=1200)
    a = parser.parse_args()
    p = load_plan(a.plan, a.sha256)
    if a.action == "budget":
        require(a.bytes is not None and a.bytes >= 0, "supply planned output bytes")
        print(json.dumps(budget(p, a.bytes)))
        return 0
    require(a.state and a.wait_seconds >= 0, "supply private relay journal")
    # A physical relay runs outside every rental. Its Drive and observer grants stay here.
    if p["scope"] == "physical":
        require(not os.environ.get("CONTAINER_ID") and not os.environ.get("CONTAINER_API_KEY"),
                "trusted relay must not run on a rental")
    with exclusive(a.state):
        try:
            return settle(p, a.sha256, a.state, a.wait_seconds, a.preserved_root)
        except (ReturnError, OSError, ValueError, KeyError, TypeError, ImportError, subprocess.SubprocessError) as e:
            reason = str(e) if isinstance(e, ReturnError) else type(e).__name__
            atomic(a.state / "last-error.json", {"error": reason, "time": time.time()})
            raise


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ReturnError, OSError, ValueError, KeyError, TypeError, ImportError, subprocess.SubprocessError) as error:
        print(str(error) if isinstance(error, ReturnError) else type(error).__name__, file=sys.stderr)
        sys.exit(4)
