"""Recover the same stop dispatch offline and check the original stale status counterexample."""
import argparse
import json
import shutil
import os
from pathlib import Path
from unittest.mock import patch

from common import ReturnError, atomic, canonical, file_sha, read
import relay
from recall import restore
from test_loopback import run_case, Handler, Store, ThreadingHTTPServer, threading, FIXTURE_DRIVE, FIXTURE_INSTANCE, FIXTURE_OBSERVER


def check(root):
    root.mkdir(parents=True, exist_ok=False)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.base = f"http://127.0.0.1:{server.server_port}"
    server.db = Store()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        return exercise(root, server)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def exercise(root, server):
    folder = root / "case"
    run_case(folder, "success", server)
    plan = read(folder / "plan.json")
    sha = file_sha(folder / "plan.json")
    valid = read(folder / "relay" / "return.json")
    rejected = []
    for mutation in ("extra", "omit", "misattribute"):
        raw = canonical(valid["manifest"])
        bad = json.loads(raw)
        if mutation == "extra":
            bad["files"].append(dict(bad["files"][0], path="new.wav"))
        elif mutation == "omit":
            bad["files"].pop()
        else:
            bad["files"][0]["unit"] = "unknown"
        try:
            relay.check_manifest(plan, bad, sha)
        except ReturnError:
            rejected.append(mutation)
    assert len(rejected) == 3
    env = dict(CONTAINER_ID="101", CONTAINER_API_KEY=FIXTURE_INSTANCE, GALATEA_LOOPBACK=server.base,
               GALATEA_DRIVE_BEARER=FIXTURE_DRIVE, GALATEA_VAST_OBSERVER=FIXTURE_OBSERVER)
    node = Path(plan["node_state"]) / plan["run"]
    # Simulate transport loss before dispatch in a fresh synthetic journal and rental state.
    # A copy is used so the completed first-run evidence remains available.
    copied_node = root / "rental-copy"
    shutil.copytree(node, copied_node / plan["run"], ignore=shutil.ignore_patterns("stop-*"))
    copied = read(folder / "plan.json")
    copied["node_state"] = str(copied_node)
    copied["node_plan"] = str(root / "copied-plan.json")
    atomic(root / "copied-plan.json",copied)
    sha2=file_sha(root / "copied-plan.json")
    for f in (copied_node / plan["run"]).glob("*/ended.json"):
        row = read(f)
        row["plan"] = sha2
        atomic(f,row)
    (copied_node / plan["run"] / "manifest.json").rename(copied_node / plan["run"] / "fixture-original-manifest.json")
    # Complete a new, independent simulated lease and drop its one stop RPC before it reaches the node.
    state = root / "lost-dispatch"
    state.mkdir()
    server.db.actual, server.db.stops = "running", 0
    original = relay.Rental.control
    def drop_first(self, message):
        if message["action"] == "stop":
            raise ReturnError("synthetic SSH closed before dispatch")
        return original(self,message)
    with patch.dict(os.environ,env):
        dest = root / "trusted-restore"
        assert restore(plan,sha,valid,dest)["restored_or_already_matching"] == len(valid["manifest"]["files"])
        assert restore(plan,sha,valid,dest)["lease_status"] == "STOPPED_CONFIRMED"
        assert not (dest / "unregistered.wav").exists()
        (dest / "model.safetensors").write_bytes(b"preexisting unrelated output")
        try:
            restore(plan,sha,valid,dest)
        except ReturnError:
            pass
        else:
            raise AssertionError("nonmatching local output accepted")
        assert (dest / "model.safetensors").read_bytes() == b"preexisting unrelated output"
        with patch.object(relay.Rental,"control",drop_first):
            assert relay.settle(copied,sha2,state,0) == 4
        assert server.db.stops == 0 and read(state / "return.json")["stop_ack"] is None
        assert relay.settle(copied,sha2,state,0) == 0 and server.db.stops == 1
        # The off-host terminal once recorded must not stop a subsequently restarted lease.
        server.db.actual = "running"
        assert relay.settle(copied,sha2,state,0) == 0 and server.db.stops == 1
        # A legacy acknowledgement which treated exited/running as stopped has no observation coverage.
        j = read(state / "return.json")
        j.update(actual_status="exited",intended_status="running",stopped_observed=20,stop_seconds_until_confirmed=10)
        atomic(state / "return.json",j)
        server.db.mode, server.db.actual = "exited_running","exited"
        assert relay.settle(copied,sha2,state,0) == 4 and read(state / "return.json")["stopped_observed"] is None
        server.db.mode, server.db.actual = "", "stopped"
        assert relay.settle(copied,sha2,state,0) == 0
        fresh=read(state/"return.json")
        assert fresh["stopped_observed"]>20 and fresh["prior_unconfirmed_observation"]["stopped_observed"]==20
    return {"scope":"synthetic-localhost","tampered_manifests_refused":rejected,"lost_before_dispatch_puts":1,
            "subsequent_restart_additional_puts":0,"restored_same_files":len(valid["manifest"]["files"]),
            "local_conflict_preserved":True,"old_exited_running_passed":False,
            "new_observed_stop_had_fresh_timestamp":True}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, required=True)
    a=parser.parse_args()
    atomic(a.evidence / "result.json",check(a.evidence))
