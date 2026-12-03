"""Read both signed synthetic control fixtures with the frozen and revised expert release readers."""
import argparse
from hashlib import file_digest, sha256
import importlib.util
import json
from pathlib import Path
import tarfile

from expert_evidence import utc_time, verify_release

PREVIOUS_READER = "a58a963c669a21fa40391de615e58ce11a2268a82d64b0bfe5b84b5ba96e10af"
CONTROL_REPORT = "c1dd759f83552dedd79167007ca32824af2821ab2042e3062f01d285f4457699"


def file_sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def must_reject(callback, reason):
    try:
        callback()
    except ValueError as exc:
        if reason not in str(exc):
            raise
    else:
        raise AssertionError(f"unexpected acceptance: {reason}")


def check_controls(controls, previous):
    original = controls / "clock-compatibility.json"
    assert file_sha(original) == CONTROL_REPORT and file_sha(previous) == PREVIOUS_READER
    old_spec = importlib.util.spec_from_file_location("frozen_expert_evidence", previous)
    old = importlib.util.module_from_spec(old_spec)
    old_spec.loader.exec_module(old)
    inputs = json.loads(original.read_bytes())
    cases = [
        ("different_cid.json", "different_cid-release.json", "different container"),
        ("different_lease.json", "different_lease-release.json", "detached"),
        ("clearance.json", "inconsistent_alias.json", "this reservation"),
        ("clearance.json", "wrong_archive.json", "this reservation"),
        ("clearance.json", "wrong_reserved_hash.json", "this reservation"),
        ("clearance.json", "wrong_actor.json", "invalid independent Windows release"),
        ("clearance.json", "wrong_release_time.json", "invalid independent Windows release"),
    ]
    receipt = {}
    for arm in ("stock", "repair"):
        directory = controls / arm / "control"
        pins = inputs[arm]["physical_reader"]
        tar_path = directory / "raw-return.tar"
        clear = directory / "clearance.json"
        release = directory / "released.json"
        assert file_sha(tar_path) == pins["tar_sha256"] and file_sha(release) == pins["released_sha256"]
        assert file_sha(clear) == pins["clearance_sha256"]
        with tarfile.open(tar_path, "r:") as tar:
            lease_bytes = tar.extractfile("lease-pinned.json").read()
            cid = json.load(tar.extractfile("stages/wave/cid.json"))["cid"]
        lease_sha = sha256(lease_bytes).hexdigest()
        assert lease_sha == pins["lease_sha256"] and cid == pins["first_tar_cid"]
        lease = json.loads(lease_bytes)

        def verify(reader, clear, release):
            return reader(lease, lease_sha, cid, (clear, release, file_sha(release)), pins["tar_sha256"])

        must_reject(lambda: verify(old.verify_release, clear, release), "invalid independent Windows release")
        accepted = verify(verify_release, clear, release)
        assert accepted["utc"] == pins["actual_windows_release_utc"]
        assert accepted["spark_clearance_utc"] == pins["spark_clearance_utc"]
        difference = utc_time(accepted["spark_clearance_utc"]) - utc_time(accepted["utc"])
        assert difference.total_seconds() == 12
        for clearance_name, release_name, reason in cases:
            must_reject(lambda: verify(verify_release, directory / clearance_name, directory / release_name), reason)
        receipt[arm] = {"old_rejected": True, "accepted": accepted, "dashboard_difference_seconds": 12,
                        "rejected_controls": [r for _, r, _ in cases]}
    return {"scope": "Independent synthetic controls. Separate device and ledger clocks. No model requests.",
            "control_report_sha256": CONTROL_REPORT, "previous_reader_sha256": PREVIOUS_READER, "arms": receipt}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("controls", "previous-reader", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = check_controls(args.controls, args.previous_reader)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
