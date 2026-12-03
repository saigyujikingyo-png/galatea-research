"""Build a reproducible device archive from the frozen first-block release and a committed physical tree."""
import os
import argparse
import json
from pathlib import Path, PurePosixPath
import re
import sys

from ticket import (ARM_MIN_REMAINING_SECONDS, MINIMUM_START_SECONDS, PREVIOUS_RELEASE, PREVIOUS_ROW, REQUEST_ARMS,
                    REQUEST_BUDGETS, RESERVE_BODY, RETURN_RESERVE_SECONDS, SCIENCE_TICKET,
                    TAG, WINDOW_MINUTES)

SHARED = Path(__file__).resolve().parents[1] / "native-kv-physical"
sys.path.insert(0, str(SHARED))
from pack_physical import (CEDAR, GPU, IMAGE, INPUT, KIT_MANIFEST, PNG, REFERENCE_FILES,
                           check, checked, encoded, git_bytes, record, sha, zipped)


PREVIOUS_MODEL_ISSUE = "407c2f81c525f86b145aab6c795e5b0063934b8eb9e5b01496cd4d1321b2bb3c"
SCIENCE_MANIFEST = "d642d9f41e598f3589f7d4e04fb9539afeabb07efd4ce94706852016e358b2c8"
SCIENCE_DEVICE = "36a64299184f01f34a8293adc476493b2d9a22496ea1fa9107cfb457569a5033"
SCIENCE_CONTRACT = "a42cfbff107f5b1b4d7b35d8123794ca4ca78ee6ddb1953e152c3b2be5124b1a"
SCIENCE_COMMIT = "11bef2c760f1aee12f54b02e3e2a9fd858d3ebda"
SCIENCE_TREE = "b4a9f3cea74de1b34e9f94f10e817a21fc1fcc1a"
DEVICE_FILES = {"diag_plan.py", "event.png", "native_attention.py", "native_gate.py", "trace_first_block.py",
                "trace_plan.py", "trace_wave.py", "trace_worker.py", "wave-inputs.json"}
OPERATIONS = ("operator/diagnostic_entry.py", "host/host_common.py", "host/supervisor.py", "host/worker.py")
MATCH = "dfa1ca16f19e2a366e180c3d-original"
ANCHOR = MATCH + "-first-reversed"


def regular_child(root, name):
    check(isinstance(name, str), "invalid release path")
    rel = PurePosixPath(name)
    check(rel.parts and not rel.is_absolute()
          and rel.as_posix() == name and ".." not in rel.parts, "invalid release path")
    path = root
    for part in rel.parts:
        path /= part
        check(not path.is_symlink(), f"indirect release path {name}")
    return path


def read_members(directory, table):
    raw = {}
    for name, info in table.items():
        data = checked(regular_child(directory, name), info["sha256"])
        check(type(info["bytes"]) is int and len(data) == info["bytes"], f"incorrect member size {name}")
        raw[name] = data
    return raw


def validate_order(device, book):
    questions = {row["id"]: row for row in book["questions"]}
    captures = book["capture"]
    check(len(questions) == len(book["questions"]) == 32 and len(captures) == 8, "different public book")
    row = questions[ANCHOR]
    check(row["event"] == MATCH and len(row["ids"]) == 443 and
          (row["start"], row["end"]) == (4, 389), "different signed input or token positions")
    expected = [{"index": i, "arm": arm, "event": MATCH, "source_id": ANCHOR,
                 "row_id": f"{ANCHOR}-block1-{i:02d}"} for i, arm in enumerate(REQUEST_ARMS)]
    check(device["order"] == expected, "ordered diagnostic IDs or arms differ from registration")
    return expected


def device_payload(directory, device_digest):
    manifest = checked(directory / "DEVICE.json", device_digest)
    device = json.loads(manifest)
    check(device["ticket"] == SCIENCE_TICKET and device["entry"] == "trace_wave.evaluate"
          and device["worker"] == "trace_worker.TraceWorker" and device["maximum_requests"] == len(REQUEST_ARMS)
          and device["inputs_sha256"] == INPUT and device["image_sha256"] == PNG
          and device["rpc"] == "native_trace", "different diagnostic identity")
    check(set(device["files"]) == DEVICE_FILES, "unexpected material in diagnostic payload")
    check({p.name for p in directory.iterdir()} == DEVICE_FILES | {"DEVICE.json"}, "uncatalogued device material")
    files = read_members(directory, device["files"])
    check(sha(files["wave-inputs.json"]) == INPUT and sha(files["event.png"]) == PNG, "changed physical inputs")
    order = validate_order(device, json.loads(files["wave-inputs.json"]))
    files["DEVICE.json"] = manifest
    return {"science/" + name: raw for name, raw in files.items()}, order


def verify_release(args):
    check((args.manifest_sha256, args.device_sha256, args.contract_name, args.contract_sha256) ==
          (SCIENCE_MANIFEST, SCIENCE_DEVICE, "TRACE-BLOCK.md", SCIENCE_CONTRACT), "different science release")
    manifest = json.loads(checked(args.science / "MANIFEST.json", SCIENCE_MANIFEST))
    check(manifest["science"] == SCIENCE_TICKET and manifest["revision"] == "science-r01"
          and manifest["git_commit"] == SCIENCE_COMMIT and manifest["git_tree"] == SCIENCE_TREE
          and manifest["maximum_requests"] == len(REQUEST_ARMS) and manifest["zero_updates"] is True
          and manifest["input_book_sha256"] == INPUT, "unbound science release")
    members = manifest["files"]
    check(members["device/DEVICE.json"]["sha256"] == SCIENCE_DEVICE
          and members["TRACE-BLOCK.md"]["sha256"] == SCIENCE_CONTRACT, "different reviewed device or contract")
    read_members(args.science, members)
    if args.review_evidence is None:
        return manifest, None
    review = json.loads(args.review_evidence.read_bytes())
    check(review["decision"] == "pass" and review["account"] == os.environ["GALATEA_REVIEWER_ACCOUNT"] and
          re.fullmatch(r"https://github\.com/example/project/pull/41#issuecomment-[0-9]+", review["url"])
          and re.fullmatch(r"[0-9a-f]{64}", review["body_sha256"])
          and (review["science_manifest_sha256"], review["science_device_sha256"]) ==
              (args.manifest_sha256, args.device_sha256), "review evidence belongs to another release")
    return manifest, review


def reference_material(root):
    kit = json.loads(checked(root / "kit/source-manifest.json", KIT_MANIFEST))
    files = {}
    for name, expected in REFERENCE_FILES.items():
        if name.startswith("kit/"):
            check(kit["files"][name.removeprefix("kit/")]["sha256"] == expected, "different historical observer")
            path = root / name
        else:
            path = root / "overlay" / PurePosixPath(name).name
        files[name] = checked(path, expected)
    return files


def committed_file(directory, commit, name):
    path = regular_child(directory, name)
    data = path.read_bytes()
    prefix = git_bytes(directory, "rev-parse", "--show-prefix").decode().strip()
    check(git_bytes(directory, "show", f"{commit}:{prefix}{name}") == data, f"uncommitted source {name}")
    return data


def build(args):
    here = Path(__file__).resolve().parent
    check(re.fullmatch(r"[0-9a-f]{40}", args.commit) and re.fullmatch(r"[0-9a-f]{40}", args.tree)
          and git_bytes(here, "rev-parse", args.commit + "^{tree}").decode().strip() == args.tree,
          "physical Git identity mismatch")
    for name in ("pack_diagnostic.py", "ticket.py", "diagnostic_ledger.py"):
        committed_file(here, args.commit, name)
    for name in ("pack_physical.py", "ledger_readback.py"):
        committed_file(SHARED, args.commit, name)
    manifest, review = verify_release(args)
    prior = json.loads(checked(args.model_issue, PREVIOUS_MODEL_ISSUE))
    check(prior["image"] == IMAGE and prior["model"]["revision"] == "a19cfe00be84568a6867111c9a68c9c44fdcffe6"
          and len(prior["model"]["files"]) == 10, "different frozen model or image")
    files, order = device_payload(args.science / "device", args.device_sha256)
    files.update(reference_material(args.reference))
    for name in OPERATIONS:
        files[name] = committed_file(here, args.commit, name)
    run = committed_file(here, args.commit, "RUN.md")
    issue = {
        "ticket": TAG, "issuer": "Galatea Ubuntu Root", "launcher": "Cedar", "launcher_thread": CEDAR,
        "ledger_writer": "Claude", "node": "compute-3188.example.invalid", "gpu_uuid_sha256": GPU, "image": IMAGE,
        "model": prior["model"], "previous_model_issue_sha256": PREVIOUS_MODEL_ISSUE,
        "reservation_text": RESERVE_BODY, "window_minutes": WINDOW_MINUTES, "reserve_mib": 12288,
        "minimum_start_seconds": MINIMUM_START_SECONDS, "return_reserve_seconds": RETURN_RESERVE_SECONDS,
        "arm_min_remaining_seconds": ARM_MIN_REMAINING_SECONDS, "max_requests": len(order),
        "request_budgets": REQUEST_BUDGETS, "weight_updates": 0, "input_book_sha256": INPUT,
        "science_device_sha256": args.device_sha256, "science_contract_sha256": args.contract_sha256,
        "science_manifest_sha256": args.manifest_sha256, "science_source_commit": manifest["git_commit"],
        "science_source_tree": manifest["git_tree"],
        "science_cpu_receipt_sha256": manifest["files"]["CPU-RECEIPT.json"]["sha256"],
        "minimum_previous_release_number": PREVIOUS_RELEASE, "minimum_previous_release_sha256": PREVIOUS_ROW,
        "kit_manifest_sha256": KIT_MANIFEST, "git_commit": args.commit, "git_tree": args.tree,
        "files": {name: record(raw) for name, raw in sorted(files.items())},
    }
    if review is not None:
        issue.update(science_review=review["url"], science_review_body_sha256=review["body_sha256"])
    issue_raw = encoded(issue)
    files["operator/ISSUE.json"] = issue_raw
    archive = zipped(files)
    name = TAG + ".zip"
    release = {"ticket": TAG, "archive": name, "bytes": len(archive), "members": len(files),
               "archive_sha256": sha(archive), "issue_sha256": sha(issue_raw), "run_sha256": sha(run)}
    for key in ("input_book_sha256", "science_device_sha256", "science_contract_sha256",
                "science_manifest_sha256", "science_cpu_receipt_sha256", "git_commit", "git_tree"):
        release[key] = issue[key]
    if review is not None:
        release.update(science_review=issue["science_review"], science_review_body_sha256=issue["science_review_body_sha256"])
    args.out.mkdir(mode=0o700, exist_ok=False)
    for filename, raw in ((name, archive), ("ISSUE.json", issue_raw),
                          ("wave-inputs.json", files["science/wave-inputs.json"]),
                          ("RUN.md", run), ("release.json", encoded(release))):
        dest = args.out / filename
        with dest.open("xb") as stream:
            stream.write(raw)
        checked(dest, sha(raw))
    return release


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-evidence", type=Path, help="optional independent review of this exact science release")
    for name in ("science", "reference", "model-issue", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("manifest-sha256", "device-sha256", "contract-name", "contract-sha256", "commit", "tree"):
        parser.add_argument("--" + name, required=True)
    print(json.dumps(build(parser.parse_args()), sort_keys=True))


if __name__ == "__main__":
    main()
