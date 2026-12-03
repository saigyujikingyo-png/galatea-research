"""Assemble the reviewed, zero-update Spark B ladder payload from byte-pinned sources."""
import os
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import zipfile


TAG = "native-kv-ladder-b-w01-r01"
BODY = "Native KV ladder on public inputs. One frozen engine and one physical run. Up to 208 single-token requests. Zero updates. Sole launcher Cedar. Ledger writer Claude."
CEDAR = "deployment-ebc25987700d"
IMAGE = "sha256:4ceb6c60eed291c1d179c35674bd8ece7acfd4f9abe8b9be83a6a4dcc3c70ea2"
GPU = "cb4da630878ae4bd25f497f70a7db07ef39e1149be83f3fbcac9106a38460077"
PREVIOUS_ISSUE = "805af1187b2cada5915d0ccaf91d483051697770001cfd5cc405b7e691ec1983"
SCIENCE_BASE = "ca2ae73bdbfc886874136bd630d5d16afede9f66a38268e59e1ab020e4b8009f"
SCIENCE_R02 = "9727bf050665f186670a64dfb71b0143df7763d449a436a79cad5daaf777ece4"
SCIENCE_DEVICE_R02 = "472b2741df9a16668919185be58f74684e33357db289c48c9abca9aa70db3ba9"
SCIENCE_REVISION_R02 = "ee51c812050b5c36f34dc6f5a794aaf9db6f114ecfe25194d96e4759de7454cb"
SCIENCE_SOURCE_R02 = "d89d1b1607d4d60775a702cf65bc8d536eaa1a0b"
NUMERICAL_GATE = "fd65a0b35d2df410d97eb4cd8033f4f89315179b42d9cfabac0840fbccd3f752"
LEGACY_DEVICE = "839d54564c2d153c81d9e2a72080e4ce72c6785d8f2e2164236559d6ecf3a87e"
INPUT = "d8fd3ce7002381de496333ddb8f39bf78258f52aa7e009ca54a227836278a995"
EIGHT = "9770c37a9794aedd94739b2bf140e0311cf16cf37ed0b8827b366e9e6759e879"
PNG = "25204c2e092ce3412394c5d1679ddc4a5c2618881b117239173d6acb0a9cd652"
KIT_MANIFEST = "25685c172607c86f4756c35268d53adf51e8bc29104204d37aa325b4966c9538"
SCIENCE_FILES = {"first_wave.py", "worker.py", "native_attention.py", "native_gate.py", "event.png", "wave-inputs.json"}
REFERENCE_FILES = {
    "kit/channels/pilot_worker.py": "908cc256c8d32277ba3b43f8b71df724db4e9b3ef5ef8d52889e4ec44bd14741",
    "kit/channels/pilot_inputs.py": "4e0953dbb20b434374692c223b8d74c1c53c9e12979afb382e90a198e6a4953d",
    "reference/content_native.py": "217ecfd8f33fc80febb215da0987f41aacd84744089b049d4e535261002394fe",
    "reference/fixed_o300_records.py": "568fd17163ec31134b14ab0b565276b7a226395433517bff467e6ecd018cfa33",
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n").encode()


def record(data):
    return {"bytes": len(data), "sha256": sha(data)}


def checked(path, expected):
    check(path.is_file() and not path.is_symlink(), f"missing regular file: {path}")
    data = path.read_bytes()
    check(sha(data) == expected, f"source digest mismatch: {path}")
    return data


def register_panel(data):
    check(sha(data) == INPUT, "changed public input bytes")
    panels = json.loads(data)
    captures, rows = panels["capture"], panels["questions"]
    lookup = {r["id"]: r for r in rows}
    check(len(captures) == 8 and len(rows) == len(lookup) == 32, "wrong physical input geometry")
    events = sorted({r["id"].split("-")[0] for r in rows})
    check(len(events) == 4, "wrong event count")
    selected = []
    cells = Counter()
    for j, event in enumerate(events):
        for h, order in enumerate(("original", "swapped")):
            axis = ("current", "first")[(j % 2) ^ h]
            display = ("original", "reversed")[(j // 2) ^ h]
            name = "-".join((event, order, axis, display))
            row = lookup[name]
            capture = captures[row["event"]]
            check(row["event"] == event + "-" + order and row["ids"][:389] == capture["ids"][:389],
                  f"capture prefix differs for {name}")
            selected.append(name)
            cells[order, axis, display] += 1
    digest = sha("".join(x + "\n" for x in sorted(selected)).encode())
    check(set(cells.values()) == {1} and len(cells) == 8 and digest == EIGHT, "self-feed rows differ")
    return selected


def science_payload(directory, device_sha):
    manifest = checked(directory / "DEVICE.json", device_sha)
    check(device_sha != LEGACY_DEVICE, "legacy candidate lacks self-feed and L0 gate")
    device = json.loads(manifest)
    check(device["baseline_manifest_sha256"] == SCIENCE_BASE and device["baseline_device_sha256"] == LEGACY_DEVICE,
          "science baseline differs")
    check(device["physical_observer_sha256"] == REFERENCE_FILES["kit/channels/pilot_worker.py"],
          "different physical observer")
    inputs = device["input"]
    check(inputs["blind"] == 8 and inputs["choice"] == 32 and inputs["self_feed"] == 8 and
          inputs["self_feed_ids_sha256"] == EIGHT and inputs["input_book_sha256"] == INPUT and
          inputs["offline_answer_keys"] == 0, "different registered panel")
    check(device["request_caps"] == [112, 144, 208], "different science request caps")
    table = device["files"]
    check(set(table) == SCIENCE_FILES, "science allowlist differs from reviewed member set")
    check(table["native_gate.py"]["sha256"] == NUMERICAL_GATE, "different numerical gate")
    payload = {"science/DEVICE.json": manifest}
    for name, value in table.items():
        data = checked(directory / name, value["sha256"])
        check(len(data) == value["bytes"], f"science length mismatch: {name}")
        payload["science/" + name] = data
    check(sha(payload["science/event.png"]) == PNG, "different public image")
    register_panel(payload["science/wave-inputs.json"])
    return payload


def zipped(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as out:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, (2026, 12, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100444 << 16
            out.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    raw = buffer.getvalue()
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        check(archive.testzip() is None and sorted(archive.namelist()) == sorted(files), "archive inventory")
        for name, data in files.items():
            check(archive.read(name) == data, f"archive readback: {name}")
    return raw


def git_bytes(directory, *arguments):
    return subprocess.check_output(["git", "-C", str(directory), *arguments])


def build(args):
    check(re.fullmatch(r"https://github\.com/example/project/pull/41#issuecomment-[0-9]+", args.review),
          "a verified science review reference is required")
    check(re.fullmatch("[0-9a-f]{40}", args.commit) and re.fullmatch("[0-9a-f]{40}", args.tree),
          "missing source commit/tree")
    check(args.device_sha256 == SCIENCE_DEVICE_R02 and args.contract_sha256 == SCIENCE_REVISION_R02,
          "wrong scientific revision for this window")
    code_dir = Path(__file__).resolve().parent
    tree = git_bytes(code_dir, "rev-parse", "--verify", args.commit + "^{tree}").decode().strip()
    check(tree == args.tree, "physical source commit and tree differ")
    prefix = git_bytes(code_dir, "rev-parse", "--show-prefix").decode().strip()
    def committed(name, raw):
        check(git_bytes(code_dir, "show", f"{args.commit}:{prefix}{name}") == raw,
              f"physical source differs from committed bytes: {name}")
    committed("pack_physical.py", Path(__file__).read_bytes())
    checked(args.contract, args.contract_sha256)
    science_root = args.science.parent
    manifest = json.loads(checked(science_root / "MANIFEST.json", SCIENCE_R02))
    check(manifest["source_commit"] == SCIENCE_SOURCE_R02 and manifest["device_sha256"] == args.device_sha256 and
          manifest["files"]["REVISION.md"]["sha256"] == args.contract_sha256 and
          manifest["physical_input_sha256"] == INPUT and manifest["self_feed_ids_sha256"] == EIGHT,
          "science release and physical binds differ")
    for name, fields in manifest["files"].items():
        data = checked(science_root / name, fields["sha256"])
        check(len(data) == fields["bytes"], f"science release member length: {name}")
    review = json.loads(args.review_evidence.read_bytes())
    check(review["url"] == args.review and review["account"] == os.environ["GALATEA_REVIEWER_ACCOUNT"] and
          review["science_manifest_sha256"] == SCIENCE_R02 and review["science_device_sha256"] == args.device_sha256 and
          review["decision"] == "pass" and re.fullmatch(r"[0-9a-f]{64}", review["body_sha256"]),
          "different science review evidence")
    prior = json.loads(checked(args.reference / "ISSUE.json", PREVIOUS_ISSUE))
    check(prior["image"] == IMAGE and len(prior["model"]["files"]) == 10 and
          prior["model"]["revision"] == "a19cfe00be84568a6867111c9a68c9c44fdcffe6", "different model or image")
    files = science_payload(args.science, args.device_sha256)
    kit_manifest = json.loads(checked(args.reference / "kit/source-manifest.json", KIT_MANIFEST))
    for name, digest in REFERENCE_FILES.items():
        if name.startswith("kit/"):
            rel = name.removeprefix("kit/")
            check(kit_manifest["files"][rel]["sha256"] == digest, f"historical kit digest: {rel}")
            path = args.reference / name
        else:
            path = args.reference / "overlay" / PurePosixPath(name).name
        files[name] = checked(path, digest)
    ops = json.loads(args.ops.read_bytes())
    for name, spec in ops.items():
        target = PurePosixPath(name)
        check(len(target.parts) == 2 and target.parts[0] in ("operator", "host") and
              re.fullmatch(r"[A-Za-z0-9_.-]+", target.name) and target.name not in (".", "..", "ISSUE.json")
              and name == target.as_posix() and name not in files, "invalid operational payload member")
        files[name] = checked(Path(spec["source"]), spec["sha256"])
        committed(name, files[name])
    essential = {"operator/ladder_entry.py", "host/host_common.py", "host/supervisor.py", "host/worker.py"}
    check(essential == ops.keys(), "physical payload differs from the four registered files")
    run = args.run.read_bytes()
    check(run and not args.run.is_symlink(), "missing operating instructions")
    committed("RUN.md", run)
    issue = {
        "ticket": TAG, "issuer": "Galatea Ubuntu Root", "launcher": "Cedar", "launcher_thread": CEDAR,
        "ledger_writer": "Claude", "reservation_text": BODY, "window_minutes": 45,
        "node": "compute-3188.example.invalid", "gpu_uuid_sha256": GPU, "image": IMAGE, "reserve_mib": 12288,
        "return_reserve_seconds": 90, "minimum_start_seconds": 600,
        "arm_min_remaining_seconds": {"L0": 300, "L1": 300, "L2": 300},
        "max_requests": 208, "request_budgets": {"C0": 112, "L0": 144, "L1": 176, "L2": 208},
        "weight_updates": 0, "input_book_sha256": INPUT, "self_feed_id_sha256": EIGHT,
        "science_device_sha256": args.device_sha256, "science_contract_sha256": args.contract_sha256,
        "science_review": args.review, "science_review_body_sha256": review["body_sha256"],
        "science_manifest_sha256": SCIENCE_R02, "science_source_commit": SCIENCE_SOURCE_R02,
        "kit_manifest_sha256": KIT_MANIFEST,
        "model": prior["model"], "previous_model_issue_sha256": PREVIOUS_ISSUE,
        "git_commit": args.commit, "git_tree": args.tree,
        "files": {name: record(raw) for name, raw in sorted(files.items())},
    }
    issue_raw = encoded(issue)
    files["operator/ISSUE.json"] = issue_raw
    archive_name = TAG + ".zip"
    archive = zipped(files)
    release = {
        "ticket": TAG, "archive": archive_name, "bytes": len(archive), "members": len(files),
        "archive_sha256": sha(archive), "issue_sha256": sha(issue_raw), "input_book_sha256": INPUT,
        "science_device_sha256": args.device_sha256, "science_contract_sha256": args.contract_sha256,
        "science_review": args.review, "git_commit": args.commit, "git_tree": args.tree,
        "science_manifest_sha256": SCIENCE_R02, "science_review_body_sha256": review["body_sha256"],
        "run_sha256": sha(run),
    }
    args.out.mkdir(mode=0o700, parents=False, exist_ok=False)
    for name, raw in ((archive_name, archive), ("ISSUE.json", issue_raw),
                      ("wave-inputs.json", files["science/wave-inputs.json"]), ("RUN.md", run),
                      ("release.json", encoded(release))):
        path = args.out / name
        with path.open("xb") as out:
            out.write(raw)
        checked(path, sha(raw))
    print(json.dumps(release, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("science", "contract", "reference", "ops", "out", "run", "review-evidence"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("device-sha256", "contract-sha256", "commit", "tree", "review"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    build(args)


if __name__ == "__main__":
    main()
