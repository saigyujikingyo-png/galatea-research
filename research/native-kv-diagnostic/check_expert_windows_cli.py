"""Drive the actual scorer CLI with its original eight-row CPU inputs and the Windows audit wire format."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from unittest.mock import patch

from check_expert_pair import pack
from expert_windows_audit import TOOL
from expert_prefix import WITNESS_TOOL
from check_expert_prefix import load_tool, run_tool
from score_expert_pair import __file__ as SCORER


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def run(args, root):
    assert sha(args.tool.read_bytes()) == TOOL["sha256"]
    spec = importlib.util.spec_from_file_location("custodian_audit", args.tool)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    previous = "2026-12-01T23:40:00.0000001Z RELEASED | synthetic predecessor | Spark B | earlier"
    witness_path=args.prefix_tool or args.tool.parent / "ledger-prefix-witness-v2/tool/ledger_prefix_witness.py"
    witness_tool=load_tool(witness_path,WITNESS_TOOL["sha256"])
    previous_n = 98
    lines = [""] * (previous_n - 1) + [previous]
    lines[95]="2026-12-01T23:35:00Z RESERVED until 2026-12-01T23:55:00Z | earlier hold | Spark B | earlier"
    def snapshot():
        return ("\r\n".join(lines) + "\r\n").encode()
    first_release = None
    prior_audit = None
    cli = [sys.executable, "-B", str(Path(SCORER).resolve()), "--reader", str(args.reader), "--device", str(args.device)]
    for arm in ("stock", "repair"):
        archive = root / (arm + ".tar")
        tar_sha, (clearance, release, _), first_release = pack(args.fixture, archive, arm, prior=first_release)
        with tarfile.open(archive, "r:") as tar:
            booked = json.load(tar.extractfile("lease-pinned.json"))
        ended = json.loads(release.read_bytes())
        booked.update(state="RESERVED", previous_number=previous_n, previous_row_sha256=sha(previous.encode()))
        for original in (booked, ended):
            before = snapshot()
            lines.extend([""] * (original["number"] - len(lines) - 1))
            lines.append(original["row"])
            original.update(book_before_sha256=sha(before), book_after_sha256=sha(snapshot()))
        previous_n, previous = ended["number"], ended["row"]
        book_path = root / ("synthetic-cut-" + arm)
        book_path.write_bytes(snapshot())
        booked_path = root / ("BOOKED-" + arm + ".json")
        booked_path.write_bytes(json.dumps(booked, sort_keys=True).encode())
        release.write_bytes(json.dumps(ended, sort_keys=True).encode())
        audit = root / ("owner-" + arm + ".json")
        argv = [str(args.tool), "--book", str(book_path), "--ticket", booked["ticket"], "--role", "B",
                "--booked", str(booked_path), "--released", str(release), "--out", str(audit),
                "--clearance-sha", sha(clearance.read_bytes()), "--first-tar-sha", tar_sha]
        if prior_audit:
            argv.extend(["--prior-audit", str(prior_audit)])
        # Only the Windows file handle is substituted. No device or production ledger is opened.
        def synthetic_open(path):
            assert Path(path) == book_path
            return book_path.read_bytes(), "2026-12-02T02:00:00Z"
        with patch.object(tool, "read_locked", synthetic_open), patch.object(sys, "argv", argv):
            try:
                tool.main()
            except SystemExit as e:
                if e.code != 0:
                    raise
            else:
                raise AssertionError("the pinned owner program did not report its exit")
        prior_audit = audit
        opening = root / ("open-before-" + arm + ".json")
        target=json.loads(audit.read_bytes())["reservation"]
        pre=root/(arm+"-before.synthetic")
        pre.write_bytes(snapshot()[:target["book_before_bytes"]])
        run_tool(witness_tool,snapshot(),["--book",book_path,"--target-line",target["number"],"--label",arm,
                                         "--before-snapshot",pre,"--out",opening])
        cli.extend(["--" + arm + "-open-before", str(opening), "--" + arm + "-open-before-sha256", sha(opening.read_bytes())])
        for suffix, value in (("", archive), ("-sha256", tar_sha), ("-clearance", clearance), ("-release", release),
                              ("-release-sha256", sha(release.read_bytes())), ("-booked", booked_path),
                              ("-ledger-audit", audit), ("-ledger-audit-sha256", sha(audit.read_bytes()))):
            cli.extend(["--" + arm + suffix, str(value)])

    def execute(command, suffix):
        out = root / ("score-" + suffix + ".json")
        subprocess.run([*command, "--out", str(out)], check=True, cwd=root)
        result = json.loads(out.read_bytes())
        return {"disposition": result["window_disposition"], "verified_arms": sorted(result["windows_book_checked"]),
                "prefix_verified": result["windows_owner_prefix_verified"], "pending": result["pending_evidence"],
                "original_rows": {k: len(result[k]["rows"]) for k in ("stock","repair")}}
    full = execute(cli, "complete")
    assert full["disposition"] == "synthetic_paired_support_on_registered_question_in_separate_windows"
    assert full["verified_arms"] == ["repair", "stock"] and full["prefix_verified"] is True
    pin_index = cli.index("--repair-ledger-audit-sha256")
    partial = execute(cli[:pin_index] + cli[pin_index+2:], "without-independent-repair-pin")
    assert partial["disposition"] == "pending_windows_book_coverage" and partial["verified_arms"] == ["stock"]
    assert partial["original_rows"] == full["original_rows"] == {"stock": 8, "repair": 8}
    prefix_index = cli.index("--repair-open-before-sha256")
    no_open = execute(cli[:prefix_index] + cli[prefix_index+2:], "without-independent-open-before-pin")
    assert no_open["disposition"] == "pending_windows_book_prefix" and no_open["original_rows"] == full["original_rows"]
    return {"scope": "synthetic file handle; pinned owner audit and original score CLI", "without_open_before": no_open,
            "two_cuts": full, "without_repair_pin": partial, "device_requests": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("tool", "reader", "device", "fixture", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--prefix-tool",type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="expert-audit-cli-") as tmp:
        receipt = run(args, Path(tmp))
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, sort_keys=True, indent=2)
        stream.write("\n")
