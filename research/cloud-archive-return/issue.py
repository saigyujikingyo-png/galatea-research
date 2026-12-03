"""Freeze original native argv, artifact registration, device identity and budget on the trusted host."""
import argparse
import os
import re
import shlex
from pathlib import Path
import sys

from common import ReturnError, canonical, digest, file_sha, name, read, require, sha_value, validate_plan

NATIVE = {
    "gemma-first": {"pilot_capture.py", "expert_vjp.py", "pilot_readback.py", "sender_warmup.py"},
    "voice": {"ja_trial_train.py", "ja_trial_eval.py", "run-gpu.sh", "trilingual.py"},
    "gemma-operator": {"cloud_operator.py", "pair.py"},
}


def native_command(argv, index, filename):
    """The named source must be the entry executed by the interpreter."""
    require(isinstance(index, int) and 0 < index < len(argv), "wrong entry index")
    require(argv[index].startswith("/") and Path(argv[index]).name == filename, "use absolute rental entry path")
    prefix = list(argv[:index])
    if Path(prefix[0]).name == "timeout":
        prefix.pop(0)
        while prefix and re.fullmatch(r"--(?:signal=TERM|kill-after=[1-9][0-9]*[smh]?)", prefix[0]):
            prefix.pop(0)
        require(prefix and re.fullmatch(r"[1-9][0-9]*[smh]?", prefix.pop(0)), "invalid timeout wrapper")
    require(prefix, "native interpreter missing")
    interpreter = Path(prefix.pop(0)).name
    if filename.endswith(".py"):
        require(re.fullmatch(r"python(?:3(?:\.\d+)?)?", interpreter) and
                all(a in ("-B", "-u", "-I") for a in prefix), "unexpected Python entry")
    else:
        require(interpreter in ("sh", "bash") and not prefix, "unexpected shell entry")
    if filename == "ja_trial_train.py":
        require(argv[index + 1:index + 2] == ["fit"], "register the real fit subcommand")


def require_outputs(profile, unit, leaf, members, internal):
    if profile == "fixture":
        return
    required = [m for m in members if m["unit"] == unit and m["when"] in ("on_success", "always")]
    names = {Path(m["path"]).name for m in required if m["kind"] == "receipt"}
    weights = {Path(m["path"]).name for m in required if m["kind"] == "weight"}
    require(names, "register the native terminal or numerical result for each business unit")
    if leaf == "pilot_capture.py":
        require("complete.json" in names, "native capture complete.json missing")
    if leaf in ("sender_warmup.py", "ja_trial_train.py"):
        require(all(m.get("sha_from") or m.get("expected_sha256") for m in members
                    if m["unit"] == unit and m["kind"] == "weight"), "bind each weight to its original digest")
    if leaf == "sender_warmup.py":
        require("sender-update.pt" in weights and "result.json" in names, "sender update or native result missing")
    if leaf == "ja_trial_train.py":
        require("complete.json" in names and "model.safetensors" in weights, "native voice fit return missing")
    if leaf == "run-gpu.sh":
        private = {Path(m["path"]).name for m in internal if m["unit"] == unit and
                   m["when"] in ("on_success", "always")}
        require("render-complete.json" in names and {"asr-zhen.jsonl", "asr-ja.jsonl"} <= private,
                "register the count receipt and retain both raw recognition results internally")
        require(not any(m["unit"] == unit and (Path(m["path"]).name.startswith(("asr", "items-")) or
                        Path(m["path"]).name == "rendered.jsonl") for m in members),
                "raw trilingual recognition or item details belong on the trusted internal path")


def issue(recipe, out, launchers=None):
    spec = read(recipe)
    profile = spec.pop("profile")
    steps = spec.pop("business")
    require(profile in NATIVE or profile == "fixture" and spec["scope"] == "loopback", "unknown original entry profile")
    require(spec["scope"] == "loopback" or profile in NATIVE, "fixture cannot bind a rental")
    native_names = []
    spec["commands"] = {}
    for s in steps:
        unit = s["unit"]
        require(name(unit) and unit not in spec["commands"], "duplicate business unit")
        argv = s["argv"]
        require(isinstance(argv, list) and all(isinstance(v, str) and v and "\x00" not in v for v in argv),
                "bad original argv")
        require(not any(any(k in v.lower() for k in ("--api-key", "access_token=", "authorization: bearer", "-----begin"))
                        for v in argv), "credential-bearing command refused")
        local = (recipe.parent / s["source_copy"]).resolve(strict=True)
        require(sha_value(s["entry_sha256"]) and file_sha(local) == s["entry_sha256"], "issued business source mismatch")
        if profile != "fixture":
            native_command(argv, s["entry_index"], local.name)
        entry = argv[s["entry_index"]]
        require(Path(entry).name == local.name and (profile == "fixture" or local.name in NATIVE[profile]),
                "wrap the approved foreground entry itself")
        require_outputs(profile, unit, local.name, spec["members"], spec.get("private_copies", []))
        if profile == "gemma-first" and local.name == "pilot_capture.py":
            native_names.append("capture:" + argv[argv.index("--role") + 1])
        else:
            native_names.append(local.name)
        spec["commands"][unit] = {"entry": entry, "entry_sha256": s["entry_sha256"], "cwd": s["cwd"],
                                  "argv_sha256": digest(canonical(argv)), "after": s.get("after", []),
                                  "log": s.get("log")}
    if profile == "gemma-first":
        require({"capture:source", "capture:receiver", "pilot_readback.py", "sender_warmup.py"} <= set(native_names),
                "single-host first-pilot lease must include both GPU workers and joint CPU stages")
    spec["node_sha256"] = file_sha(Path(__file__).with_name("rental.py"))
    spec["node_files"] = {n: file_sha(Path(__file__).with_name(n)) for n in ("common.py", "wire.py")}
    validate_plan(spec)
    require(not out.exists() and (launchers is None or not launchers.exists()), "issuance output exists")
    raw = canonical(spec)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    fingerprint = digest(raw)
    if launchers is not None:
        launchers.mkdir(parents=True)
        for step in steps:
            command = ["python3", "-B", spec["node_script"], "work", "--plan", spec["node_plan"],
                       "--sha256", fingerprint, "--unit", step["unit"], "--", *step["argv"]]
            path = launchers / (step["unit"] + ".sh")
            path.write_bytes(("#!/bin/sh\nexec " + shlex.join(command) + "\n").encode())
            path.chmod(0o700)
    return spec, fingerprint


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--recipe", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--launchers", type=Path, help="new directory for the issued foreground shell wrappers")
    args = cli.parse_args()
    try:
        _, identity = issue(args.recipe, args.out, args.launchers)
        print(identity)
    except (ReturnError, OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        print(str(exc) if isinstance(exc, ReturnError) else type(exc).__name__, file=sys.stderr)
        sys.exit(4)
