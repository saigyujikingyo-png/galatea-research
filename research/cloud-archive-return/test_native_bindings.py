"""Exercise plan issuance against the actual signed pilot and speech source, without loading weights."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import zipfile

from common import atomic, file_sha, read

HERE = Path(__file__).resolve().parent


def run(args, expected=0):
    out = subprocess.run([sys.executable, "-B", *map(str, args)], capture_output=True, timeout=30,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert out.returncode == expected, (out.returncode, expected, out.stderr[-160:])
    return out.stdout.decode().strip()


def member(unit, path, kind="receipt", when="on_success", link=None):
    source = {"receipt":"approved-numeric-receipt", "log":"approved-workload-log", "weight":"training-output"}[kind]
    row = dict(unit=unit, path=path, kind=kind, when=when, source=source)
    if link:
        row["sha_from"] = {"receipt": link[0], "keys": link[1]}
    return row


def step(unit, local, remote, args, after=()):
    interpreter = "/bin/bash" if local.suffix == ".sh" else "/opt/venv/bin/python3"
    prefix = [interpreter] if local.suffix == ".sh" else [interpreter, "-B"]
    return dict(unit=unit, source_copy=str(local), entry_index=len(prefix), cwd="/workspace/release",
                entry_sha256=file_sha(local), argv=[*prefix, remote, *args], after=list(after))


def issue_profile(out, name, jobs, members, private=()):
    # The fictional addresses, rates and paths are fixtures. No physical RPC is made.
    p = out / name
    p.mkdir()
    recipe = dict(schema="galatea.cloud-return.v1", scope="physical", profile=name, run="dry-" + name,
                  instance_id=1, drive_parent="replace-private-folder", ssh_alias="replace-rental",
                  root="/workspace/output", node_state="/workspace/return-state",
                  node_script="/opt/return/rental.py", node_plan="/opt/return/" + name + ".json",
                  host_usd_per_hour=1, egress_usd_per_gb=.01, forecast_mib_per_second=15,
                  forecast_stop_seconds=20, business=jobs, units=[j["unit"] for j in jobs], members=members, private_copies=list(private))
    atomic(p / "recipe.json", recipe)
    base = [HERE / "issue.py", "--recipe", p / "recipe.json", "--out", p / "plan.json", "--launchers", p / "wrap"]
    fingerprint = run(base)
    assert fingerprint == file_sha(p / "plan.json")
    for job in jobs:
        words = shlex.split((p / "wrap" / (job["unit"] + ".sh")).read_text().splitlines()[1])
        assert words[:3] == ["exec", "python3", "-B"] and words[words.index("--") + 1:] == job["argv"]
    # Reissuing a changed / incomplete real-profile order to a fresh path must fail before it writes.
    broken = dict(recipe, members=[])
    atomic(p / "invalid.json", broken)
    run([HERE / "issue.py","--recipe",p / "invalid.json","--out",p / "invalid-plan.json"], 4)
    assert not (p / "invalid-plan.json").exists()
    return {"issued_sha256": fingerprint, "units": [j["unit"] for j in jobs],
            "native_files": {j["unit"]:j["entry_sha256"] for j in jobs}, "empty_business_rejected": True}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pilot-zip", required=True, type=Path)
    p.add_argument("--pilot-sha256", required=True)
    p.add_argument("--voice-fit", required=True, type=Path)
    p.add_argument("--voice-gate", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    assert file_sha(a.pilot_zip) == a.pilot_sha256
    names = ["channels/pilot_capture.py", "channels/pilot_readback.py", "channels/sender_warmup.py", "tools/expert_vjp.py"]
    with zipfile.ZipFile(a.pilot_zip) as archive:
        orig = {}
        for name in names:
            path = a.out / "origin" / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(archive.read(name))
            orig[path.name] = path
    jobs, files = [], []
    for role in ("source", "receiver"):
        local = orig["pilot_capture.py"]
        jobs.append(step(role,local,"/workspace/release/channels/pilot_capture.py",
                         ["--model","/models/gemma","--role",role,"--run","fixture","--train","inputs/train-raw.zip",
                          "--pilot","inputs/pilot-01.json","--out","/workspace/output/" + role + "/capture"]))
        files += [member(role,role+"/capture/complete.json"),member(role,role+"/capture/failed.json",when="if_present")]
    jobs.append(step("expert",orig["expert_vjp.py"],"/workspace/release/tools/expert_vjp.py",
                     ["--shard","/models/gemma/shard.safetensors","--decoder","tools/reference_decoder.py",
                      "--reference","evidence/expert-cpu-01.json","--device","cuda:0","--out","/workspace/output/expert.json"]))
    files.append(member("expert","expert.json"))
    shared = ["--train","inputs/train-raw.zip","--pilot","inputs/pilot-01.json",
              "--source","/workspace/output/source/capture","--receiver","/workspace/output/receiver/capture"]
    jobs.append(step("readback",orig["pilot_readback.py"],"/workspace/release/channels/pilot_readback.py",
                     ["--assets","/models/gemma",*shared,"--out","/workspace/output/readback.json"],("source","receiver")))
    files.append(member("readback","readback.json"))
    jobs.append(step("warmup",orig["sender_warmup.py"],"/workspace/release/channels/sender_warmup.py",
                     ["--run","fixture",*shared,"--source-sha256","@sha256:source/capture/complete.json",
                      "--receiver-sha256","@sha256:receiver/capture/complete.json","--device","cpu",
                      "--out","/workspace/output/warm"],("source","receiver","readback")))
    files += [member("warmup","warm/result.json"),
              member("warmup","warm/sender-update.pt","weight",link=("warm/result.json",["sha256"]))]
    pilot = issue_profile(a.out,"gemma-first",jobs,files)
    fit_argv = ["fit","--train","/input/train","--plan","/input/plan","--master","/input/master",
                "--base","/models/base","--assets","/assets","--out","/workspace/output/fit",
                "--plan-sha","1"*64,"--code-sha","2"*64,"--release-sha256","3"*64,"--max-seconds","60"]
    speech_jobs = [step("fit",a.voice_fit,"/workspace/release/ja_trial_train.py",fit_argv),
                   step("gate",a.voice_gate,"/workspace/release/run-gpu.sh",[],("fit",))]
    speech_members = [member("fit","fit/complete.json"),member("fit","fit/failure.json",when="if_present"),
                      member("fit","fit/lora-ja/model.safetensors","weight",
                             link=("fit/complete.json",["arms","lora-ja","checkpoint_sha256"]))]
    speech_members.append(member("gate","gate/render-complete.json"))
    private = [dict(path="gate/"+name, trusted_relative="gate/"+name, unit="gate", when="on_success")
               for name in ("asr-zhen.jsonl","asr-ja.jsonl")]
    voice = issue_profile(a.out,"voice",speech_jobs,speech_members,private)
    help_text = run([a.voice_fit,"fit","--help"])
    assert "--max-seconds" in help_text and "--release-sha256" in help_text
    run([a.voice_fit,"fit","--unknown-fixture-argument"],2)
    atomic(a.out / "result.json", {"pilot_zip_sha256":a.pilot_sha256,"gemma":pilot,"voice":voice,
           "real_voice_parser_exit_codes":[0,2],"provider_requests":0,"models_loaded":0,
           "example_paths_and_arguments":"illustrative; register actual complete per-lease inventory"})


if __name__ == "__main__":
    main()
