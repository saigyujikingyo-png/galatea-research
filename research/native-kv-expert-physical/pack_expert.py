"""Build one independent, cold expert arm from the signed diagnostic-two archive."""
import argparse
import ast
import io
import json
from pathlib import Path
from pprint import pformat
import re
import sys
import zipfile

HERE = Path(__file__).resolve().parent
PHYSICAL = HERE.parent / "native-kv-diagnostic-physical"
sys.path.insert(0, str(PHYSICAL))
from pack_diagnostic import (SCIENCE_MANIFEST, SCIENCE_DEVICE, checked, check, committed_file, device_payload,
                             encoded, git_bytes, read_members, record, sha, zipped)
from ticket import TAG as PREVIOUS_TAG, RESERVE_BODY as ORIGINAL_BODY, PREVIOUS_ROW as OLD_FLOOR

ORIGINAL_FIVE = "9147a3b6ffb239953b2e368252a6c4dbc5f596b7088eb7be2c196df540c76ae4"
IMAGE_MANIFEST = "0a2bbb6da3fb5a2580e184460f094100991e840a7d1fd39757239b3d9039cf7b"
ARG_UTILS = "c10281277fd9a90dc8b22670db4f1af53708c5caa2aefee7aa861fa579329219"
FLOOR = "e15422a9ad9487691b4e32757018fd53b3aba2a4ca87059b56656d785673745b"


def load_original(root, science):
    five = json.loads(checked(root/"FIVE.json", ORIGINAL_FIVE))
    files = read_members(root, five)
    issue = json.loads(files["ISSUE.json"])
    original = files[PREVIOUS_TAG+".zip"]
    check(issue["ticket"] == PREVIOUS_TAG and issue["git_commit"] == "acf124200417c399d4086fc610829e7ac312c9bc" and
          issue["science_manifest_sha256"] == SCIENCE_MANIFEST and issue["science_device_sha256"] == SCIENCE_DEVICE,
          "different original physical or scientific ticket")
    frozen = json.loads(checked(science/"MANIFEST.json", SCIENCE_MANIFEST))
    read_members(science, frozen["files"])
    device, _ = device_payload(science/"device", SCIENCE_DEVICE)
    with zipfile.ZipFile(io.BytesIO(original)) as archive:
        names = archive.namelist()
        check(len(names) == len(set(names)) and set(names) == set(issue["files"]) | {"operator/ISSUE.json"}
              and not archive.testzip(), "original physical member mismatch")
        prepared = {n:archive.read(n) for n in issue["files"]}
        check(archive.read("operator/ISSUE.json") == files["ISSUE.json"] and
              {n:record(raw) for n,raw in prepared.items()} == issue["files"], "wrong original deployed bytes")
    check(all(prepared[n] == raw for n,raw in device.items()) and files["wave-inputs.json"] == device["science/wave-inputs.json"],
          "original physical differs from signed scientific device/book")
    return issue, prepared


def select_profile(args, original):
    check(re.fullmatch("[a-f0-9]{64}", args.expert_manifest_sha256), "an external scientific digest is required")
    science = json.loads(checked(args.expert/"MANIFEST.json", args.expert_manifest_sha256))
    materials = read_members(args.expert, science["files"])
    module = materials["device/expert_repair.py"]
    check(science["new_device_files"] == ["device/expert_repair.py"] and science["requests_per_arm"] == 8 and
          science["inputs"]["original_device_sha256"] == SCIENCE_DEVICE and
          science["inputs"]["original_eight_input_sha256"] == original["input_book_sha256"],
          "expert release changes the signed eight-row diagnostic")
    sources = json.loads(checked(args.image_evidence/"MANIFEST.json", IMAGE_MANIFEST))
    read_members(args.image_evidence, sources["files"])
    check(len(sources["files"]) == 19 and sources["image"] == original["image"] and sources["signed_by"] == "Cedar" and
          sources["source_ticket"] == PREVIOUS_TAG and sources["owner_thread"] == original["launcher_thread"], "different Cedar evidence")
    image_files = {n.removeprefix("vllm/"):v["sha256"] for n,v in sources["files"].items() if n.startswith("vllm/")}
    origin = json.loads((args.image_evidence/"native/native-extension-origin.json").read_bytes())
    check(origin["sha256"] == sources["files"]["native/_C_stable_libtorch.abi3.so"]["sha256"] and origin["image"] == original["image"],
          "different compiled expert implementation")
    image_files[Path(origin["image_path"]).name] = origin["sha256"]
    image_files["engine/arg_utils.py"] = ARG_UTILS
    image_files["v1/engine/async_llm.py"] = "3491dde64ef226b9f65e4341c944615cf6ebd23de3210293dc66767c4c18365c"
    tree = ast.parse(module)
    def literal(name):
        value, = [s.value for s in tree.body if isinstance(s,ast.Assign) and isinstance(s.targets[0],ast.Name)
                  and s.targets[0].id == name]
        return ast.literal_eval(value)
    option, backend, extension, lib, symbol, source_sha = literal("PROFILES")[args.arm]
    quant_method = literal("QUANT_METHOD")
    operand = list(literal("OPERAND")[args.arm])
    check(isinstance(quant_method,str) and len(operand) == 2 and type(operand[0]) is int and isinstance(operand[1],str),
          "missing reviewed per-arm worker operand")
    expert_module = "vllm.model_executor.layers.fused_moe.experts."+lib
    check(image_files[expert_module.removeprefix("vllm.").replace(".","/")+".py"] == source_sha and
          "expert_repair."+extension in science["worker_classes"], "different reviewed expert code")
    profile = dict(arm=args.arm, option=option, backend=backend, extension="expert_repair."+extension,
                   expert_class=expert_module+"."+symbol, source_sha256=source_sha, module_sha256=sha(module),
                   quant_method=quant_method, operand=operand,
                   manifest_sha256=args.expert_manifest_sha256, science_git=science["git"], contract_sha256=sha(materials["EXPERT-REPAIR.md"]),
                   image_manifest_sha256=IMAGE_MANIFEST, image_files=image_files,
                   stock_ticket="native-kv-expert-stock-b-w01-r01")
    return module, profile


def replace(raw, old, new, count=1):
    check(raw.count(old) == count, "different committed template: "+old.decode()[:100])
    return raw.replace(old,new)


def build(args):
    check(re.fullmatch("[0-9a-f]{40}",args.commit) and git_bytes(HERE,"rev-parse",args.commit+"^{tree}").decode().strip() == args.tree,
          "wrong source commit/tree")
    for path in ("pack_expert.py","EXPERT-RUN.md","expert_checks.py","expert_runtime.py","expert_host.py","expert_ledger.py"):
        committed_file(HERE,args.commit,path)
    for path in ("ticket.py","pack_diagnostic.py","host/supervisor.py","host/worker.py","host/host_common.py","operator/diagnostic_entry.py"):
        committed_file(PHYSICAL,args.commit,path)
    committed_file(PHYSICAL.parent/"native-kv-physical",args.commit,"pack_physical.py")
    original, files = load_original(args.original, args.trace_science)
    module, profile = select_profile(args,original)
    tag = f"native-kv-expert-{args.arm}-b-w01-r01"
    body = reservation_body(args.arm)
    files["science/expert_repair.py"] = module
    config = ("EXPERT = " + pformat(profile,width=110,sort_dicts=True)).encode()
    common = committed_file(HERE,args.commit,"expert_checks.py")
    for name, marker, extra in (("host/host_common.py", b"# Include expert host checks here.", "expert_host.py"),
                                ("operator/diagnostic_entry.py", b"# Include expert container checks here.", "expert_runtime.py")):
        raw = committed_file(PHYSICAL,args.commit,name)
        for old,new in ((PREVIOUS_TAG,tag),(ORIGINAL_BODY,body),("2735","2743"),(OLD_FLOOR,FLOOR)):
            raw = replace(raw,old.encode(),new.encode())
        raw = replace(raw,b"EXPERT = None  # pair profile",config)
        files[name] = replace(raw,marker,common+b"\n"+committed_file(HERE,args.commit,extra))
    files["host/supervisor.py"] = replace(committed_file(PHYSICAL,args.commit,"host/supervisor.py"),PREVIOUS_TAG.encode(),tag.encode(),3)
    files["host/worker.py"] = replace(committed_file(PHYSICAL,args.commit,"host/worker.py"),
                                      b"IMAGE,'-B','/operator/diagnostic_entry.py'",b"IMAGE,'-I','-B','/operator/diagnostic_entry.py'")
    run = committed_file(HERE,args.commit,"EXPERT-RUN.md")
    for key,value in (("TAG",tag),("BODY",body),("MODE",profile["option"]),("WORKER",profile["extension"]),("FLOOR",FLOOR),
                      ("MANIFEST",args.expert_manifest_sha256)):
        run=replace(run,("__"+key+"__").encode(),value.encode(),run.count(("__"+key+"__").encode()))
    issue = {k:v for k,v in original.items() if k not in ("science_review","science_review_body_sha256")}
    issue.update(ticket=tag,reservation_text=body,minimum_previous_release_number=2743,minimum_previous_release_sha256=FLOOR,
                 expert_profile=profile, original_physical_five_sha256=ORIGINAL_FIVE,git_commit=args.commit,git_tree=args.tree,
                 files={key:record(raw) for key,raw in sorted(files.items())})
    raw_issue=encoded(issue)
    files["operator/ISSUE.json"] = raw_issue
    name=tag+".zip"
    archive=zipped(files)
    release=dict(ticket=tag,archive=name,archive_sha256=sha(archive),bytes=len(archive),members=len(files),issue_sha256=sha(raw_issue),
                 run_sha256=sha(run),input_book_sha256=issue["input_book_sha256"],science_device_sha256=SCIENCE_DEVICE,
                 science_manifest_sha256=SCIENCE_MANIFEST,expert_manifest_sha256=args.expert_manifest_sha256,
                 expert_module_sha256=profile["module_sha256"],cedar_image_manifest_sha256=IMAGE_MANIFEST,git_commit=args.commit,git_tree=args.tree)
    args.out.mkdir(mode=0o700,exist_ok=False)
    for target,raw in ((name,archive),("ISSUE.json",raw_issue),("wave-inputs.json",files["science/wave-inputs.json"]),("RUN.md",run),("release.json",encoded(release))):
        with (args.out/target).open("xb") as stream:
            stream.write(raw)
        checked(args.out/target,sha(raw))
    return release


def reservation_body(arm):
    return (f"Native KV expert {arm} on public inputs. One fresh engine. Up to 8 single-token first-block traces. "
            "Zero updates. Sole launcher Cedar. Ledger writer Claude.")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=("stock","repair"),required=True)
    for key in ("original","trace-science","expert","image-evidence","out"):
        p.add_argument("--"+key,type=Path,required=True)
    for key in ("expert-manifest-sha256","commit","tree"):
        p.add_argument("--"+key,required=True)
    print(json.dumps(build(p.parse_args()),sort_keys=True))
