"""Build an unsigned reproducible A-only candidate from independently pinned originals."""
import argparse
import ast
import json
import tarfile
from pathlib import Path
from uuid import UUID
from zipfile import ZipFile, ZipInfo
from teacher_contract import BODY, GEN, GPU, IMAGE, INPUT, NODE, PAIR, REQUESTS, TAG, load_panel, need, panel_digest as digest

HERE = Path(__file__).resolve().parent
REPAIR = "5c368b87d0cf9a4123744eee4cdf2ce64c6602872952d70edac62fddf19f5472"
PUBLIC = "6b6f3dcd614f88b85506ba4712b4ae94eb8b9f81c8fd5824a12a0bb44e8f6c64"
ARCHIVE = "a7db4b302426b33f612d6e6e865a329a52893cd8133267f050bb43cd25f0fd43"
PREVIOUS = "4e74622de6342b36f1288f75b291516b6c8c736e84c8693868fec2680536336a"
WINDOWS = "40837decd39ed18b6dd4f9cbaa05d5d1f8180efba52d507d54055826b7ff64e5"
OLD = "native-kv-expert-repair-b-w01-r01"


def canonical(x):
    return (json.dumps(x, sort_keys=True, ensure_ascii=False, indent=2)+"\n").encode()


def segment(text, start, end):
    return text[text.index(start):text.index(end,text.index(start))]


def function(source,name):
    fn, = (f for f in ast.parse(source).body if getattr(f,"name",None) == name)
    return ast.get_source_segment(source,fn)+"\n"


def teacher_from_return(path):
    keys = ("question","question_sha256","rendered","input_mode","prompt_token_ids","focus_ids",
            "visible_sources","source_sequence_sha256","spans")
    result = []
    with tarfile.open(path,"r:") as t:
        with t.extractfile("native-kv-public-ab-w01-r02/A/original.jsonl") as f:
            for line in f:
                rec = json.loads(line)
                if rec["kind"] != "intent":
                    continue
                r = rec["row"]
                if (r["lane"],r["arm"]) == ("A2","teacher"):
                    item = {k:r[k] for k in ("lane","context","id","display","arm")}
                    item.update({k:rec[k] for k in keys})
                    result.append(item)
    return b"".join((json.dumps(item,sort_keys=True,ensure_ascii=False,separators=(",",":"))+"\n").encode()
                    for item in result)


def sources(a):
    for p,h in [(a.repair,REPAIR),(a.public,PUBLIC),(a.first_tar,ARCHIVE),(a.windows,WINDOWS),(a.panel/"PAIR.json",PAIR)]:
        need(digest(p.read_bytes()) == h, p.name+" pin")
    prior = json.loads(a.released.read_bytes())
    need(prior["number"] == 2777 and prior["role"] == "A" and prior["state"] == "RELEASED"
         and prior["raw_archive_sha256"] == ARCHIVE and digest(prior["row"].encode()) == prior["row_sha256"] == PREVIOUS,
         "A public02 return")
    rows = load_panel(a.panel)
    reconstructed = teacher_from_return(a.first_tar)
    need(reconstructed == (a.panel/"teacher-inputs.jsonl").read_bytes() and digest(reconstructed) == INPUT,
         "original A intent-only reconstruction")
    need(str(UUID(a.owner_thread)) == a.owner_thread, "named Codex operator thread")
    with ZipFile(a.public) as z:
        recipe = function(z.read("reference/diagnostic_entry.py").decode(),"engine_options")
        pub = json.loads(z.read("ISSUE.json"))
        model = dict(**pub["model"],path=pub["nodes"]["A"]["model_path"])
        need(pub["nodes"]["A"]["node"] == NODE and json.loads(z.read("public/allocation.json"))["generation"] == GEN,
             "A public02 options")
    with ZipFile(a.repair) as z:
        ref = json.loads(z.read("operator/ISSUE.json"))
        need(ref["image"] == pub["image"] == IMAGE and ref["model"]["files"] == model["files"],"image/checkpoint lineage")
        home = z.read("host/host_common.py").decode()
        watcher = z.read("host/worker.py").decode()
        supervisor = z.read("host/supervisor.py").decode()
        expert = z.read("science/expert_repair.py").decode()
        need(digest(expert.encode()) == ref["expert_profile"]["module_sha256"],"expert repair source")
    frozen = ("from pathlib import Path\nfrom uuid import UUID\nimport os\n" +
              "QUANT_METHOD = "+repr(ref["expert_profile"]["quant_method"])+"\n"+
              function(expert,"worker_process")+function(expert,"loaded_experts")+recipe)
    files = {"science/"+name:(a.panel/name).read_bytes() for name in ("teacher-inputs.jsonl","REQUESTS.jsonl")}
    files["science/teacher-inputs.jsonl"] = reconstructed
    files.update({"operator/"+k:(HERE/k).read_bytes() for k in ("teacher_contract.py","teacher_worker.py","teacher_entry.py")})
    files["operator/frozen_recipe.py"] = frozen.encode()
    common = (segment(home,"import datetime","EXPERT =") +
              (HERE/"teacher_contract.py").read_text() +
              "\nEXPERT=True\nOWNER=LEDGER_WRITER='Codex'\nOWNER_THREAD="+repr(a.owner_thread)+
              "\nGPU_UUID=GPU\nGPU_SHA=panel_digest(GPU[4:].encode())\nAI=Path('site-data/project')\n"+
              "JOB=AI/TAG/'physical-01'\nSTAGED=AI/(TAG+'-inputs')/'prepare-codex-operator-01'\nMODEL=Path("+repr(model["path"])+")\n"+
              "PREVIOUS_RELEASE=2777\nPREVIOUS_ROW="+repr(PREVIOUS)+"\n"+
              segment(home,"UTC_PATTERN=","def issue_only()") +
              segment(home,"def material(","    device=doc(") +
              segment(home,"    for name in ('supervisor.py'", "    return diagnostic_plan")+
              '    return load_panel(STAGED/"science")\n\n' +
              segment(home,"def guard(*","def verify_journal").replace("| Spark B |","| Spark A |")+
              (HERE/"host_teacher.py").read_text())
    files["host/host_common.py"] = common.encode()
    upstream_node_check = "claim.get('node') == 'compute-3188.example.invalid'"
    need(watcher.count(upstream_node_check) == 1, "expected the pinned source worker node check")
    watcher = watcher.replace(upstream_node_check, "claim.get('node') == NODE")
    files["host/worker.py"] = watcher.replace("/operator/diagnostic_entry.py","/operator/teacher_entry.py").replace(
        "for name in ('science','operator','kit','reference'):command", "for name in ('science','operator'):command").replace(
        "'LADDER_INPUTS':'/science/wave-inputs.json'", "'LADDER_INPUTS':'/science/teacher-inputs.jsonl'").replace(
        "'PYTHONPATH']='/science:/kit/channels:/operator'", "'PYTHONPATH']='/operator'").encode()
    files["host/supervisor.py"] = supervisor.replace(OLD,TAG).encode()
    issue = dict(ticket=TAG,node=NODE,gpu_uuid_sha256=digest(GPU[4:].encode()),image=IMAGE,model=model,
                 image_files=ref["expert_profile"]["image_files"],launcher="Codex",ledger_writer="Codex",
                 launcher_thread=a.owner_thread, minimum_previous_release_number=2777,minimum_previous_release_sha256=PREVIOUS,
                 original_A_return_sha256=ARCHIVE, prior_expert_package_sha256=REPAIR,
                 prior_public_package_sha256=PUBLIC, science_device_sha256=PAIR,input_book_sha256=INPUT,
                 requests_sha256=REQUESTS, generation=GEN, max_requests=len(rows),weight_updates=0,window_minutes=30,
                 reserve_mib=12288,minimum_start_seconds=360,return_reserve_seconds=90,reservation_text=BODY,
                 files={k:dict(bytes=len(v),sha256=digest(v)) for k,v in files.items()})
    return issue, files


def window_program(path, owner):
    raw = path.read_bytes()
    need(digest(raw) == "4c1c29d2961c687eb632eadf41e1ec05d0abf5f4b2e5463160b03dce0345f6cc",
         "original signed single-node operator source")
    text = raw.decode()
    constants = dict(TAG=TAG,CEDAR=owner,NODE=NODE,USER="site-operator",GPU=GPU,IMAGE=IMAGE,
                     DEVICE=PAIR,BOOK=INPUT,BODY=BODY,PREVIOUS=(2777,PREVIOUS),MIN_START=360,FLOOR=12288*1024**2)
    config = "".join(k+"="+repr(v)+"\n" for k,v in constants.items()) + (
        'BASE=Path("site-data/project")\nPREP=BASE/(TAG+"-inputs")/"prepare-codex-operator-01"\n'
        'JOB=BASE/TAG/"physical-01"\nZIP=TAG+".zip"\nHEX=re.compile("[0-9a-f]{64}")\n')
    original = segment(text,"def mount(","SMALL=(").replace("Spark B","Spark A").replace(
        "qualified_sha256=QUAL,", 'qualified_sha256=req["qualified_sha256"],').replace(
        '==req["qualified_sha256"]==QUAL','==req["qualified_sha256"]').replace(
        'q["five_target_files"]=={k:record(v) for k,v in parts.items()}',
        'q["issue_sha256"]==req["pins"]["ISSUE.json"] and q["package_sha256"]==req["pins"][ZIP] and '
        'q["owner"]=="Codex" and q["owner_thread"]==CEDAR and q["cpu_oom"] is False and '
        'q["cpu_runtime"]=="runc" and q["raw_preflight"]["backend"]=="cutlass"')
    register = segment(text,"def inputs_after_admission(","def return_files(")
    register = register.replace(segment(register,"    if issue['expert_profile']", "    return encoded(lease)"), "")
    return (segment(text,"import base64","TAG =")+config+segment(text,"def check(","def five_pins(")+original+
            register+(HERE/"window_adapter.py").read_text()).encode()


def build(a):
    issue, files = sources(a)
    a.out.mkdir()
    raw = canonical(issue)
    (a.out/"ISSUE.json").write_bytes(raw)
    package = a.out/(TAG+".zip")
    with ZipFile(package,"x") as z:
        for name, data in sorted({**files,"operator/ISSUE.json":raw}.items()):
            z.writestr(ZipInfo(name,(1980,1,1,0,0,0)),data)
    release = dict(archive=package.name,archive_sha256=digest(package.read_bytes()),bytes=package.stat().st_size,
                   issue_sha256=digest(raw),science_device_sha256=PAIR,input_book_sha256=INPUT,requests_sha256=REQUESTS)
    (a.out/"release.json").write_bytes(canonical(release))
    (a.out/"field_window.py").write_bytes(window_program(a.window, a.owner_thread))
    for name in ("qualify.py","teacher_contract.py","windows_teacher.py","RUN.md"):
        (a.out/name).write_bytes((HERE/name).read_bytes())
    root = dict(ticket=TAG, candidate_only=True, launcher="Codex",ledger_writer="Codex",launcher_thread=a.owner_thread,
                reservation_text_by_role={"A":BODY}, pair_sha256=PAIR, original_windows_writer_sha256=WINDOWS,
                files={p.name:digest(p.read_bytes()) for p in sorted(a.out.iterdir())})
    (a.out/"CANDIDATE.json").write_bytes(canonical(root))
    print(digest((a.out/"CANDIDATE.json").read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("repair","public","first-tar","windows","released","panel","window","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--owner-thread",required=True)
    build(parser.parse_args())
