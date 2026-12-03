"""Finite R5 collector; creates no service, retries no request, executes no output."""
from __future__ import annotations
import argparse
import base64
import concurrent.futures
import copy
import hashlib
import http.client
import importlib.util
import json
import math
from pathlib import Path
import re
import struct
import socket
import threading
import subprocess
import time
import uuid
import zlib
from datetime import datetime, timezone

_spec = importlib.util.spec_from_file_location(
    "r5_original_prefix_probe", Path(__file__).resolve().parents[1] / "n-prefix-cache-comparison" / "probe.py")
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)
require, encoded, sha = probe.require, probe.encoded, probe.sha
SCHEMA = "r5-tp2-benchmark/1"
IMAGE = probe.JUNCTION_IMAGE
PATCH = probe.JUNCTION_PATCH
THINKING_OFF = {"enable_thinking": False, "medium_effort": False}
BLOCK_COUNTS = {"W": 2, "A": 32, "B": 128, "C-xg": 500, "C-gd": 500,
                "D": 64, "E": 12, "F": 1, "G": 64, "H": 5}
CITIES = ("Paris", "London", "Tokyo")
FREE_TEXT = (
    "Write a calm fictional description of a riverside garden through four seasons.",
    "Explain how to organize a small collection of books, with concrete examples.",
    "Tell a fictional story about two people repairing a wooden boat together.",
    "Describe the steps for planning a walking route through an imaginary town.")
METRIC = re.compile(r"^vllm:(?:spec_decode[^ {]*|generation_tokens[^ {]*|"
                    r"prefix_cache_(?:queries|hits)[^ {]*|prompt_tokens_cached[^ {]*|"
                    r"num_preemptions[^ {]*|request_success[^ {]*)[{ ]")
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def synthetic_image():
    """16x16 RGB PNG, left red/right blue. No camera or source asset."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
    rows = b"".join(b"\0" + b"\xff\0\0" * 8 + b"\0\0\xff" * 8 for _ in range(16))
    raw = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 16, 16, 8, 2, 0, 0, 0))
    raw += chunk(b"IDAT", zlib.compress(rows, 9)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def sentinel(with_pattern):
    properties = {"city": {"type": "string", "enum": list(CITIES)}}
    if with_pattern:
        properties["tag"] = {"type": "string", "pattern": "^ok$", "maxLength": 2}
    schema = {"type": "object", "properties": properties, "required": list(properties),
              "additionalProperties": False}
    return {"messages": [{"role": "user", "content":
            "Choose one of Paris, London or Tokyo as a city to visit. Return the required JSON object."
            + (" Set tag to ok." if with_pattern else "")}],
            "response_format": {"type": "json_schema", "json_schema": {
                "name": "r5_city_pattern" if with_pattern else "r5_city_enum",
                "strict": True, "schema": schema}}}


def fixture_cases(fixture):
    require(isinstance(fixture, dict) and fixture.get("schema") == "r5-tp2-requests/1", "FIXTURE_SCHEMA")
    require(fixture.get("source") == "synthetic-research-fixture", "SYNTHETIC_FIXTURE")
    composition = fixture.get("composition", {})
    require(composition.get("promptLayout") == "stable-prefix" and
            composition.get("nativeHostAccepted") is False, "COMPOSER_SCOPE")
    cases = fixture.get("cases")
    require(isinstance(cases, list) and len(cases) == 16, "SIXTEEN_CASES")
    ids = []
    for case in cases:
        require(isinstance(case, dict) and isinstance(case.get("id"), str), "CASE")
        ids.append(case["id"])
        for wire in ("v5", "v6"):
            req = case.get(wire)
            require(isinstance(req, dict) and set(req) == {"messages", "response_format"}, "CASE_REQUEST")
            messages = req["messages"]
            require(isinstance(messages, list) and 4 <= len(messages) <= 32, "MESSAGES")
            require(all(isinstance(m, dict) and set(m) == {"role", "content"} and
                        m["role"] in ("system", "user") and isinstance(m["content"], str)
                        for m in messages), "TEXT_MESSAGES")
            require(messages[0]["role"] == "system", "PROTOCOL")
            require(isinstance(req["response_format"], dict), "CORE_FORMAT")
        require(case["v5"]["messages"][1:] == case["v6"]["messages"][1:], "PAIRED_CONTEXT")
    require(ids == [f"case-{i:02d}" for i in range(16)], "FIXED_CASE_IDS")
    return cases


def compile_jobs(fixture, junction_jobs):
    cases = fixture_cases(fixture)
    require(len(junction_jobs) == 5, "FIVE_JUNCTION_REQUESTS")
    jobs = []
    def add(block, key, template, *, seed=None, case=None, wire=None,
            maximum=512, temperature=1, top_p=.95, fixed_length=False):
        request = copy.deepcopy(template)
        request.update(model="m", n=1, stream=True, stream_options={"include_usage": True},
                       max_tokens=maximum, temperature=temperature, top_p=top_p,
                       chat_template_kwargs=dict(THINKING_OFF))
        request.pop("seed", None)
        if seed is not None:
            request["seed"] = seed
        if fixed_length:
            request["ignore_eos"] = True
        jobs.append({"id": block + "-" + key, "block": block, "case": case, "wire": wire,
                     "seed": seed, "fixedLength": fixed_length, "request": request,
                     "requestSha256": sha(encoded(request))})
    for k in range(2):
        add("W", str(k), cases[k]["v6"], seed=1700+k, case=cases[k]["id"], wire=6)
    for repeat in range(2):
        for i, case in enumerate(cases):
            add("A", f"{repeat}-{i}", case["v6"], seed=5000+100*repeat+i, case=case["id"], wire=6)
    for case in cases:
        for seed in range(8):
            add("B", f"{case['id']}-{seed}", case["v6"], seed=seed, case=case["id"], wire=6)
    for suffix, pattern in (("xg", False), ("gd", True)):
        for seed in range(500):
            add("C-"+suffix, str(seed), sentinel(pattern), seed=seed, maximum=64)
    for repeat in range(4):
        for case in cases:
            add("D", f"{repeat}-{case['id']}", case["v6"], case=case["id"], wire=6)
    for i, prompt in enumerate(FREE_TEXT):
        for repeat in range(3):
            add("E", f"{i}-{repeat}", {"messages": [{"role": "user", "content": prompt}]},
                seed=7000+repeat, maximum=256, temperature=0, top_p=1, fixed_length=True)
    add("F", "synthetic-colours", {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "Name the dominant colour in each half of this synthetic image."},
        {"type": "image_url", "image_url": {"url": synthetic_image()}}]}]},
        seed=1701, maximum=128, temperature=0, top_p=1)
    for case in cases:
        for wire in (5, 6):
            for seed in (8000, 8001):
                add("G", f"{case['id']}-{wire}-{seed}", case[f"v{wire}"],
                    seed=seed, case=case["id"], wire=wire)
    for index, old in enumerate(junction_jobs):
        request = copy.deepcopy(old["request"])
        require(request.get("chat_template_kwargs") == THINKING_OFF, "JUNCTION_THINKING")
        require(request.get("model") == "m" and request.get("stream") is True and
                all(request.get(k) == v for k, v in probe.JUNCTION_DECODE.items()), "JUNCTION_DECODE")
        response_format = request.get("response_format", {})
        schema = response_format.get("json_schema", {})
        require(response_format.get("type") == "json_schema" and
                schema.get("name") == "galatea_cognitive_decision_v6" and
                schema.get("schema", {}).get("properties", {}).get("version", {}).get("const") == 6,
                "JUNCTION_WIRE_V6")
        jobs.append({"id": "H-"+str(index), "block": "H", "case": None, "wire": 6,
                     "seed": 1701, "fixedLength": False, "junction": old,
                     "request": request, "requestSha256": sha(encoded(request))})
    require({key: sum(j["block"] == key for j in jobs) for key in BLOCK_COUNTS} == BLOCK_COUNTS,
            "FIXED_REQUEST_COUNTS")
    require(len({j["id"] for j in jobs}) == 1308, "DISTINCT_REQUEST_IDS")
    return jobs


def response_eligible(job, result):
    """Transport terminal only, not Core validity or server physical settlement."""
    if result.get("httpStatus") != 200 or result.get("error") is not None or result.get("done") is not True:
        return False
    if result.get("reasoning") or probe.usage_counts(result) is None:
        return False
    if job["fixedLength"]:
        return (result.get("finishReason") == "length" and
                result["usage"].get("completion_tokens") == 256 and bool(result.get("content")))
    return result.get("status") == "COMPLETE" and result.get("finishReason") == "stop"


def json_request(path, deadline, body=None):
    """One bounded loopback auxiliary request; no proxies or retries."""
    end=min(deadline,time.monotonic()+10)
    require(end>time.monotonic(),"AUXILIARY_DEADLINE")
    connection=http.client.HTTPConnection("127.0.0.1",8000,timeout=end-time.monotonic())
    timer=None; sock=None; response=None; expired=threading.Event()
    try:
        connection.connect();sock=connection.sock
        def expire():
            expired.set()
            try:sock.shutdown(socket.SHUT_RDWR)
            except OSError:pass
        require(end>time.monotonic(),"AUXILIARY_DEADLINE")
        timer=threading.Timer(end-time.monotonic(),expire);timer.daemon=True;timer.start()
        connection.request("GET" if body is None else "POST",path,
                           body=None if body is None else encoded(body),
                           headers={"Content-Type":"application/json"})
        response=connection.getresponse();raw=response.read(4*1024*1024+1)
        require(response.status==200 and len(raw)<=4*1024*1024,"AUXILIARY_RESPONSE")
        require(not expired.is_set() and time.monotonic()<end,"AUXILIARY_DEADLINE")
        return raw
    finally:
        if timer is not None:timer.cancel();timer.join()
        if response is not None:response.close()
        connection.close()
        if sock is not None:sock.close()

def verify_runtime(binding, inspect_value):
    require(binding.get("schema") == "r5-tp2-arm-binding/1" and binding.get("arm") in ("B0", "MTP5"),
            "ARM_BINDING")
    require(binding.get("imageSha256") == IMAGE and binding.get("patchSha256") == PATCH, "RUNTIME_VERSION")
    cid = binding.get("rank0Cid")
    require(isinstance(cid, str) and HEX64.fullmatch(cid), "EXACT_CID")
    require(inspect_value.get("Id") == cid and inspect_value.get("Image") == "sha256:"+IMAGE and
            inspect_value.get("State", {}).get("Running") is True, "ORIGINAL_RUNNING_CONTAINER")
    args = inspect_value.get("Args")
    require(isinstance(args, list) and all(isinstance(x, str) for x in args), "RUNTIME_ARGS")
    require(probe.config_digest(args) == binding.get("effectiveArgvSha256"), "RUNNING_ARGV_CHANGED")
    has = "--speculative-config" in args
    require(has == (binding["arm"] == "MTP5"), "ACTUAL_ARM")
    if has:
        spec = probe.strict_json(args[args.index("--speculative-config")+1])
        require(spec == {"method": "mtp", "num_speculative_tokens": 5,
                         "draft_sample_method": "greedy", "rejection_sample_method": "standard"}, "MTP5_CONFIG")
    for flag, value in (("--tensor-parallel-size","2"),("--nnodes","2"),("--node-rank","0"),
                        ("--max-model-len","16384"),("--max-num-seqs","4"),("--max-num-batched-tokens","16384")):
        require(args.count(flag) == 1 and args[args.index(flag)+1] == value, "FIXED_RUNNING_ARGS")
    return {"cid":cid,"argsSha256":probe.config_digest(args),"imageSha256":IMAGE,"arm":binding["arm"]}


def inspect_rank0(binding, deadline):
    require(isinstance(binding.get("rank0Cid"), str) and HEX64.fullmatch(binding["rank0Cid"]), "EXACT_CID")
    remaining = deadline-time.monotonic()
    require(remaining > 0, "INSPECT_DEADLINE")
    fmt='{"Id":{{json .Id}},"Image":{{json .Image}},"State":{{json .State}},"Args":{{json .Args}}}'
    result=subprocess.run(["docker","inspect","--format",fmt,binding["rank0Cid"]],
                          capture_output=True,timeout=min(5,remaining),check=True)
    return verify_runtime(binding, probe.strict_json(result.stdout))


def token_preflight(jobs, deadline, fetch=json_request):
    # Deduplicate identical tokenizer inputs. These are actual server token counts,
    # not the byte double used to construct the research fixture.
    unique={}
    for job in jobs:
        request=job["request"]
        tokenizer_input={"model":"m","messages":request["messages"],"add_generation_prompt":True,
                         "chat_template_kwargs":dict(THINKING_OFF)}
        key=sha(encoded(tokenizer_input))
        if key not in unique:
            unique[key]={"request":tokenizer_input,"maxCompletion":0,"jobs":[]}
        unique[key]["maxCompletion"]=max(unique[key]["maxCompletion"],request["max_tokens"])
        unique[key]["jobs"].append(job["id"])
    observations=[]
    for key,item in unique.items():
        value=probe.strict_json(fetch("/tokenize",deadline,item["request"]))
        count=value.get("count")
        require(type(count) is int and 0 < count and count+item["maxCompletion"] <= 16384,
                "ACTUAL_TOKENIZER_BUDGET")
        observations.append({"requestSha256":key,"tokens":count,"maxCompletion":item["maxCompletion"],
                             "jobIds":item["jobs"]})
    return observations


def execute_blocks(jobs, output, deadline, *, post=probe.post_sse, metrics=None, context=None):
    """Submit at most four at a time; finish a batch before entering another block."""
    output=Path(output)
    records=[]
    def execute(job):
        require(time.monotonic() < deadline, "REQUEST_DEADLINE_BEFORE_START")
        probe.write_json(output/(job["id"]+".request.json"),job)
        result=post("http://127.0.0.1:8000/v1/chat/completions",job["request"],deadline,
                    output/(job["id"]+".sse"))
        record={k:v for k,v in job.items() if k not in ("request","junction")}
        record.update(context or {})
        record.update(result=result,transportEligible=response_eligible(job,result),
                      CoreDecode="NOT_RUN",serverPhysicalSettlement="NOT_OBSERVED")
        probe.write_json(output/(job["id"]+".result.json"),record)
        return record
    for block in BLOCK_COUNTS:
        phase=[j for j in jobs if j["block"]==block]
        if metrics is not None: metrics(block,"before",deadline)
        width=4 if block in ("B","C-xg","C-gd","D") else 1
        for start in range(0,len(phase),width):
            batch=phase[start:start+width]
            with concurrent.futures.ThreadPoolExecutor(max_workers=width) as pool:
                futures=[pool.submit(execute,job) for job in batch]
                complete=[f.result() for f in futures]
            records.extend(complete)
            # A truncated but terminal response stays in the data. Transport-unknown
            # prevents submitting any additional jobs; no replay or replacement.
            require(all(r["result"].get("error") is None and r["result"].get("done") is True and
                        r["result"].get("finishReason") is not None for r in complete),
                    "INCOMPLETE_BATCH_NO_FURTHER_REQUESTS")
        if metrics is not None: metrics(block,"after",deadline)
    return records


def sentinel_rows(records, arm):
    sentinels=[]
    for row in records:
        if not row["block"].startswith("C-"):continue
        valid=row["transportEligible"];category=None
        try:
            parsed=probe.strict_json(row["result"]["content"])
            keys={"city","tag"} if row["block"]=="C-gd" else {"city"}
            valid=bool(valid and isinstance(parsed,dict) and set(parsed)==keys and
                       parsed.get("city") in CITIES and ("tag" not in keys or parsed.get("tag")=="ok"))
            category=parsed.get("city") if valid else None
        except (ValueError,TypeError):valid=False
        sentinels.append({"sentinel":"S-gd" if row["block"]=="C-gd" else "S-xg",
                          "arm":arm,"seed":row["seed"],"valid":valid,"category":category})
    return sentinels


def run(plan_path, plan_sha, output):
    raw,plan_pin=probe.pinned(plan_path,plan_sha)
    plan=probe.strict_json(raw)
    require(plan.get("schema")==SCHEMA and plan.get("syntheticOnly") is True, "PLAN")
    require(str(uuid.UUID(plan["runId"]))==plan["runId"],"RUN_UUID")
    stop=datetime.fromisoformat(plan["deadlineUtc"].replace("Z","+00:00"))
    require(stop.tzinfo is not None,"DEADLINE_TIMEZONE")
    remaining=stop.timestamp()-time.time()
    require(0 < remaining <= 5400,"ARM_REMAINING_WINDOW")
    deadline=time.monotonic()+remaining
    root=Path(plan_path).parent
    def ref(name):
        value=plan[name]
        data,p=probe.pinned(root/value["path"],value["sha256"])
        return probe.strict_json(data),p
    fixture,fixture_pin=ref("fixture")
    binding,binding_pin=ref("binding")
    require(binding.get("runId")==plan["runId"] and binding.get("arm")==plan.get("arm"),"ARM_RUN")
    jref=plan["junctionPlan"]
    loaded=probe.load_plan(root/jref["path"],jref["sha256"])
    require(loaded["plan"]["runtimeBinding"]["arm"]==plan["arm"],"JUNCTION_ARM")
    junction=probe.compile_junction_requests(loaded,plan["runId"])
    jobs=compile_jobs(fixture,junction)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    (output/"INDEX.md").write_text("One finite synthetic R5 arm. Existing records are never replaced. Model/service closure belongs to original TP2 window.\n",encoding="utf-8")
    probe.write_json(output/"consumed.json",{"schema":SCHEMA,"runId":plan["runId"],"arm":plan["arm"],
        "plan":plan_pin,"fixture":fixture_pin,"binding":binding_pin,"plannedCounts":BLOCK_COUNTS})
    result={"status":"FAILED_NO_RETRY","runId":plan["runId"],"arm":plan["arm"],"actualRecords":0}
    try:
        runtime=inspect_rank0(binding,deadline)
        probe.write_json(output/"runtime-readback.json",runtime)
        models=probe.strict_json(json_request("/v1/models",deadline))
        require(any(m.get("id")=="m" for m in models.get("data",[])),"SERVED_MODEL")
        probe.write_json(output/"tokenizer-preflight.json",token_preflight(jobs,deadline))
        def metrics(block,when,due):
            try:
                raw=json_request("/metrics",due)
                text=raw.decode("utf-8")
                selected="\n".join(line for line in text.splitlines() if METRIC.match(line))
                probe.write_json(output/(block+"."+when+".metrics.json"),{
                    "status":"OBSERVED","utc":datetime.now(timezone.utc).isoformat(),"selected":selected})
            except Exception as exc:
                probe.write_json(output/(block+"."+when+".metrics.json"),{
                    "status":"NOT_OBSERVED","error":type(exc).__name__+":"+str(exc)})
        records=execute_blocks(jobs,output,deadline,metrics=metrics,
            context={"runId":plan["runId"],"arm":plan["arm"],"runtimeBindingSha256":binding_pin["sha256"]})
        probe.write_json(output/"records.json",records)
        for wire in (5,6):
            with (output/f"core-v{wire}-input.jsonl").open("x",encoding="utf-8") as stream:
                for row in records:
                    if row["wire"]==wire:
                        stream.write(encoded({"id":row["id"],"case":row["case"],"block":row["block"],
                            "seed":row["seed"],"runId":plan["runId"],"arm":plan["arm"],
                            "transportEligible":row["transportEligible"],"raw":row["result"]["content"]}).decode()+"\n")
        probe.write_json(output/"sentinel-analysis-input.json",sentinel_rows(records,plan["arm"]))
        h_records=[dict(r["result"],id=j["id"]) for r,j in
                   zip([r for r in records if r["block"]=="H"],junction)]
        probe.write_json(output/"junction-analysis.json",probe.summarize_junction(junction,h_records))
        result.update(status="COLLECTED_PENDING_CORE_DECODE_AND_ANALYSIS",actualRecords=len(records),
                      transportEligible=sum(r["transportEligible"] for r in records),
                      generationRequestCount=1308,actualR5Acceptance="NOT_ASSERTED")
    except Exception as exc:
        result.update(error=type(exc).__name__+":"+str(exc),
                      actualRecords=len(list(output.glob("*.result.json"))))
        raise
    finally:
        result["recordedUtc"]=datetime.now(timezone.utc).isoformat()
        probe.write_json(output/"result.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--plan",required=True)
    parser.add_argument("--plan-sha256",required=True)
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    run(Path(args.plan),args.plan_sha256,Path(args.output))
