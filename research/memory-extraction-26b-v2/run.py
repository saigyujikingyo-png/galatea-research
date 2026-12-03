"""Register, run and independently consume the paired F2q comparison."""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import re
import sys
from threading import Event, Lock, local
import urllib.request
import uuid
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from calendar_rules import local_day
from bind_service import bound_service
from formation import run_candidate, validate
from reference import Reference, digest, pinned, quiet_children, read, sha, write

ARMS = ("F2q","F2q-v2")
FILES = ("run.py","bind_service.py","reference.py","formation.py","evidence.py","calendar_rules.py","scoring.py","PROTOCOL.md")


def schedule(dialogues):
    blocks = [(d["dialogueId"],rep) for d in dialogues for rep in range(2)]
    rng = random.Random(26)
    rng.shuffle(blocks)
    return [{"dialogueId":did,"rep":rep,"arms":list(ARMS if j%2 == 0 else reversed(ARMS))}
            for j,(did,rep) in enumerate(blocks)]


def registration(ref, run_id, zone):
    if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9._-]{2,95}", run_id) or run_id == ref.plan["ticket"]:
        raise ValueError("a fresh v2 run identity is required")
    if not local_day("2027-01-01",zone):
        raise ValueError("unknown IANA timezone")
    return {"schema":"26b-v2/1","runId":run_id,"timezone":zone,"roster":schedule(ref.dialogues()),
            "source":{n:sha(HERE/n) for n in FILES},"reference":ref.index["codeSha256"],
            "gemma":{"revision":ref.plan["revision"],"manifest":ref.plan["model_manifest"]},
            "world":{k:v for k,v in ref.index["pins"].items() if k in ("public","bank","vectors","scorer","e5_manifest")},
            "armOrder":list(ARMS),"historicalTicket":ref.plan["ticket"],"deviceConsumed":False}


def parse_time(s):
    dt = datetime.fromisoformat(s.replace("Z","+00:00"))
    if dt.tzinfo is None:
        raise ValueError("window requires an absolute UTC time")
    return dt


class WindowClient:
    def __init__(self, client, counter, end):
        self.client, self.counter, self.end = client,counter,end
        self.local = local()

    def begin(self):
        self.local.rows = []

    def complete(self, body, timeout):
        if datetime.now(timezone.utc)>=self.end:
            return {"accepted":False,"rejection":"WINDOW_ENDED","timeout":True}
        parsed = json.loads(body)
        tokens, signature = self.counter.tokens(parsed["messages"])
        seconds = (self.end - datetime.now(timezone.utc)).total_seconds()
        if seconds <= 0:
            return {"accepted":False,"rejection":"WINDOW_ENDED","timeout":True}
        result = self.client.complete(body,min(seconds,timeout))
        observation = result.get("native_termination") or {}
        name = observation.get("receipt")
        self.local.rows.append({"requestSha256":hashlib.sha256(body.encode("utf-8")).hexdigest(),
                  "promptIdsSha256":signature,"receipt":name,
                  "receiptSha256":sha(self.client.directory/name) if name else None,
                  "httpStatus":result.get("httpStatus")})
        usage = result.get("usage") or {}
        if result.get("httpStatus") == 200 and usage.get("prompt_tokens") != tokens:
            result = dict(result,accepted=False,rejection="PROMPT_COUNT_MISMATCH")
        return dict(result,countedIdsSha256=signature)


def route_marker(base, phase):
    mark=phase+"-"+uuid.uuid4().hex
    with urllib.request.urlopen(base+"/v1/models?g26_probe="+mark,timeout=8) as response:
        rows=json.load(response)["data"]
    if len(rows)!=1 or rows[0].get("id")!="gemma" or rows[0].get("max_model_len")!=12288:
        raise ValueError("actual model listing differs")
    return mark


def execute(a, ref):
    receipt = read(pinned(a.registration,a.registration_sha256))
    if receipt != registration(ref,receipt["runId"],receipt["timezone"]):
        raise ValueError("registered source, enrollment or protocol changed")
    service = read(pinned(a.service,a.service_sha256))
    url = urlsplit(a.endpoint)
    if url.scheme != "http" or url.hostname not in {"127.0.0.1","::1","localhost"} or url.path not in ("","/") or url.username or url.password or url.query or url.fragment:
        raise ValueError("supply the operator's registered loopback model endpoint")
    start,end = parse_time(a.window_start),parse_time(a.window_end)
    bound_service(service,receipt,a.registration_sha256,url.port or 80,start,end)
    if not start <= datetime.now(timezone.utc) < end:
        raise ValueError("outside the issued service window")
    out = a.registration.parent/"physical"
    out.mkdir()  # One attempted run per registration, including ambiguous transport failures.
    write(out/"started.json",{"runId":receipt["runId"],"registration":a.registration_sha256,
         "service":a.service_sha256,"cid":service["cid"],"image":service["image_id"],
         "start":start.isoformat(),"end":end.isoformat()})
    ctx = None
    client = None
    rows = 0
    fatal = None
    route = {"runId":receipt["runId"],"service":a.service_sha256,"cid":service["cid"],"markers":[]}
    base = a.endpoint.rstrip("/")
    try:
        route["markers"].append(route_marker(base,"open"))
        class WindowCounter(ref.capture.TokenCounter):
            def tokens(self,messages):
                if datetime.now(timezone.utc)>=end:
                    raise ref.R.FormationError("REQUEST_BUDGET","$","WINDOW_ENDED")
                return super().tokens(messages)
        counter = WindowCounter(base)
        client = ref.response.NativeClient(ref.original.M,base+"/v1",out/"native-responses")
        transport=WindowClient(client,counter,end)
        ctx = ref.context(transport,counter)
        docs = {d["dialogueId"]:d for d in ref.dialogues()}
        control = ref.B.build_arms()["F2q"]
        io_lock, cancelled = Lock(), Event()
        def block(b):
            nonlocal rows
            d = docs[b["dialogueId"]]
            for arm in b["arms"]:
                if cancelled.is_set() or datetime.now(timezone.utc) >= end:
                    return
                transport.begin()
                try:
                    result = (ref.B.form_dialogue(control,d,ctx) if arm=="F2q"
                              else run_candidate(ref,d,ctx,receipt["timezone"]))
                except Exception as exc:
                    cancelled.set()
                    result={"arm":arm,"dialogueId":d["dialogueId"],"status":"UNKNOWN",
                            "failure":{"stage":"host","error":type(exc).__name__},"calls":[],
                            "prediction":{"dialogueId":d["dialogueId"],"memories":[]}}
                result.update(rep=b["rep"],runId=receipt["runId"],nativeReceipts=transport.local.rows)
                with io_lock, (out/"records.jsonl").open("a",encoding="utf-8",newline="\n") as f:
                    f.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+"\n")
                    f.flush()
                    os.fsync(f.fileno())
                    rows += 1
        with ThreadPoolExecutor(max_workers=4) as pool:
            for f in as_completed([pool.submit(block,b) for b in receipt["roster"]]):
                f.result()
        if cancelled.is_set():
            raise RuntimeError("an enrolled member ended with an unhandled host failure")
    except BaseException as e:
        fatal=type(e).__name__
        write(out/"failure.json",{"error":type(e).__name__,"detail":str(e)[:400],"rows":rows})
        raise
    finally:
        try:
            if route["markers"] and datetime.now(timezone.utc)<end:
                try:
                    route["markers"].append(route_marker(base,"close"))
                except Exception as e:
                    route["closeError"]=type(e).__name__
            write(out/"route.json",route)
            write(out/"return.json",{"runId":receipt["runId"],"registration":a.registration_sha256,
                  "service":a.service_sha256,"startedSha256":sha(out/"started.json"),"routeSha256":sha(out/"route.json"),
                  "rows":rows,"planned":240,"completeRoster":rows==240,"fatal":fatal,
                  "recordsSha256":sha(out/"records.jsonl") if rows else None})
        finally:
            if client and ref.original.M.final_text==client.receive:
                ref.original.M.final_text=client.original
            if ctx:
                ref.original.close_ranker(ctx.ranker)


def posthoc(ref, out, zone):
    from collections import Counter
    out.mkdir()
    ds = {d["dialogueId"]:d for d in ref.dialogues()}
    before = read(ref.directory/"actual-03"/"return.json")
    seen = set()
    rows = ref.historical()
    status, quotes, locks, dates, why, changed = [Counter() for _ in range(6)]
    emitted = 0
    with (out/"items.jsonl").open("x",encoding="utf8") as dst:
        for r in rows:
            key = (r["dialogueId"],r["rep"])
            if key in seen: raise ValueError("duplicate returned dialogue")
            seen.add(key)
            d = ds[key[0]]
            c = next((c for c in r["calls"] if c["phase"]=="extraction"),{})
            audit = []
            failure = None
            try:
                validate(ref,c.get("content") or "",d,zone,historical=True,audit_out=audit)
            except ref.R.FormationError as e:
                failure = {"code":e.code,"check":e.check,"path":e.path}
                status[e.code] += 1
            else:
                status["parsed"] += 1
            for v in audit:
                emitted += 1
                for q in v["evidence"]: quotes[q["status"]] += 1
                locks[v.get("language",{}).get("status","invalid")] += 1
                dates[v.get("calendar",{}).get("status","invalid")] += 1
                if v.get("calendar",{}).get("status")=="resolved":
                    if any(v["calendar"][k] != v["original"].get(k) for k in ("validFrom","validTo")):
                        changed["proposed_field_changes"] += 1
                why[v.get("disposition","invalid")] += 1
            dst.write(json.dumps({"dialogueId":key[0],"rep":key[1],"oldStatus":r["status"],
                                  "failure":failure,"audit":audit},
                                 ensure_ascii=False)+"\n")
    if seen != {(did,rep) for did in ds for rep in range(2)}:
        raise ValueError("historical enrollment mismatch")
    write(out/"result.json",{"kind":"post-hoc engineering on old emitted strings","modelCalls":0,
          "episodes":len(seen),"originalComplete":before.get("counts_by_status"),"extractionReview":status,
          "rawItems":emitted,"quoteSpans":quotes,"language":locks,"calendar":dates,
          "calendarFieldChanges":changed,"disposition":why,"itemsSha256":sha(out/"items.jsonl")})


def main(argv=None):
    quiet_children()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",type=Path,required=True,help="operator's original paired26b-01 return")
    sub = p.add_subparsers(dest="command",required=True)
    reg = sub.add_parser("register")
    reg.add_argument("--run-id",required=True)
    reg.add_argument("--timezone",required=True)
    reg.add_argument("--out",type=Path,required=True)
    run = sub.add_parser("run")
    run.add_argument("--registration",type=Path,required=True)
    run.add_argument("--registration-sha256",required=True)
    run.add_argument("--service",type=Path,required=True)
    run.add_argument("--service-sha256",required=True)
    run.add_argument("--endpoint",required=True)
    run.add_argument("--window-start",required=True)
    run.add_argument("--window-end",required=True)
    audit = sub.add_parser("posthoc")
    audit.add_argument("--timezone",required=True)
    audit.add_argument("--out",type=Path,required=True)
    score = sub.add_parser("score")
    score.add_argument("--registration",type=Path,required=True)
    score.add_argument("--registration-sha256",required=True)
    score.add_argument("--return-sha256",required=True)
    score.add_argument("--route-proof",type=Path)
    score.add_argument("--route-proof-sha256")
    score.add_argument("--out",type=Path,required=True)
    a = p.parse_args(argv)
    ref = Reference(a.reference)
    if a.command == "register":
        r = registration(ref,a.run_id,a.timezone)
        a.out.mkdir()
        write(a.out/"registration.json",r)
        print(sha(a.out/"registration.json"))
    elif a.command == "run":
        execute(a,ref)
    elif a.command == "score":
        from scoring import score_return
        score_return(ref,a)
    else:
        posthoc(ref,a.out,a.timezone)


if __name__ == "__main__":
    main()
