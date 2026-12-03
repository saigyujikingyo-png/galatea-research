"""Act on the four named local Spark bookings using the original Windows book owner's lock."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys

BOOK = Path(os.environ["GALATEA_SITE_BOOK"]).resolve(strict=True)
LOCK_SOURCE = Path(os.environ["GALATEA_SITE_LOCK_SOURCE"]).resolve(strict=True)
LOCK_PINS = {
    "equipment.py": "29268641570ffafd438877ed9ae20c928e0b1a2c0cd030c94197a9dff79d8e26",
    "b1_transport.py": "50c73112952d7578c20d8750005aa3aedf7cc36b1dbb543fc0d25df0a31acfc5",
}
DEPLOY = Path(os.environ["GALATEA_SITE_DEPLOY_ROOT"]).resolve(strict=True)
ROOTS = {
    "native-kv-public-ab-w01-r02": "e96127c1b06c3eb6d29b081879ace5f481948097e863795fd2089bd4a058df59",
    "native-kv-duplex-ab-w02-r02": "a366ad96617ca12b0373a52877375492b9393713f2f552c98266a4c11ff3d6bb",
    "native-kv-expert-stock-b-w01-r01": "59e91134824eb9524d3a98a873c33695369d21e0eb8b454f8034041bfe6fcd19",
    "native-kv-expert-repair-b-w01-r01": "81c0c11a7eceebe93d0fa97b938e817b79c9c40ce22150cc570316ef75590eb1",
}
HOSTS = {"A":"compute-f2a5.example.invalid", "B":"compute-3188.example.invalid"}
GPUS = {"A":"GPU-REPLACE-8AA1E9","B":"GPU-REPLACE-2515FB"}
CEDAR = "deployment-ebc25987700d"
BASE_BYTES = 562641
BASE_SHA = "ee5431a2c3d88278e1108b7bc8a332fc787c7cba5f7b221a1ffc8fc2f4c4cd8b"
BASE_LINES = 2771
ISO = re.compile(r"^(\S+) (RESERVED until (\S+)|RELEASED)$")


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pinned(path, pin):
    data = path.read_bytes()
    need(sha(data) == pin, "file differs from independent pin: " + path.name)
    return json.loads(data)


def put(path, data):
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def save(path, obj):
    put(path, (json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8"))


def equipment():
    need(os.name == "nt", "Windows original required")
    for name, pin in LOCK_PINS.items():
        need(sha((LOCK_SOURCE/name).read_bytes()) == pin, "original book owner source changed")
    sys.path.insert(0, str(LOCK_SOURCE))
    import equipment as owner
    import b1_transport
    need(Path(owner.__file__).resolve() == (LOCK_SOURCE/"equipment.py").resolve() and
         Path(b1_transport.__file__).resolve() == (LOCK_SOURCE/"b1_transport.py").resolve() and
         owner.BOOK.resolve() == BOOK.resolve(), "different original lock or ledger")
    return owner


def now():
    return datetime.now(timezone.utc)


def stamp(t):
    return t.astimezone(timezone.utc).isoformat(timespec="microseconds")


def instant(word):
    word = word.replace("Z", "+00:00")
    word = re.sub(r"\.(\d+)(?=[+-]\d\d:\d\d$)", lambda m: "." + (m[1] + "000000")[:6], word)
    value = datetime.fromisoformat(word)
    need(value.tzinfo is not None, "missing ledger UTC offset")
    return value.astimezone(timezone.utc)


def domain_roles(device):
    # Recognise joint devices in either direction, including a shared Spark prefix.
    s = re.sub(r"[\s_-]+", "", device).casefold()
    if "spark" not in s:
        return ()
    found = set(re.findall(r"spark([ab])", s))
    joint = re.search(r"spark([ab])(?:[+/&,，、]|and|和|与|及)+(?:spark)?([ab])", s)
    if joint:
        found.update(joint.groups())
    return tuple(sorted(x.upper() for x in found))


def scan(data, ticket, requested, at, boundary=BASE_LINES):
    lines = [r.decode("utf-8") for r in data.removeprefix(b"\xef\xbb\xbf").splitlines()]
    previous = {}
    hits = {r:[] for r in requested}
    opened = {}
    for number, line in enumerate(lines, 1):
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 3:
            continue
        device, tag = parts[-2:]
        roles = domain_roles(device)
        if not set(roles).intersection(requested):
            continue
        match = ISO.fullmatch(parts[0])
        if not match:
            if number > boundary and re.search(r"\b(RESERVED|RELEASED|UNKNOWN)\b", parts[0]):
                raise ValueError("unresolved device row #" + str(number))
            continue
        signed_at = instant(match[1])
        state = "RESERVED" if match[3] else "RELEASED"
        try:
            end = instant(match[3]) if match[3] else None
        except ValueError:
            if number > boundary:
                raise
            continue
        rec = dict(number=number, row=line, row_sha256=sha(line.encode("utf-8")), ticket=tag,
                   state=state, utc=match[1], device=device)
        if end is not None:
            rec["until"] = match[3]
        if tag == ticket:
            for r in set(roles).intersection(requested):
                hits[r].append(rec)
        for r in requested:
            if device == "Spark " + r:
                previous[r] = rec
        key = re.sub(r"\s+","",device).casefold(), tag
        if state == "RESERVED":
            if number > boundary or end > at:
                opened.setdefault(key, []).append(rec)
        elif key in opened and len(opened[key]) == 1:
            if signed_at >= instant(opened[key][0]["utc"]):
                del opened[key]
    return previous, hits, [r for values in opened.values() for r in values]


def check_clearance(clear, role, ticket, reserve, root, lease_pin):
    need(clear.get("ticket") == ticket and clear.get("node") == HOSTS[role] and
         clear.get("row_sha256") == reserve["row_sha256"] and clear.get("lease_sha256") == lease_pin,
         "clearance belongs to a different booking or lease")
    need(bool(re.fullmatch(r"[a-f0-9]{64}",lease_pin)), "invalid full lease SHA")
    if "physically_clear" in clear:
        need(clear.get("physically_clear") is True and clear.get("owner") == "Cedar" and
             clear.get("owner_thread") == CEDAR and clear.get("ledger_writer") == "Codex" and
             clear.get("gpu_uuid") == GPUS[role] and clear.get("live_lease_drift") is False and
             clear.get("live_lease_sha256") == lease_pin and clear.get("compute") == [] and
             clear.get("running_containers") == [] and clear.get("worker_alive_same_birth") is False and
             clear.get("supervisor_alive_same_birth") is False, "single-node clearance is incomplete")
    else:
        need(clear.get("clear") is True and clear.get("device_idle") is True and
             clear.get("registered_links_restored") is True and clear.get("role") == role and
             clear.get("issue_sha256") == root["files"]["ISSUE.json"] and
             clear.get("package_sha256") == root["files"][ticket + ".zip"], "dual-node clearance is incomplete")
        if clear.get("business_not_started") is True:
            need(clear.get("admission_settled") is True and clear.get("supervisor_absent") is True,
                 "unsettled pre-start")
            site = clear["site"]
        else:
            need(clear.get("supervisor_alive") is False and clear.get("waiter_alive") is False and
                 clear["supervisor_wait"].get("waited") is True, "process wait missing")
            end = clear["process_exit"]
            need(end.get("container_waited") is True or end.get("created_only") is True or
                 end.get("owned_start_intent") is False, "container terminal missing")
            site = clear["occupancy"]
        need(all(site.get(k) == [] for k in ("compute_pids","running_containers","listeners")), "device still occupied")


def original_inputs(ticket, base_dir):
    root = pinned(base_dir/"ROOT-ISSUE.json", ROOTS[ticket])
    issue = pinned(base_dir/"ISSUE.json", root["files"]["ISSUE.json"])
    need(all(x.get("ticket") == ticket and x.get("ledger_writer") == "Codex" and
             x.get("launcher") == "Cedar" and x.get("launcher_thread") == CEDAR for x in (issue, root)),
         "different ticket, ledger writer or launcher")
    return root, issue


def mutate(owner, ticket, root, issue, action, roles, request, job_dir, at=now,
           base_bytes=BASE_BYTES, base_sha=BASE_SHA, boundary=BASE_LINES):
    package = root["files"][ticket+".zip"]
    iq = root["files"]["ISSUE.json"]
    with owner.exclusive_book() as book:
        book.seek(0)
        original = book.read()
        need(len(original) >= base_bytes and sha(original[:base_bytes]) == base_sha,
             "book differs from its independently measured original prefix")
        previous,hits,opened = scan(original, ticket, roles, at(), boundary)
        need(set(previous) == set(roles), "device predecessor missing")
        if action == "observe":
            return {"sha256":sha(original),"bytes":len(original),"lines":len(original.splitlines()),
                    "latest":{r:{k:v[k] for k in ("number","state","row_sha256")} for r,v in previous.items()},
                    "same_ticket_rows":{r:[v["number"] for v in hits[r]] for r in roles},
                    "known_outstanding_rows":[v["number"] for v in opened],"historical_2771":"UNPROVEN"}
        need(request["ticket"] == ticket and request["issue_sha256"] == iq, "different operator instruction")
        if action == "reserve":
            need(not opened, "current overlapping device booking(s): " + ",".join(str(v["number"]) for v in opened))
            need(all(not hits[r] and previous[r]["state"]=="RELEASED" for r in roles),
                 "ticket already used or prior device unresolved")
            for r in roles:
                q = pinned(job_dir/("qualified-"+r+".json"), request["qualified_sha256"][r])
                need(q.get("ticket") == ticket and q.get("node") == HOSTS[r] and q.get("gpu_uuid") == GPUS[r]
                     and q.get("owner_thread") == CEDAR and q.get("owner") == "Cedar" and q.get("cpu_exit") == 0
                     and q.get("cpu_oom") is False and q.get("cpu_gpu_requests") == 0 and q.get("cpu_runtime") == "runc"
                     and q.get("issue_sha256") == iq and q.get("package_sha256") == package,
                     "target qualification is not for this delivery and device")
            if ticket == "native-kv-expert-repair-b-w01-r01":
                stock_tag = "native-kv-expert-stock-b-w01-r01"
                stock = pinned(job_dir/"stock-RELEASED.json",request["stock_release_sha256"])
                stock_rows = scan(original,stock_tag,["B"],at(),boundary)[1]["B"]
                need(len(stock_rows)==2 and stock_rows[0]["state"]=="RESERVED" and stock_rows[1]["state"]=="RELEASED"
                     and stock.get("state")=="RELEASED" and stock.get("ticket")==stock_tag
                     and stock.get("ledger_writer")=="Codex" and stock.get("row_sha256")==stock_rows[1]["row_sha256"]
                     and stock.get("reserved_row_sha256")==stock_rows[0]["row_sha256"]
                     and bool(re.fullmatch(r"[0-9a-f]{64}",stock["clearance_sha256"])), "signed stock return missing")
        else:
            role = roles[0]
            prev = previous[role]
            need(len(hits[role]) == 1 and hits[role][0] == prev and prev["state"] == "RESERVED"
                 and prev["row_sha256"] == request["reserved_row_sha256"], "different outstanding reservation")
            clear = pinned(job_dir/("clearance-"+role+".json"),request["clearance_sha256"])
            check_clearance(clear, role, ticket, prev, root, request["lease_sha256"])
            prose = request["body"]
            need(prose.strip()==prose and prose.endswith("Ledger writer Codex.") and not any(c in prose for c in "|\r\n"),
                 "invalid signed release text")
        attempt = job_dir/("reserve" if action == "reserve" else "release-"+roles[0])
        attempt.mkdir(exist_ok=False)
        save(attempt/"intent.json",{"ticket":ticket,"action":action,"roles":roles,"issue_sha256":iq,
                                   "writer":"Codex","before_sha256":sha(original),"utc":stamp(at())})
        current = original
        records = {}
        for role in roles:
            start = at()
            utc = stamp(start)
            if action=="reserve":
                until=stamp(start+timedelta(minutes=issue["window_minutes"]))
                body=(issue["nodes"][role] if "nodes" in issue else issue)["reservation_text"]
                need(body.endswith("Ledger writer Codex.") and not any(c in body for c in "|\r\n"), "invalid reserve text")
                head=utc+" RESERVED until "+until
            else:
                need(start>=instant(previous[role]["utc"]), "Windows release clock precedes reserve")
                body=request["body"]
                head=utc+" RELEASED"
            row=" | ".join((head,body,"Spark "+role,ticket))
            before=current
            put(attempt/(role+"-before.raw"),before)
            after_pin=owner.append_lines(book,before,[row])
            book.seek(0)
            current=book.read()
            need(current==before+b"\n"+row.encode("utf-8")+b"\n" and sha(current)==after_pin, "different appended bytes")
            put(attempt/(role+"-after.raw"),current)
            pred=previous[role]
            rec=dict(ticket=ticket,role=role,node=HOSTS[role],number=len(current.splitlines()),row=row,
                     row_sha256=sha(row.encode("utf-8")),utc=utc,body=body,ledger_writer="Codex",issue_sha256=iq,
                     state="RESERVED" if action=="reserve" else "RELEASED",previous_number=pred["number"],
                     previous_row_sha256=pred["row_sha256"],previous_state=pred["state"],
                     book_before_sha256=sha(before),book_after_sha256=after_pin)
            if action=="reserve":
                rec.update(until=until,previous_release_number=pred["number"],previous_release_sha256=pred["row_sha256"])
            else:
                rec.update(reserved_number=pred["number"],reserved_row_sha256=pred["row_sha256"],
                           clearance_sha256=request["clearance_sha256"],lease_sha256=request["lease_sha256"])
            records[role]=rec
        for role,rec in records.items():
            rec["current_book_sha256"]=sha(current)
            save(attempt/(role+".json"),rec)
        save(attempt/"complete.json",records)
        return records


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("observe","reserve","release"))
    p.add_argument("ticket",choices=sorted(ROOTS))
    p.add_argument("--role",choices=("A","B"))
    p.add_argument("--request-sha256")
    args=p.parse_args()
    need(Path(__file__).resolve().parent==DEPLOY.resolve(),"unexpected Windows operator directory")
    folder=DEPLOY/args.ticket
    root,issue=original_inputs(args.ticket,folder)
    roles=list(root["reservation_text_by_role"])
    suffix="reserve" if args.action=="reserve" else "release-"+str(args.role)
    req=None
    if args.action!="observe":
        req=pinned(folder/("request-"+suffix+".json"),args.request_sha256)
    if args.action=="release":
        need(args.role in roles,"release must identify the reserved device")
        roles=[args.role]
    else:
        need(args.role is None,"reservations verify all ticket devices in one lock")
    print(json.dumps(mutate(equipment(),args.ticket,root,issue,args.action,roles,req,folder),
                     ensure_ascii=True,sort_keys=True))

if __name__=="__main__":
    main()
