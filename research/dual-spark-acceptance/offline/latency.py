"""Score real transfer attempts on the initiating node's monotonic clock."""
import math
from collections import Counter, defaultdict

ROUTES = {"kv5":("B","A",5.), "kv30":("B","A",20.), "recall":("A","B",20.), "cue":("A","B",None)}
NEGATIVES = ("duplicate","expired","echo","late_withdrawn","wrong_donor","no_match")


def rank(xs, p):
    return sorted(xs)[max(0, math.ceil(len(xs)*p)-1)] if xs else None


def quantiles(xs):
    return {name:rank(xs,p) for name,p in (("p50",.5),("p95",.95),("p99",.99),("max",1.))}


def sample(r):
    source, peer, _ = ROUTES[r["route"]]
    if (r["initiator"],r["peer"]) != (source,peer) or r["thermal"] not in ("warm","cold","warmup"):
        raise ValueError("wrong direction or thermal condition")
    if r["mode"] not in ("solo","duplex") or not r["clock_id"] or r["start_ns"] < 0:
        raise ValueError("invalid mode or originating clock")
    if (r.get("event_version") is None or not all(r.get(k) for k in ("uid","source_id","request_id","expires_id"))
        or r["tx_bytes"] < 0 or not isinstance(r["tx_bytes"],int)):
        raise ValueError("incomplete transfer identity")
    if r["status"] not in ("ok","lost","timeout","error","rejected"):
        raise ValueError("unknown attempt outcome")
    if r["status"] != "ok":
        return None
    end = r["end_ns"]
    if (r["end_clock_id"] != r["clock_id"] or r["end_host"] != source or end < r["start_ns"]
        or not r["ack_id"] or r["ack_for"] != r["request_id"] or r["tx_bytes"] != r["rx_bytes"]
        or r["rx_bytes"] <= 0 or r["tx_sha256"] != r["rx_sha256"] or len(r["tx_sha256"]) != 64):
        raise ValueError("ACK, landed bytes or same-origin clock mismatch")
    route = r["route"]
    if route in ("kv5","kv30"):
        tokens = r["payload_tokens"]
        expected_format, bytes_per_token = {"kv5":("global_raw_bf16",10240),
                                            "kv30":("native_kv_bf16",225280)}[route]
        if (r["payload_format"] != expected_format or tokens not in (385,389,391)
            or r["tensor_bytes"] != tokens * bytes_per_token or r["rx_bytes"] < r["tensor_bytes"]):
            raise ValueError("wrong registered KV payload geometry")
    edges = {"kv5":("kv_ready","peer_gpu_ack"), "kv30":("kv_ready","peer_gpu_ack"),
             "recall":("cue_sent","local_old_kv_gpu_ready"), "cue":("cue_sent","peer_cue_ack")}
    if (r["start_event"],r["end_event"]) != edges[route]:
        raise ValueError("wrong latency endpoints")
    if route != "cue" and (not r.get("gpu_ready_fence") or r["gpu_ready_host"] != "A"):
        raise ValueError("missing A GPU-ready signal")
    if route == "recall" and (r["reencoded"] is not False or not r.get("cached_event_id") or r["cue_tx_bytes"] <= 0):
        raise ValueError("recall did not use the pre-encoded original")
    if route == "cue" and r.get("registered_as_event") is not False:
        raise ValueError("reverse cue represented as sensory evidence")
    return (end-r["start_ns"])/1e6


def duplex_key(r):
    return r.get("measurement_stage_nonce", r.get("pair_id")), r.get("duplex_id")


def duplex_valid(rows):
    if len(rows)!=2:
        return False
    a,b = rows
    if any(r["status"] != "ok" or r.get("overlap_source") != "A_link_records" for r in rows):
        return False
    if (a["initiator"] == b["initiator"] or a.get("peer_uid") != b["uid"] or b.get("peer_uid") != a["uid"]):
        return False
    w = a.get("overlap")
    if not w or w != b.get("overlap") or w.get("host") != "A" or not w.get("clock_id"):
        return False
    spans = w.get("spans",{})
    if set(spans) != {a["uid"],b["uid"]} or any(len(s)!=2 or s[0]>=s[1] for s in spans.values()):
        return False
    ns = max(0, min(s[1] for s in spans.values()) - max(s[0] for s in spans.values()))
    return ns > 0 and all(r.get("overlap_ns") == ns for r in rows)


EXPECTED_REASON = dict(duplicate="duplicate", expired="expired", echo="wrong peer direction",
                       late_withdrawn="withdrawn", wrong_donor="differs from the trusted capture",
                       no_match="trusted index returned miss")


def control_outcome(row):
    accepted = row.get("accepted")
    matched = row.get("expected_reason_met")
    outcome = row.get("outcome")
    if accepted is True:
        return "accepted"
    if accepted is None:
        if matched is not None or outcome not in (None, "attempted", "interrupted"):
            raise ValueError("unsettled control has a contradictory terminal observation")
        return "interrupted"
    if accepted is not False or (matched is not None and type(matched) is not bool):
        raise ValueError("invalid negative-control outcome")
    if outcome not in (None, "expected_refusal", "observed_refusal", "different_refusal"):
        raise ValueError("rejected control has a contradictory outcome")
    # Older rows carried only the actual BridgeError or the observed index miss.
    reason = row.get("reason") or ""
    correct = EXPECTED_REASON[row["kind"]] in reason and matched is not False and outcome != "different_refusal"
    return "correct_refusal" if correct else "wrong_reason"


def score(rows, controls):
    groups = defaultdict(list)
    duplex = defaultdict(list)
    seen, requests, acks = set(),{},{}
    for r in rows:
        if r["uid"] in seen:
            raise ValueError("duplicate observation UID")
        seen.add(r["uid"])
        origin = (r["initiator"],r["clock_id"],r["start_ns"],r["source_id"],r["mode"],r["thermal"])
        for value, index in ((r["request_id"],requests),(r.get("ack_id"),acks)):
            if not value:
                continue
            prior=index.setdefault(value,[])
            if prior and (len(prior)!=1 or {prior[0][0],r["route"]}!={"cue","recall"} or prior[0][1]!=origin):
                raise ValueError("duplicate physical request or ACK")
            prior.append((r["route"],origin))
        ms = sample(r)
        deadline = r.get("deadline_ns")
        if deadline is not None and deadline < r["start_ns"]:
            raise ValueError("deadline precedes start")
        groups[(r["route"],r["mode"],r["thermal"])].append((r,ms))
        if r["mode"] == "duplex":
            if not r.get("duplex_id") and r["status"] == "ok":
                raise ValueError("unpaired concurrent attempt")
            if r.get("duplex_id"):
                duplex[duplex_key(r)].append(r)
    valid = {k for k,v in duplex.items() if duplex_valid(v)}
    report = {}
    for key, series in sorted(groups.items()):
        route, mode, thermal = key
        times = [v for _,v in series if v is not None]
        outcomes = Counter(r["status"] for r,_ in series)
        limits = [r for r,_ in series if r.get("deadline_ns") is not None]
        late = sum(r["end_ns"] > r["deadline_ns"] for r in limits if r["status"]=="ok")
        # A lost attempt is censored above any finite service target for the all-attempt bound.
        tail = rank([float("inf") if ms is None else ms for _,ms in series],.95)
        target = ROUTES[route][2]
        coverage = all(duplex_key(r) in valid for r,_ in series) if mode=="duplex" else True
        verdict = "DESCRIPTIVE"
        if thermal=="warm" and mode=="solo" and target is not None:
            verdict = ("INCONCLUSIVE" if len(times)<100 else "PASS" if tail<=target else "ABOVE_TARGET")
        if not coverage:
            verdict = "INCONCLUSIVE"
        completed = [r for r,ms in series if ms is not None]
        report["/".join(key)] = dict(attempts=len(series),completed=len(times),outcomes=dict(outcomes),
             latency_ms=quantiles(times),all_attempt_p95_ms=tail if math.isfinite(tail) else "unbounded",
             sent_bytes=sum(r["tx_bytes"] for r,_ in series),
             landed_bytes=sum(r.get("rx_bytes",0) for r,_ in series),
             landed_bytes_per_completion=sorted({r["rx_bytes"] for r in completed}),
             deadline_observed=len(limits),late_completions=late if limits else None,
             timeouts=outcomes["timeout"],lost=outcomes["lost"],genuine_duplex=coverage if mode=="duplex" else None,
             target_p95_ms=target,decision=verdict)
    neg = {}
    for name in NEGATIVES:
        subset=[r for r in controls if r["kind"]==name]
        counts = Counter()
        for r in subset:
            if r["uid"] in seen or not r["uid"] or not r.get("source_id"):
                raise ValueError("invalid negative-control identity")
            seen.add(r["uid"])
            counts[control_outcome(r)] += 1
        neg[name] = dict(attempts=len(subset), rejected=counts["correct_refusal"]+counts["wrong_reason"],
                         correct_refusal=counts["correct_refusal"], wrong_reason=counts["wrong_reason"],
                         accepted=counts["accepted"], interrupted=counts["interrupted"])
    if any(r["kind"] not in NEGATIVES for r in controls):
        raise ValueError("unknown control")
    primary = [report.get(route+"/solo/warm",{}).get("decision","INCONCLUSIVE") for route in ("kv5","kv30","recall")]
    coverage = {r:dict(cold=report.get(r+"/solo/cold",{}).get("completed",0),
                       concurrent=any(k[0]==r and k[1]=="duplex" and any(ms is not None and duplex_key(x) in valid for x,ms in v)
                                      for k,v in groups.items())) for r in ROUTES}
    enough = all(v["cold"] and v["concurrent"] for v in coverage.values())
    all_neg = all(v["attempts"] and v["attempts"]==v["correct_refusal"] for v in neg.values())
    problem = any(v["accepted"] or v["wrong_reason"] for v in neg.values())
    decision = ("FAILED_CONTROL" if problem else "ABOVE_TARGET" if "ABOVE_TARGET" in primary
                else "PASS" if primary==["PASS"]*3 and enough and all_neg else "INCONCLUSIVE")
    return dict(groups=report,coverage=coverage,negative_controls=neg,physical_requests=len(requests),decision=decision)
