"""Join RegisteredLink records into one A4 observation. Derive duplex coverage from the two measured spans at A."""
from collections import defaultdict
import hashlib
import json


def cold_original(trial, records):
    """Prove both node-local first observations when a4_large references the earlier mount30."""
    stage, current = trial["measurement_stage_nonce"], trial["pair_id"]
    uid, mid, ack = trial["uid"], trial["request_id"], trial["ack_id"]
    if ((trial["route"], trial["mode"], trial["thermal"], trial["status"]) != ("kv30", "solo", "cold", "ok")
            or uid != stage+"-first-kv30" or trial["event_message_id"] != mid or not mid or not ack or stage == current):
        raise ValueError("unregistered cross-stage cold observation")
    result = {}
    for node in ("A", "B"):
        original, = [r for r in records if r.get("node") == node and r.get("stage") == "mount30"
                     and r.get("stage_nonce") == stage and r["record"] == "trial_complete"]
        collecting, = [r for r in records if r.get("node") == node and r.get("stage") == "a4_large"
                       and r.get("stage_nonce") == current and r["record"] == "stage_start"]
        sample = original["sample"]
        if (sample["uid"] != uid or sample["pair_id"] != stage or sample["measurement_stage_nonce"] != stage
                or sample["request_id"] != mid or sample["ack_for"] != mid or sample["ack_id"] != ack
                or sample["event_message_id"] != mid or sample["clock_id"] != sample["end_clock_id"]
                or not sample["clock_id"] == original["clock_id"] == collecting["clock_id"]
                or original["monotonic_ns"] > collecting["monotonic_ns"] or sample["end_host"] != node
                or sample["actual_local_direction"] != ("rx" if node == "A" else "tx")):
            raise ValueError("cold observation belongs to another request, clock or stage")
        data = (json.dumps(sample, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode()
        result[node] = dict(path="stages/mount30/first-kv30.json", bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        if node == "B" and (sample != {**{k:v for k,v in trial.items() if k!="first_observation"}, "pair_id":stage}
                            or result[node] != trial.get("first_observation")):
            raise ValueError("B first observation or external pointer differs")
        if node == "A":
            receive_sample = sample
    return result, receive_sample


def join(trials, records):
    by = defaultdict(list)
    for r in records:
        name=r["record"]
        if name in ("tx_intent","rx_arrived"):
            mid=r["header"]["message_id"]
        else:
            mid=r.get("message_id")
        if mid:
            by[(r["node"],name,mid)].append(r)

    def one(node, name, mid):
        matches = by[node, name, mid]
        if stage is not None:
            matches = [r for r in matches if r.get("stage_nonce", stage) == stage]
        if len(matches) != 1:
            raise ValueError(f"expected one {node}/{name} for {mid} in {stage}")
        return matches[0]

    def a_span(first, start_key, last, end_key):
        same(first["clock_id"], last["clock_id"])
        begin, end = first[start_key], last[end_key]
        if (not first["clock_id"] or type(begin) is not int or type(end) is not int
                or not 0 <= begin <= end):
            raise ValueError("invalid interval on A's observation clock")
        return first["clock_id"], [begin, end]

    def same(a,b):
        if a != b: raise ValueError("two receipts disagree: "+str((a,b)))

    def header(tx,rx,expected,mid):
        h=tx["header"]
        same(h,rx["header"]);same(h["message_id"],mid);same(h["kind"],expected)
        same(tx["frame_bytes"],rx["frame_bytes"]);same(tx["body_bytes"],rx["body_bytes"])
        return h

    out=[]
    pairs = defaultdict(list)
    seen_uids = set()
    for trial in trials:
        r=dict(trial)
        uid = r["uid"]
        if not uid or uid in seen_uids:
            raise ValueError("duplicate or missing trial UID")
        seen_uids.add(uid)
        is_duplex = r.get("mode") == "duplex"
        stage = r.get("measurement_stage_nonce", r.get("pair_id"))
        reused = "first_observation" in r or (stage is not None and r.get("pair_id", stage) != stage)
        if reused:
            if not r.get("first_observation") or not stage or not r.get("pair_id"):
                raise ValueError("trial mixes two measurement stages")
            proof, a_first = cold_original(r, records)
        claimed = r.pop("overlap", None)
        r.pop("overlap_source", None)
        r.pop("overlap_ns", None)
        r.pop("sidecar_matches", None)
        if r["status"]!="ok":
            # Failed attempts have the signed observation and actual partial byte counts in this row.
            out.append(r)
            continue
        route=r["route"]; mid=r.pop("event_message_id",None); cue=r.pop("cue_message_id",None)
        if route in ("kv5","kv30","recall"):
            tx=one("B","tx_intent",mid);rx=one("A","rx_arrived",mid)
            h=header(tx,rx,"event",mid)
            ready=one("A","rx_accepted",mid)
            if not ready["device_readable"] or not ready["reply_id"]: raise ValueError("event was not GPU-ready")
            same(ready["clock_id"],rx["clock_id"])
            r.update(tx_bytes=tx["body_bytes"],rx_bytes=rx["body_bytes"],tx_sha256=h["sha256"],rx_sha256=rx["header"]["sha256"],
                     event_version=h["version"],source_id=h["source_id"],expires_id=str(h["expires_ms"]),
                     gpu_ready_host="A",gpu_ready_fence=ready["reply_id"])
        if route in ("kv5","kv30"):
            start=one("B","kv_ready",mid)
            if is_duplex:
                anchor = start
                same(anchor["uid"], uid)
                same(h["in_reply_to"], None)
                observed = a_span(rx, "arrived_ns", ready, "accepted_ns")
            aid=ready["reply_id"]
            atx=one("A","tx_intent",aid);arx=one("B","rx_arrived",aid)
            ah=header(atx,arx,"ready",aid)
            same((ah["in_reply_to"],ah["sha256"],ah["session"],ah["version"],ah["source_id"],ah["epoch"]),
                 (mid,h["sha256"],h["session"],h["version"],h["source_id"],h["epoch"]))
            end=one("B","rx_accepted",aid)
            same(start["clock_id"],end["clock_id"])
            if reused:
                for raw in (start, end, rx, ready, tx, atx, arx):
                    same((raw.get("stage"), raw.get("stage_nonce")), ("mount30", stage))
                same((r["start_ns"], r["end_ns"], r["clock_id"], r["ack_id"], start["uid"]),
                     (start["ready_ns"], end["accepted_ns"], start["clock_id"], aid, uid))
                same((a_first["start_ns"], a_first["end_ns"], a_first["clock_id"]),
                     (rx["arrived_ns"], ready["accepted_ns"], rx["clock_id"]))
                for local in (r, a_first):
                    same((local["actual_local_bytes"], local["actual_local_sha256"]), (rx["body_bytes"], h["sha256"]))
                r["first_observation_by_node"] = proof
            r.update(start_ns=start["ready_ns"],end_ns=end["accepted_ns"],start_event="kv_ready",end_event="peer_gpu_ack",
                     clock_id=start["clock_id"],end_clock_id=end["clock_id"],end_host="B",ack_for=mid,request_id=mid,ack_id=aid)
        else:
            ct=one("A","tx_intent",cue);cr=one("B","rx_arrived",cue)
            ch=header(ct,cr,"focus",cue)
            posted=one("A","tx_complete",cue)
            r.update(clock_id=posted["clock_id"],start_ns=posted["posted_ns"],start_event="cue_sent",request_id=cue)
            if is_duplex:
                anchor = one("A", "cue_intent", cue)
                same(anchor["uid"], uid)
                same(anchor["clock_id"], posted["clock_id"])
            if route=="recall":
                same(one("B", "rx_accepted", cue)["reply_id"], mid)
                if is_duplex:
                    observed = a_span(posted, "posted_ns", ready, "accepted_ns")
                same((h["in_reply_to"],h["session"],h["source_id"],h["epoch"]),
                     (cue,ch["session"],ch["source_id"],ch["epoch"]))
                r.update(end_ns=ready["accepted_ns"],end_event="local_old_kv_gpu_ready",end_clock_id=ready["clock_id"],
                         end_host="A",ack_for=cue,ack_id=mid,cue_tx_bytes=ct["body_bytes"])
            else:
                accepted=one("B","rx_accepted",cue)
                reply=accepted["reply_id"]
                bt=one("B","tx_intent",reply); br=one("A","rx_arrived",reply)
                rh=header(bt,br,bt["header"]["kind"],reply)
                if rh["kind"] not in ("miss","event"): raise ValueError("wrong cue acknowledgement")
                same((rh["in_reply_to"],rh["session"]),(cue,ch["session"]))
                if is_duplex:
                    last, key = br, "arrived_ns"
                    if rh["kind"] == "event":
                        last, key = one("A", "rx_accepted", reply), "accepted_ns"
                        if not last.get("device_readable") or not last.get("reply_id"):
                            raise ValueError("recalled event missing A readiness")
                    observed = a_span(posted, "posted_ns", last, key)
                r.update(end_ns=br["arrived_ns"],end_event="peer_cue_ack",end_clock_id=br["clock_id"],end_host="A",
                         ack_for=cue,ack_id=reply,source_id=ch["source_id"],event_version=ch["epoch"],
                         expires_id=str(ch["expires_ms"]),tx_bytes=ct["body_bytes"],rx_bytes=cr["body_bytes"],
                         tx_sha256=ch["sha256"],rx_sha256=cr["header"]["sha256"])
        if is_duplex:
            if not r.get("duplex_id") or not r.get("peer_uid"):
                raise ValueError("duplex observation missing pair or peer")
            for name in ("request_id", "ack_id"):
                if name in trial:
                    same(trial[name], r[name])
            group = r["duplex_id"]
            if "duplex_id" in anchor:
                same(anchor["duplex_id"], group)
            else:
                suffix = "-kv" if route in ("kv5", "kv30") else "-cue"
                same(uid, group + suffix)  # Current Wave derives both physical UIDs from this group.
            if "stage_nonce" in anchor:
                same(stage, anchor["stage_nonce"])
            session = h["session"] if route in ("kv5", "kv30") else ch["session"]
            pairs[stage, r["duplex_id"]].append((r, observed, session, claimed))
        out.append(r)
    for members in pairs.values():
        if len(members) == 1:  # No measured counterpart, including a failed second leg.
            continue
        if len(members) != 2:
            raise ValueError("ambiguous duplex pair")
        (a, left, first_session, _), (b, right, other_session, _) = members
        same((a["peer_uid"], b["peer_uid"]), (b["uid"], a["uid"]))
        if {a["initiator"], b["initiator"]} != {"A", "B"}:
            raise ValueError("duplex pair lacks opposite initiators")
        same(first_session, other_session)
        same(left[0], right[0])
        spans = {a["uid"]: left[1], b["uid"]: right[1]}
        overlap = dict(host="A", clock_id=left[0], spans=spans)
        ns = max(0, min(s[1] for s in spans.values()) - max(s[0] for s in spans.values()))
        for r, _, _, claimed in members:
            r.update(overlap=overlap, overlap_ns=ns, overlap_source="A_link_records",
                     sidecar_matches=None if claimed is None else claimed == overlap)
    return out


def control_receipts(sidecar, records):
    """Merge a journaled control attempt and its terminal row by physical UID."""
    attempts, terminal, projections = {}, {}, {}
    for entry in records:
        kind = entry["record"]
        if kind not in ("negative_intent", "negative"):
            continue
        row = entry["observation"]
        group = attempts if kind == "negative_intent" else terminal
        if row["uid"] in group:
            raise ValueError("duplicate journal control UID")
        group[row["uid"]] = row
    for row in sidecar:
        if row["uid"] in projections:
            raise ValueError("duplicate projected control UID")
        projections[row["uid"]] = row
    merged = []
    for uid in sorted(attempts.keys() | terminal.keys() | projections.keys()):
        versions = [g[uid] for g in (attempts, projections, terminal) if uid in g]
        if len({(r["kind"], r["source_id"]) for r in versions}) != 1:
            raise ValueError("control UID refers to different operations")
        if uid in terminal and uid in projections:
            old, final = projections[uid], terminal[uid]
            if old.get("outcome") != "attempted":
                for key in ("accepted", "expected_reason_met", "outcome", "reason"):
                    if key in old and key in final and old[key] != final[key]:
                        raise ValueError("control projection contradicts terminal journal")
        merged.append(versions[-1])
    return merged
