"""Account for a logical A4 attempt that ended before it received a wire identity."""
from collections import Counter, defaultdict
import latency


def before_frame(r):
    if r.get("frame_bound") is not False:
        if r.get("local_transport") == "before_frame":
            raise ValueError("before_frame contradicts binding")
        return False
    source, peer, _ = latency.ROUTES[r["route"]]
    if (r["request_id"] is not None or r["expires_id"] is not None or r.get("ack_id") is not None
            or r["local_transport"] != "before_frame" or r["transferred_bytes_uncertain"] is not False
            or any(type(r[k]) is not int or r[k] != 0 for k in ("tx_bytes", "rx_bytes"))
            or r["status"] not in ("lost", "timeout", "error", "rejected")
            or (r["initiator"], r["peer"]) != (source, peer) or not r.get("source_id")
            or r.get("event_version") is None or not r.get("clock_id")
            or type(r["start_ns"]) is not int or r["start_ns"] < 0
            or (r.get("deadline_ns") is not None and r["deadline_ns"] < r["start_ns"])
            or r["thermal"] not in ("cold", "warm", "warmup") or r["mode"] not in ("solo", "duplex")):
        raise ValueError("invalid pre-frame attempt")
    return True


def score(rows, controls, link_records=()):
    bound, early, disposition = [], defaultdict(list), defaultdict(set)
    ids = set()
    submitted = {(r["node"], r["message_id"]) for r in link_records
                 if r["record"] in ("tx_complete", "tx_unsettled")}
    pairs = defaultdict(list)
    for row in rows:
        uid = row["uid"]
        if not uid or uid in ids:
            raise ValueError("duplicate or missing logical attempt")
        ids.add(uid)
        if row["mode"] == "duplex":
            if not row.get("duplex_id") or not row.get("peer_uid") or row["peer_uid"] == uid:
                raise ValueError("duplex attempt missing its assigned counterpart")
            pairs[latency.duplex_key(row)].append(row)
        if before_frame(row):
            early[row["route"], row["mode"], row["thermal"]].append(row)
            continue
        bound.append(row)
        state = row.get("local_transport")
        mid = row["request_id"]
        if state == "refused":
            if (row["status"] == "ok" or row["tx_bytes"] or row.get("rx_bytes", 0)
                    or row.get("transferred_bytes_uncertain") is not False or (row["initiator"], mid) in submitted):
                raise ValueError("before-post refusal contradicts transport")
            disposition[mid].add("unsubmitted")
        elif row["status"] == "ok" or state == "completed" or (row["initiator"], mid) in submitted:
            disposition[mid].add("submitted")
        else:
            disposition[mid].add("unknown")
    if any(r["uid"] in ids for r in controls):
        raise ValueError("control reuses a logical transfer UID")
    for group in pairs.values():
        if len(group) > 2 or len(group) == 2 and any(r["peer_uid"] != p["uid"] or r["initiator"] == p["initiator"]
                                                     for r,p in (group, group[::-1])):
            raise ValueError("inconsistent duplex partners")
    report = latency.score(bound, controls)
    for (route, mode, thermal), failures in early.items():
        name = "/".join((route, mode, thermal))
        g = report["groups"].setdefault(name, dict(attempts=0, completed=0, outcomes={}, latency_ms=latency.quantiles([]),
            sent_bytes=0, landed_bytes=0, landed_bytes_per_completion=[], deadline_observed=0, late_completions=None,
            timeouts=0, lost=0, genuine_duplex=None, target_p95_ms=latency.ROUTES[route][2], decision="DESCRIPTIVE"))
        counts = Counter(g["outcomes"])
        counts.update(r["status"] for r in failures)
        g.update(outcomes=dict(counts), attempts=g["attempts"] + len(failures), timeouts=counts["timeout"], lost=counts["lost"])
        g["deadline_observed"] += sum(r.get("deadline_ns") is not None for r in failures)
        if g["deadline_observed"] and g["late_completions"] is None:
            g["late_completions"] = 0
        times = [latency.sample(r) for r in bound if (r["route"],r["mode"],r["thermal"]) == (route,mode,thermal)
                 and r["status"] == "ok"]
        tail = latency.rank(times + [float("inf")] * (g["attempts"] - len(times)), .95)
        g["all_attempt_p95_ms"] = "unbounded" if tail == float("inf") else tail
        if mode == "duplex":
            g.update(genuine_duplex=False, decision="INCONCLUSIVE")
        elif thermal == "warm" and g["target_p95_ms"] is not None:
            g["decision"] = "INCONCLUSIVE" if len(times) < 100 else "PASS" if tail <= g["target_p95_ms"] else "ABOVE_TARGET"
        if g["decision"] == "ABOVE_TARGET" and report["decision"] != "FAILED_CONTROL":
            report["decision"] = "ABOVE_TARGET"
    if any("unsubmitted" in states and len(states) > 1 for states in disposition.values()):
        raise ValueError("same wire ID has conflicting submission dispositions")
    known = sum("submitted" in states for states in disposition.values())
    uncertain = sum(states == {"unknown"} for states in disposition.values())
    report.update(logical_attempts=len(ids), before_frame_attempts=sum(map(len,early.values())),
                  bound_wire_requests=len(disposition), bound_unsubmitted=sum(v == {"unsubmitted"} for v in disposition.values()),
                  physical_requests=known, submission_unknown=uncertain, physical_requests_upper_bound=known+uncertain)
    return report
