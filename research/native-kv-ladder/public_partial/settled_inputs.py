"""Read one public 30/18 allocation against Spark A's durable pre-request journal."""
import hashlib
import json

TICKET = "native-kv-public-ab-w01-r02"
ALLOCATION = "c7d70a6fba046f2efb3a661748a110a2c4ec9a79e03600c6a99f2702e146f672"
LANE_SIZE = {"A2": 30, "A3": 18}

def digest(data):
    return hashlib.sha256(data).hexdigest()

def canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()

def read_a_intents(raw, allocation, origin):
    if digest(canonical(allocation)) != ALLOCATION or allocation["ticket"] != TICKET:
        raise ValueError("different signed physical allocation")
    if raw and not raw.endswith(b"\n"):
        raise ValueError("incomplete Spark A journal record; last intent is unresolved")
    registered = {r["uid"]: r for r in allocation["rows"]}
    intents = {}
    for line in raw.splitlines():
        record = json.loads(line)
        if record["role"] != "A" or record["origin"] != origin:
            raise ValueError("journal role or data origin differs")
        if record["kind"] != "intent":
            continue
        uid = record["uid"]
        if uid in intents or uid not in registered or record["row"] != registered[uid]:
            raise ValueError("duplicate intent or intent outside its physical allocation")
        inputs = ("question", "source_records", "question_sha256", "source_sequence_sha256", "input_mode")
        if any(key not in record for key in inputs):
            raise ValueError("issued request lacks its original input evidence")
        if (record["question_sha256"] != digest(record["question"].encode())
                or record["source_sequence_sha256"] != digest(canonical(record["source_records"]))):
            raise ValueError("original intent text or material digest differs")
        intents[uid] = {k: record[k] for k in ("question_sha256", "source_sequence_sha256")}
        intents[uid]["receiver_input"] = record["input_mode"]
    return intents

def scoreable_rows(packet, allocation, intents):
    if (packet["ticket"] != TICKET or packet["allocation_sha256"] != ALLOCATION
            or digest(canonical(allocation)) != ALLOCATION):
        raise ValueError("different ticket or allocation")
    lane = packet["lane"]
    plan = [r for r in allocation["rows"] if r["lane"] == lane]
    if lane not in LANE_SIZE or len(plan) != LANE_SIZE[lane] or len(packet["rows"]) != len(plan):
        raise ValueError("incomplete, extra or wrong-lane physical allocation")
    kept = []
    evidence = {"registered": len(plan), "not_started": [], "issued_unknown": [], "returned": []}
    for expected, row in zip(plan, packet["rows"], strict=True):
        if any(row.get(k) != value for k, value in expected.items()):
            raise ValueError("row differs from its exact ordered allocation key")
        uid = expected["uid"]
        if uid not in intents:
            required = dict(expected, status="incomplete", settlement="not_started", emitted=None)
            if row != required:
                raise ValueError("unissued UID must be the exact unstarted allocation with null emission")
            evidence["not_started"].append(uid)
            continue
        if any(k not in row or row[k] != value for k, value in intents[uid].items()):
            raise ValueError("issued row is missing or differs from its original input")
        if row["status"] == "returned" and isinstance(row.get("emitted"), str) and "settlement" not in row:
            evidence["returned"].append(uid)
        elif row["status"] == "lost" and row.get("settlement") == "UNKNOWN" and row.get("emitted", object()) is None:
            evidence["issued_unknown"].append(uid)
        else:
            raise ValueError("issued row lacks the original returned or UNKNOWN disposition")
        kept.append(row)
    return kept, evidence
