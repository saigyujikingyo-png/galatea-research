"""Consume the independently pinned Windows custodian's prefix evidence for an expert arm."""
import hashlib
import json
import re

from expert_evidence import check, utc_instant


REQUEST = "286589d4a77bece892fd394827b8f511c9fecf824a980c741a10b995c5f6f809"
DECISION = "0c2a44756bf0a97f1d56ee57b2523d49f1c2ae1945893fbed60b490043e5dbfc"
WITNESS_TOOL = {"name": "ledger_prefix_witness.py", "sha256": "fdb0da48dc4627ae2ef0486814928e4b8cdd370f885d5982c594f80691a0b1e0"}
BOUNDARY = {"line": 2771, "bytes": 562641, "sha256": "ee5431a2c3d88278e1108b7bc8a332fc787c7cba5f7b221a1ffc8fc2f4c4cd8b",
            "row_sha256": "cf665de39bfc05d2ddb5fc6620ba035052322a1ed82184d686f901a4fec05a09"}
UNCLEAR = {"near_miss", "conflicts", "orphan_releases", "time_anomalies", "undecodable",
           "other_device_rows_mentioning_device", "free_form_device_lines"}


class MissingPrefix(ValueError):
    """An independent part of the occupancy chain is still absent."""


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pinned(path, pin, label):
    if path is None or not pin:
        raise MissingPrefix(label + " or its independent SHA missing")
    check(isinstance(pin, str) and re.fullmatch("[0-9a-f]{64}", pin), label + " SHA syntax")
    try:
        data = path.read_bytes()
    except FileNotFoundError as exc:
        raise MissingPrefix(label + " file unavailable") from exc
    check(sha(data) == pin, label + " file SHA differs")
    return json.loads(data)


def bytes_and_sha(value):
    size, digest = value["bytes"], value["sha256"]
    check(type(size) is int and size >= 0 and isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}",digest),
          "invalid Windows byte prefix")
    return {"bytes":size, "sha256":digest}


def anomalies(witness):
    unclear = witness["unclear"]
    check(unclear.keys() == UNCLEAR, "unknown or missing custodian anomaly classes")
    result = {}
    for name, entries in unclear.items():
        if name == "free_form_device_lines":
            check(type(entries["count"]) is int and entries["count"] == len(entries["rows"]),
                  "free-form list/count mismatch")
            entries = entries["rows"]
        check(isinstance(entries,list),"invalid " + name + " evidence")
        if entries:
            result[name] = entries
    if witness["target_ticket_rows_before"]:
        result["earlier_target_ticket"] = witness["target_ticket_rows_before"]
    return result


def read_native(path, pin, host, write):
    """Bind the target and the exact bytes immediately before and through its write to an independent source."""
    doc = pinned(path, pin, "custodian open-before witness")
    check(doc["request_sha256"] == REQUEST and doc["tool"] == WITNESS_TOOL and doc["writes_to_book"] is False,
          "different Windows prefix producer or contract")
    target = doc["target"]
    tag = host["ticket"]
    check((target["number"], target["row_sha256"], target["device"], target["ticket_sha256"], target["utc"])
          == (host["reservation_number"],host["row_sha256"],"Spark B",sha(tag.encode()),host["reserved_utc"])
          and target.get("ticket",tag)==tag and target["near_miss"] is False
          and utc_instant(target["utc"]) < utc_instant(target["until"]), "prefix target, device, row or TAG differs")
    checks = doc["checks"]
    check(checks.get("target_not_near_miss") is True and checks.get("prefix_before_target_write_found") is True
          and all(ok is True for ok in checks.values()), "custodian reported failed write-prefix checks")
    prefix = doc["prefix"]
    before = bytes_and_sha(prefix["before_target_write"])
    after = bytes_and_sha(prefix["through_target_row"])
    book = bytes_and_sha(doc["book"])
    check(before["bytes"] < after["bytes"] <= book["bytes"] and type(doc["book"]["physical_lines"]) is int
          and target["number"] <= doc["book"]["physical_lines"] and doc["book"]["kind"] in ("windows_original","file"),
          "invalid witness cut or target extents")
    check(prefix["before_target_write"] in prefix["candidates"], "write prefix not among physical boundaries")
    for basis in prefix["basis"]:
        check(basis in ("receipt","before_snapshot","only_candidate"),"unknown basis for pre-write bytes")
    if "receipt" in prefix["basis"]:
        receipt = prefix["receipt"]
        check(receipt["file_sha256_before"]==before["sha256"] and
              all(receipt[key] is True for key in ("before_found","line_number_equal","line_sha256_equal",
                  "after_sha256_equal","bytes_added_equal")), "reservation write receipt disagrees")
    if "before_snapshot" in prefix["basis"]:
        snap = prefix["before_snapshot"]
        check(bytes_and_sha(snap)==before and snap["equals_a_candidate"] is True
              and ("receipt" not in prefix["basis"] or snap["equals_receipt_prefix"] is True),
              "independent before snapshot disagrees")
    if write is None:
        raise MissingPrefix("independent before/through reservation bytes unavailable")
    check(before in write["before_candidates"] and after == write["through"],
          "before/through bytes disagree with signed booking or projection")
    if book["bytes"]==write["snapshot"]["bytes"]:
        check(book==write["snapshot"],"same-sized Windows snapshots differ")
    check(target["until"] == write["until"], "reservation window differs from prefix witness")
    if doc["book"]["kind"]=="windows_original":
        check(bool({"receipt","before_snapshot"}.intersection(prefix["basis"])),
              "original Windows write lacks its receipt or before snapshot")
    else:
        check(bool(prefix["basis"]),"no fixture pre-write basis")
    unclear = anomalies(doc)
    opened = {}
    for name in ("open_at_target","related_open_at_target"):
        entries=doc[name]
        check(isinstance(entries,list),"invalid open list")
        for item in entries:
            n=item["number"]
            check(type(n) is int and 0<n<target["number"] and
                  all(isinstance(item[k],str) and re.fullmatch("[0-9a-f]{64}",item[k])
                      for k in ("ticket_sha256","row_sha256")), "invalid open reservation row")
        opened[name]=[item["number"] for item in entries]
    check(doc["clean"] is (not any(opened.values()) and not unclear), "clean flag disagrees with listed evidence")
    return doc, {"witness_sha256":pin, "reserved":target["number"], "reserved_row_sha256":target["row_sha256"],
                 "before":before, "through":after, "snapshot":book, "scope":doc["book"]["kind"], **opened,
                 "unclear_counts":{k:len(v) for k,v in unclear.items()}}


def require_early_witness(doc, evidence):
    """Pre-cutover files exercise the real reader on the sealed CPU fixtures."""
    opens=evidence["open_at_target"]
    related=evidence["related_open_at_target"]
    if opens or related:
        raise ValueError(f"unreleased Spark B reservation lines {opens}; related-device reservation lines {related}")
    if evidence["unclear_counts"]:
        raise MissingPrefix("unresolved custodian prefix categories: " + ", ".join(sorted(evidence["unclear_counts"])))
    if doc["book"]["kind"] != "file":
        raise MissingPrefix("historical Windows witness precedes the registered expert boundary")
    return "synthetic"


def require_postcut_witness(doc, evidence):
    """Keep proved post-cut conflicts visible even when an independent carry is still missing."""
    cut = BOUNDARY["line"]
    by_device = {
        key: sorted(row["number"] for row in doc[key] if row["number"] > cut)
        for key in ("open_at_target", "related_open_at_target")
    }
    carry = sorted(row["number"] for key in by_device for row in doc[key] if row["number"] <= cut)
    evidence["legacy_open_numbers_in_native_witness"] = carry
    evidence["new_open_numbers_in_native_witness"] = by_device
    if any(by_device.values()):
        raise ValueError(
            f"unreleased post-boundary reservation: Spark B {by_device['open_at_target']}, "
            f"related devices {by_device['related_open_at_target']}"
        )
    if doc["target_ticket_rows_before"]:
        raise ValueError("earlier ledger rows reuse this expert ticket")
    if carry:
        raise MissingPrefix(f"custodian disposition of formal reservations carried across line {cut}: {carry}")
    raise MissingPrefix(f"independent effective carry at line {cut} and its continuation required")
