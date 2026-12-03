"""Read the ledger owner's pinned per-ticket audit against the original issued receipts."""
import json

from expert_booking import digest, require_sha
from expert_evidence import check, check_writer_text, utc_instant


CONTRACT = "09ec13e5d7b8c73e91a3c710ea93ea9a2c030d96b2d93b23c1c9a27107c7b2f3"
TOOL = {"name": "ledger_audit.py", "sha256": "4f3ee43c387820abdcd1d122108505c111c52f753993a9db3ebb5eaa2bddcab5"}
REQUIRED_CHECKS = {
    "interval_rows_exactly_the_signed_pair", "node", "predecessor_is_the_signed_released_row",
    "release_names_the_reservation", "release_not_after_until", "release_not_before_reservation",
    "release_prefixes_single_append", "reservation_prefixes_single_append",
    "ticket_rows_exactly_the_signed_pair",
}


def read_pinned(path, expected, label):
    require_sha(expected)
    raw = path.read_bytes()
    check(digest(raw) == expected, label + " file SHA differs")
    return json.loads(raw)


def signed_row(original, ticket, state, *, ledger_writer="Claude"):
    row = original["row"]
    parts = row.split(" | ")
    check(len(parts) == 4 and len(row.splitlines()) == 1, state + " row framing")
    number = original["number"]
    expected = {"role": "B", "number": number, "row": row, "row_sha256": digest(row.encode("utf-8")),
                "body": parts[1], "ticket": ticket, "utc": original["utc"], "state": state}
    prefix = original["utc"] + " " + state
    if state == "RESERVED":
        expected["until"] = original["until"]
        prefix += " until " + original["until"]
    check(type(number) is int and number > 0, state + " physical number")
    check(parts[0] == prefix and parts[2:] == ["Spark B", ticket], state + " original row identity")
    for key, value in expected.items():
        if key in ("role", "body") and key not in original:
            continue
        check(original.get(key) == value, state + " original field differs: " + key)
    check(original.get("ledger_writer") == ledger_writer and original.get("node", "compute-3188.example.invalid") == "compute-3188.example.invalid",
          state + " original writer or node")
    check_writer_text(expected["body"],ledger_writer)
    return expected


def read_ticket_audit(audit_path, audit_sha, booked_path, released_path, *, ticket, first_tar_sha, clearance_sha):
    audit = read_pinned(audit_path, audit_sha, "Windows owner audit")
    check(audit.get("contract_sha256") == CONTRACT and audit.get("tool") == TOOL, "Windows audit producer or contract")
    check((audit.get("ticket"), audit.get("role"), audit.get("node"), audit.get("ledger_writer"))
          == (ticket, "B", "compute-3188.example.invalid", "Claude"), "Windows audit ticket, role, node or writer")
    if audit.get("complete") is not True or audit.get("anomalies") != []:
        conflicts = [entry.get("numbers") for entry in audit.get("anomalies", [])
                     if isinstance(entry, dict) and entry.get("code") == "interval_rows_not_the_signed_pair"]
        reason = "Windows audit incomplete or anomalous"
        if conflicts:
            reason += f": other Spark B ledger row in signed interval {conflicts}"
        raise ValueError(reason)
    checks = audit["checks"]
    check(REQUIRED_CHECKS <= checks.keys() and all(value is True for value in checks.values()),
          "Windows audit missing or failed a required check")
    require_sha(first_tar_sha)
    require_sha(clearance_sha)
    booked = read_pinned(booked_path, audit["booking_sha256"], "Windows BOOKED")
    released = read_pinned(released_path, audit["release_sha256"], "Windows RELEASED")
    check(audit["first_tar_sha256"] == released["raw_archive_sha256"] == first_tar_sha, "different first TAR")
    check(audit["clearance_sha256"] == released["clearance_sha256"] == clearance_sha, "different clearance")
    reserve, release = signed_row(booked, ticket, "RESERVED"), signed_row(released, ticket, "RELEASED")
    pair = [reserve, release]
    check(audit["ticket_rows"] == pair, "whole-book ticket rows differ from signed pair")
    check(audit["role_interval_rows"] == pair, "closed device interval differs from signed pair")
    count, size = audit["current_line_count"], audit["current_book_bytes"]
    require_sha(audit["current_book_sha256"])
    check(type(count) is int and type(size) is int and size >= count >= release["number"] > reserve["number"],
          "Windows snapshot or physical line order")
    check(utc_instant(reserve["utc"]) <= utc_instant(release["utc"]) <= utc_instant(reserve["until"])
          and utc_instant(reserve["utc"]) < utc_instant(reserve["until"]), "Windows snapshot time order")
    check(released.get("node") == "compute-3188.example.invalid"
          and (released["reserved_number"], released["reserved_row_sha256"]) == (reserve["number"], reserve["row_sha256"]),
          "Windows release names another reservation")
    previous, prev_sha = booked["previous_number"], booked["previous_row_sha256"]
    require_sha(prev_sha)
    check(type(previous) is int and 0 < previous < reserve["number"]
          and booked.get("previous_release_number", previous) == previous
          and booked.get("previous_release_sha256", prev_sha) == prev_sha, "reservation predecessor aliases")
    check(released.get("previous_number", reserve["number"]) == reserve["number"]
          and released.get("previous_row_sha256", reserve["row_sha256"]) == reserve["row_sha256"],
          "release predecessor aliases")
    prefix_end = 0
    for name, row, original in (("reservation", reserve, booked), ("release", release, released)):
        witnessed = audit[name]
        check(all(witnessed.get(k) == v for k, v in row.items()), name + " row aliases")
        before, after = witnessed["book_before_bytes"], witnessed["book_after_bytes"]
        check(type(before) is int and type(after) is int and prefix_end <= before < after <= size,
              name + " byte ranges")
        for key in ("book_before_sha256", "book_after_sha256"):
            require_sha(original[key])
            check(witnessed[key] == original[key], name + " original prefix SHA differs")
        if after == size:
            check(witnessed["book_after_sha256"] == audit["current_book_sha256"], name + " last prefix")
        prefix_end = after
    others = audit["interval_other_lines"]
    last = reserve["number"]
    for item in others:
        n = item["number"]
        check(type(n) is int and last < n < release["number"], "other-device physical line order")
        require_sha(item["row_sha256"])
        last = n
    prior = audit["prior_audit"]
    if prior is not None:
        check(checks.get("prior_audit_book_is_prefix") is True, "missing signed prior prefix")
    return {"ticket": ticket, "audit_sha256": audit_sha, "book_sha256": audit["current_book_sha256"],
            "book_bytes": size, "physical_lines": count, "reserved": reserve["number"], "released": release["number"],
            "reserved_row_sha256": reserve["row_sha256"], "released_row_sha256": release["row_sha256"],
            "reserved_utc": reserve["utc"], "released_utc": release["utc"], "first_tar_sha256": first_tar_sha,
            "clearance_sha256": clearance_sha, "booking_sha256": audit["booking_sha256"],
            "release_sha256": audit["release_sha256"], "prior_audit": prior}


def verify_pair_prefix(stock, repair):
    prior = repair["prior_audit"]
    if prior is None:
        return False
    check((prior["sha256"], prior["ticket"], prior["current_book_sha256"], prior["current_book_bytes"])
          == (stock["audit_sha256"], stock["ticket"], stock["book_sha256"], stock["book_bytes"]),
          "repair audit names another stock file or snapshot")
    check(stock["book_bytes"] <= repair["book_bytes"] and stock["physical_lines"] <= repair["physical_lines"]
          and stock["released"] < repair["reserved"]
          and utc_instant(stock["released_utc"]) <= utc_instant(repair["reserved_utc"]), "Windows pair order")
    if stock["book_bytes"] == repair["book_bytes"]:
        check(stock["book_sha256"] == repair["book_sha256"] and stock["physical_lines"] == repair["physical_lines"],
              "same-length snapshots differ")
    expected = [(repair[k], state, repair[k + "_row_sha256"]) for k, state in
                (("reserved", "RESERVED"), ("released", "RELEASED")) if repair[k] > stock["physical_lines"]]
    observed, last = [], stock["physical_lines"]
    for row in prior["device_rows_since"]:
        n, tag, state = row["number"], row["ticket"], row["state"]
        require_sha(row["row_sha256"])
        check(type(n) is int and last < n <= repair["physical_lines"] and isinstance(tag, str) and tag
              and state in ("RESERVED", "RELEASED"), "invalid later device row")
        check(tag != stock["ticket"], "stock ticket reappears after its audited cut")
        check(not repair["reserved"] <= n <= repair["released"] or tag == repair["ticket"],
              "another device row in repair interval")
        if tag == repair["ticket"]:
            observed.append((n, state, row["row_sha256"]))
        last = n
    check(observed == expected, "repair rows differ from the signed prefix tail")
    return True
