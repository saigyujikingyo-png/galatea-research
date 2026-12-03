"""Read back a Windows ledger row. This tool has no ledger writer or device client."""
from datetime import datetime, timedelta
import hashlib
import re

from pack_physical import BODY, TAG


def require_digest(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("invalid external digest")
    return value


def windows_clock(value):
    pattern = r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{6}\+00:00"
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise ValueError("expected Windows UTC with six fractional digits")
    result = datetime.fromisoformat(value)
    if result.utcoffset() != timedelta(0):
        raise ValueError("expected UTC")
    return result


def verify(observed, *, previous, state, body, clearance_sha256=None, current_book_sha256=None):
    return verify_ledger_row(observed, previous=previous, state=state, body=body,
                             ticket=TAG, reservation_body=BODY, window_minutes=45,
                             clearance_sha256=clearance_sha256, current_book_sha256=current_book_sha256)


def verify_ledger_row(observed, *, previous, state, body, ticket, reservation_body, window_minutes,
                      clearance_sha256=None, current_book_sha256=None):
    """Both inputs contain independently read number, row_sha256 and post-write whole-file SHA."""
    if state not in ("RESERVED", "RELEASED") or not isinstance(body, str) or not body or any(c in body for c in "|\r\n"):
        raise ValueError("invalid state or literal row body")
    if (type(observed["number"]) is not int or type(previous["number"]) is not int
            or observed["number"] <= previous["number"] or observed["previous_number"] != previous["number"]
            or type(observed["previous_number"]) is not int):
        raise ValueError("unexpected physical line numbers")
    expected_book = previous["book_after_sha256"] if current_book_sha256 is None else current_book_sha256
    if (observed["previous_row_sha256"] != require_digest(previous["row_sha256"]) or
            observed["book_before_sha256"] != require_digest(expected_book)):
        raise ValueError("ledger history differs")
    # The authority at the sole ledger may explicitly reconcile an intervening other-device row
    # before subsequent use. Always compare the approved, current whole-file predecessor.
    require_digest(observed["book_after_sha256"])
    if observed["book_after_sha256"] == observed["book_before_sha256"]:
        raise ValueError("ledger bytes did not change")
    start = windows_clock(observed["utc"])
    prefix = observed["utc"] + " " + state
    if state == "RESERVED":
        if body != reservation_body or previous.get("state") != "RELEASED":
            raise ValueError("reservation scope or previous state")
        until = windows_clock(observed["until"])
        if until - start != timedelta(minutes=window_minutes):
            raise ValueError("wrong booking duration")
        prefix += " until " + observed["until"]
    else:
        require_digest(clearance_sha256)
        if previous.get("ticket") != ticket or previous.get("state") != "RESERVED" or start < windows_clock(previous["utc"]):
            raise ValueError("release does not follow this reservation")
    expected = f"{prefix} | {body} | Spark B | {ticket}"
    if (observed["row"] != expected or expected.count("|") != 3 or
            hashlib.sha256(expected.encode("utf-8")).hexdigest() != require_digest(observed["row_sha256"])):
        raise ValueError("original row or its external SHA differs")
    receipt = dict(observed, ticket=ticket, ledger_writer="Claude", state=state)
    if state == "RESERVED":
        receipt.update(previous_release_number=previous["number"], previous_release_sha256=previous["row_sha256"])
    else:
        receipt["clearance_sha256"] = clearance_sha256
    return receipt
