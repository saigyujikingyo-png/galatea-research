"""Exercise the scorer's Windows-audit input with two signed physical and two synthetic receipts."""
import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from expert_evidence import TAGS
from expert_windows_audit import TOOL, read_ticket_audit, verify_pair_prefix


VISUAL = {
    "parity": "30fd2cdab1e34dbaa179b52f2634644de4ca9a8f05043a481ccdf608b77c990e",
    "refresh": "d3c27a55ce5735a373596f904dd8a61d051c5c01c1dcf2ae2e1bea89113b3589",
}
SYNTHETIC = {
    "stock": "c60265e752e943da7204591a843966872a9fdbe2fa006eca17a7afe4bea18507",
    "repair": "462a11aa8d9cc12c5dcc01aebc8d0aedcd5ee6d223887b27df1038fb614a1b83",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def refusal(call):
    try:
        call()
    except ValueError as exc:
        return str(exc)
    raise AssertionError("accepted inconsistent Windows or physical evidence")


def run(args, tmp):
    assert sha(args.custody / "ledger_audit.py") == TOOL["sha256"]
    actual = {}
    for name, pin in VISUAL.items():
        tag = "native-vision-" + name + "-b-w01-r03"
        src = args.issued / tag
        ret = args.returns / (tag + "-owner-return")
        actual[name] = read_ticket_audit(args.custody / ("ledger-audit-" + tag + ".json"), pin,
            src / "BOOKED.json", src / "RELEASED.json", ticket=tag, first_tar_sha=sha(ret / "raw-return.tar"),
            clearance_sha=sha(ret / "clearance.json"))
    assert [[x["reserved"], x["released"]] for x in actual.values()] == [[2757, 2759], [2761, 2763]]
    synthetic, held = {}, {}
    folder = args.custody / "SYNTHETIC-prior-example"
    for arm, pin in SYNTHETIC.items():
        audit, booked, released = [folder / ("SYNTHETIC-" + name + "-" + arm + ".json")
                                   for name in ("ledger-audit", "BOOKED", "RELEASED")]
        ext = json.loads(released.read_bytes())
        kwargs = {"ticket": TAGS[arm], "first_tar_sha": ext["raw_archive_sha256"], "clearance_sha": ext["clearance_sha256"]}
        synthetic[arm] = read_ticket_audit(audit, pin, booked, released, **kwargs)
        held[arm] = audit, booked, released, kwargs
    stock, repair = synthetic.values()
    assert verify_pair_prefix(stock, repair)
    assert [[x["reserved"], x["released"]] for x in synthetic.values()] == [[7, 11], [15, 17]]

    audit, booked, released, kwargs = held["repair"]
    original = json.loads(audit.read_bytes())
    failures = {"unverified_file": refusal(lambda: read_ticket_audit(audit, "0" * 64, booked, released, **kwargs))}
    for key, wrong in (("first_tar_sha", "0" * 64), ("clearance_sha", "0" * 64)):
        failures[key] = refusal(lambda: read_ticket_audit(audit, SYNTHETIC["repair"], booked, released,
                                                        **{**kwargs, key: wrong}))
    changes = {
        "foreign_interval_release": lambda x: x["role_interval_rows"].append(x["release"]),
        "duplicate_ticket": lambda x: x["ticket_rows"].append(x["release"]),
        "detached_booked": lambda x: x.update(booking_sha256="0" * 64),
        "detached_release": lambda x: x.update(release_sha256="0" * 64),
        "wrong_prefix": lambda x: x["reservation"].update(book_after_sha256="0" * 64),
        "wrong_original_body": lambda x: x["reservation"].update(body="synthetic swapped body"),
        "alias_contradiction": lambda x: x["release"].update(number=11),
        "missing_device_check": lambda x: x["checks"].pop("interval_rows_exactly_the_signed_pair"),
        "failed_body_check": lambda x: x["checks"].update(release_body_is_the_signed_text=False),
        "anomaly": lambda x: x["anomalies"].append({"code": "unparsable_ticket_row"}),
    }
    for name, change in changes.items():
        damaged = deepcopy(original)
        change(damaged)
        path = tmp / (name + ".json")
        path.write_text(json.dumps(damaged), encoding="utf-8")
        failures[name] = refusal(lambda: read_ticket_audit(path, sha(path), booked, released, **kwargs))
    tail = repair["prior_audit"]["device_rows_since"]
    for name, update in (
        ("wrong_stock_audit", {"sha256": "0" * 64}), ("different_book", {"current_book_sha256": "0" * 64}),
        ("another_length", {"current_book_bytes": stock["book_bytes"] + 1}), ("missing_repair_release", {"device_rows_since": tail[:-1]}),
        ("stock_appears_again", {"device_rows_since": [{**tail[0], "ticket": stock["ticket"]}, *tail[1:]]}),
        ("other_row_inside_repair", {"device_rows_since": [tail[0], {**tail[0], "number": 16, "ticket": "synthetic other"}, tail[1]]}),
    ):
        changed = {**repair, "prior_audit": {**repair["prior_audit"], **update}}
        failures[name] = refusal(lambda: verify_pair_prefix(stock, changed))
    assert verify_pair_prefix(stock, {**repair, "prior_audit": None}) is False
    return {"actual_visual_ledger_and_physical_return": actual, "signed_synthetic_stock_and_repair": synthetic,
            "same_ledger_prefix": True, "missing_prefix": "pending", "rejections": failures,
            "physical_expert_requests": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("custody", "issued", "returns", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    with TemporaryDirectory(prefix="expert-windows-owner-check-") as work:
        result = run(args, Path(work))
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, sort_keys=True, indent=2)
        stream.write("\n")
