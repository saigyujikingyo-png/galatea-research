"""Compare a first return and its lease to the independently supplied issue bindings."""
from datetime import timedelta
import hashlib
import json
import re
import tarfile

from expert_evidence import TAGS, check, utc_instant

import os
import re as _pin_re


def _site_pin(name):
    """Use a trusted release-site binding supplied separately from the return being scored."""
    value = os.environ["GALATEA_READER_" + name]
    if not _pin_re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("invalid external pin: " + name)
    return value


ADMISSION = _site_pin("ADMISSION")
BOOK = _site_pin("BOOK")
DEVICE = _site_pin("DEVICE")
WRITER = "Codex"
HANDOFF = _site_pin("HANDOFF")
OPERATOR = "Codex"
OPERATOR_THREAD = "site-operator-thread"
OPERATOR_AUTHORITY = _site_pin("OPERATOR_AUTHORITY")
# Filled only from both independently supplied codex-operator-r01 physical signatures.
SIGNED = {
    'stock': {
        'root_issue': _site_pin('STOCK_ROOT_ISSUE'),
        'issue': _site_pin('STOCK_ISSUE'),
        'package': _site_pin('STOCK_PACKAGE'),
        'release': _site_pin('STOCK_RELEASE'),
        'reservation_text': os.environ['GALATEA_READER_STOCK_RESERVATION_TEXT'],
    },
    'repair': {
        'root_issue': _site_pin('REPAIR_ROOT_ISSUE'),
        'issue': _site_pin('REPAIR_ISSUE'),
        'package': _site_pin('REPAIR_PACKAGE'),
        'release': _site_pin('REPAIR_RELEASE'),
        'reservation_text': os.environ['GALATEA_READER_REPAIR_RESERVATION_TEXT'],
    },
}


def reservation_text(arm):
    return SIGNED[arm]["reservation_text"]


def check_operator_aliases(original):
    for key, expected in (("owner", OPERATOR), ("owner_thread", OPERATOR_THREAD),
                          ("launcher", OPERATOR), ("launcher_thread", OPERATOR_THREAD)):
        if key in original:
            check(original[key] == expected, "different temporary operator: " + key)
    fields = original.get("row", "").split(" | ")
    if len(fields) == 4:
        for declared in re.findall(r"\bsole\s+launcher(?:\s*[:=]\s*|\s+)([A-Za-z0-9_-]+)", fields[1], re.I):
            check(declared == OPERATOR, "different sole launcher in current row")


def verify_issued_lease(arm, lease):
    check(arm in SIGNED, "exact reissued Codex physical package has not been bound for "+arm)
    pins=SIGNED[arm]
    check_operator_aliases(lease)
    expected={"ticket":TAGS[arm],"node":"compute-3188.example.invalid","owner":OPERATOR,"owner_thread":OPERATOR_THREAD,"ledger_writer":WRITER,
              "issue_sha256":pins["issue"],"package_sha256":pins["package"],
              "input_book_sha256":BOOK,"science_device_sha256":DEVICE}
    for key,value in expected.items():
        check(lease.get(key)==value, "lease differs from the signed "+arm+" job: "+key)
    start,fraction=utc_instant(lease["utc"])
    end,end_fraction=utc_instant(lease["until"])
    check(end==start+timedelta(minutes=30) and end_fraction==fraction,"different authorized window length")
    row=f"{lease['utc']} RESERVED until {lease['until']} | {reservation_text(arm)} | Spark B | {TAGS[arm]}"
    check(lease["row"]==row,"reservation text differs from the signed job")
    return {"operator":lease["owner"],"operator_thread":lease["owner_thread"],"ledger_writer":lease["ledger_writer"],
            "operator_authority_sha256":OPERATOR_AUTHORITY,"root_issue_sha256":pins["root_issue"],"physical_release_manifest_sha256":pins["release"],"issue_sha256":pins["issue"],"package_sha256":pins["package"],
            "input_book_sha256":BOOK,"science_device_sha256":DEVICE}


def bind_first_tar(arm, archive, host, *, allow_unsigned_fixture=False):
    with tarfile.open(archive,"r:*") as stream:
        data=stream.extractfile("lease-pinned.json").read()
    check(hashlib.sha256(data).hexdigest()==host["lease_sha256"],"lease bytes changed since physical verification")
    lease=json.loads(data)
    signature_fields={"issue_sha256","package_sha256","input_book_sha256","science_device_sha256",
                      "owner","owner_thread","launcher","launcher_thread"}
    if allow_unsigned_fixture and signature_fields.isdisjoint(lease):
        return None
    return verify_issued_lease(arm,lease)
