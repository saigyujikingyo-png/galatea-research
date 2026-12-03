"""Read, verify and fingerprint an actual Windows booking row for this ticket."""
from pathlib import Path
import sys

from ticket import PREVIOUS_RELEASE, PREVIOUS_ROW, RESERVE_BODY, TAG, WINDOW_MINUTES

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "native-kv-physical"))
from ledger_readback import verify_ledger_row


def verify(observed, *, previous, state, body, clearance_sha256=None, current_book_sha256=None):
    if state == "RESERVED" and (previous["number"] < PREVIOUS_RELEASE or
            (previous["number"] == PREVIOUS_RELEASE and previous["row_sha256"] != PREVIOUS_ROW)):
        raise ValueError("reservation predates the last verified Spark B release or has the wrong row SHA")
    return verify_ledger_row(observed, previous=previous, state=state, body=body,
                             ticket=TAG, reservation_body=RESERVE_BODY, window_minutes=WINDOW_MINUTES,
                             clearance_sha256=clearance_sha256, current_book_sha256=current_book_sha256)
