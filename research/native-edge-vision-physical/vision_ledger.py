"""Read back either vision ticket's independent Windows CAS, including its actual predecessor."""
from pathlib import Path
import sys
from tickets import ticket
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'native-kv-physical'))
from ledger_readback import verify_ledger_row


def verify(kind, observed, *, previous, state, body, clearance_sha256=None, current_book_sha256=None):
    spec=ticket(kind)
    if state=='RESERVED' and (previous['number']<spec['previous'] or
            (previous['number']==spec['previous'] and previous['row_sha256']!=spec['previous_sha'])):
        raise ValueError('invalid Spark B predecessor')
    return verify_ledger_row(observed,previous=previous,state=state,body=body,ticket=spec['tag'],
                             reservation_body=spec['body'],window_minutes=30,
                             clearance_sha256=clearance_sha256,current_book_sha256=current_book_sha256)
