"""A4 accounting for pre-frame errors and a verifiable two-node cold reference."""
import copy
import json
import sys
from pathlib import Path
from unittest import TestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "offline"))
from frame_attempts import score
from trace_link import join


def failure(uid, route, **fields):
    node = "B" if route.startswith("kv") else "A"
    row = dict(uid=uid, route=route, initiator=node, peer="B" if node=="A" else "A", mode="duplex",
               thermal="warm", duplex_id="d", peer_uid="left" if uid=="right" else "right",
               tx_bytes=0,rx_bytes=0,source_id="s",clock_id=node,start_ns=12,event_version=1,
               frame_bound=False,request_id=None,expires_id=None,local_transport="before_frame",
               transferred_bytes_uncertain=False,status="rejected")
    return dict(row, **fields)


def synthetic():
    t = TestCase()
    left, right = failure("left","kv5"), failure("right","cue")
    res = score([left,right],[])
    assert (res["logical_attempts"],res["physical_requests"],res["bound_wire_requests"]) == (2,0,0)
    assert all(g["attempts"]==1 and not g["genuine_duplex"] for g in res["groups"].values())
    for q in (dict(status="ok"),dict(request_id="fake"),dict(tx_bytes=1),dict(transferred_bytes_uncertain=True)):
        with t.assertRaises(ValueError):
            score([dict(left,**q)],[])
    bound = [dict(left,request_id="p",expires_id="14",frame_bound=True,local_transport="refused"),
             dict(right,request_id="c",expires_id="14",frame_bound=True,local_transport="unsettled",transferred_bytes_uncertain=True)]
    res = score(bound,[])
    assert (res["bound_wire_requests"],res["bound_unsubmitted"],res["physical_requests"],res["submission_unknown"]) == (2,1,0,1)
    res = score(bound,[],[dict(record="tx_unsettled",node="A",message_id="c")])
    assert res["physical_requests"] == 1 and all(not x["genuine_duplex"] for x in res["groups"].values())
    with t.assertRaises(ValueError):
        score([left,dict(right,peer_uid="someone_else")],[])


def cold(folder):
    t=TestCase()
    records=[]
    for node in ("A","B"):
        for stage in ("mount30","a4_large"):
            path=folder/node/"stages"/stage/"receipts.jsonl"
            records.extend(map(json.loads,path.read_bytes().splitlines()))
    base=folder/"B/stages/a4_large/samples.jsonl"
    r,= [x for x in map(json.loads,base.read_bytes().splitlines()) if "first_observation" in x]
    joined,=join([r],records)
    for node,proof in joined["first_observation_by_node"].items():
        import hashlib
        raw=(folder/node/proof["path"]).read_bytes()
        assert proof["sha256"]==hashlib.sha256(raw).hexdigest() and proof["bytes"]==len(raw)
    assert joined["first_observation_by_node"]["A"]!=joined["first_observation_by_node"]["B"]
    mutations=[dict(start_ns=r["start_ns"]+1),dict(uid="different"),dict(ack_id="different"),
        dict(pair_id="other"),dict(mode="duplex"),dict(route="kv5"),dict(thermal="warm"),
        dict(first_observation=dict(r["first_observation"],path="stages/a4_large/first-kv30.json")),
        dict(first_observation=joined["first_observation_by_node"]["A"])]
    for change in mutations:
        with t.assertRaises(ValueError):
            join([dict(r,**change)],records)
    tampered=copy.deepcopy(records)
    next(x for x in tampered if x["node"]=="A" and x["stage"]=="mount30" and x["record"]=="trial_complete")["sample"]["end_ns"]+=1
    with t.assertRaises(ValueError):
        join([r],tampered)


if __name__=="__main__":
    synthetic()
    for folder in sys.argv[1:]:
        cold(Path(folder))
    print("Logical/bound/submitted counts and both cold witnesses verified.")
