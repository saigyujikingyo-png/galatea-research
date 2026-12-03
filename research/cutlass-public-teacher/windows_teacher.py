"""Ticket adapter for the original Windows exclusive book operator. Root supplies the independent outer pin."""
import argparse
import hashlib
import json
from pathlib import Path
from types import ModuleType
from uuid import UUID
from teacher_contract import BODY, GPU, INPUT, NODE, PAIR, TAG, need

WRITER = "40837decd39ed18b6dd4f9cbaa05d5d1f8180efba52d507d54055826b7ff64e5"
PREVIOUS = "4e74622de6342b36f1288f75b291516b6c8c736e84c8693868fec2680536336a"


def adapter(path):
    raw = path.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == WRITER, "original Windows writer")
    owner = ModuleType("original_teacher_ledger")
    owner.__file__ = str(path)
    exec(compile(raw,str(path),"exec"),owner.__dict__)
    scan = owner.scan
    def verified_scan(raw_book, ticket, roles, at, boundary=owner.BASE_LINES):
        need(ticket == TAG and roles == ["A"], "A-only book operation")
        previous, hits, opened = scan(raw_book,ticket,roles,at,boundary)
        lines = raw_book.removeprefix(b"\xef\xbb\xbf").splitlines()
        need(len(lines) >= 2777 and owner.sha(lines[2776]) == PREVIOUS, "missing actual public02 A return")
        return previous,hits,opened
    owner.scan = verified_scan
    return owner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("observe","reserve","release"))
    parser.add_argument("writer",type=Path)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--root-sha256",required=True)
    parser.add_argument("--request-sha256")
    args = parser.parse_args()
    owner = adapter(args.writer)
    root = owner.pinned(args.folder/"ROOT-ISSUE.json",args.root_sha256)
    issue = owner.pinned(args.folder/"ISSUE.json",root["files"]["ISSUE.json"])
    thread = issue["launcher_thread"]
    need(not root.get("candidate_only") and root.get("issuer") == "Galatea Ubuntu Root" and str(UUID(thread)) == thread and root["reservation_text_by_role"] == {"A":BODY} and
         all(x["ticket"] == TAG and x["launcher"] == x["ledger_writer"] == "Codex" and x["launcher_thread"] == thread
             for x in (root,issue)) and issue["reservation_text"] == BODY and issue["node"] == NODE and
         issue["input_book_sha256"] == INPUT and issue["science_device_sha256"] == PAIR, "different Root order")
    owner.OPERATOR_THREAD = thread
    req = None
    if args.action != "observe":
        suffix = "reserve" if args.action == "reserve" else "release-A"
        req = owner.pinned(args.folder/("request-"+suffix+".json"),args.request_sha256)
    if args.action == "release":
        clear = owner.pinned(args.folder/"clearance-A.json",req["clearance_sha256"])
        need(clear.get("physically_clear") is True and clear.get("gpu_uuid") == GPU,
             "original single-node readback required")
    print(json.dumps(owner.mutate(owner.equipment(),TAG,root,issue,args.action,["A"],req,args.folder), sort_keys=True))


if __name__ == "__main__":
    main()
