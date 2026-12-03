"""Read the current original Windows book for the two named expert windows. Run project on the book host."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from expert_booking import bind_booking, mentions_b, project_bookings, require_sha
from expert_evidence import TAGS, check, utc_instant
from expert_prefix import BOUNDARY, MissingPrefix
from expert_windows_audit import signed_row

SCHEMA = "expert-current-windows/1"
CUT = BOUNDARY["line"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, record):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(record, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def project(data, book_sha):
    core = project_bookings(data, book_sha)
    targets = {tag: [] for tag in TAGS.values()}
    opened = {}
    last_b = None
    offset = 3 if data.startswith(b"\xef\xbb\xbf") else 0
    last_end = offset
    for n, line in enumerate(re.finditer(rb"([^\r\n]*)(\r\n|\n|\r|$)", data[offset:]), 1):
        if not line.group():
            break
        raw = line.group(1)
        row = raw.decode("utf-8")
        if not row.strip():
            continue
        parts = row.split("|")
        device, tag = (s.strip() for s in parts[-2:]) if len(parts) >= 3 else ("", "")
        head = parts[0].split()
        state = head[1] if len(head) >= 2 else ""
        start, end = offset + line.start(), offset + line.end()
        if tag in targets:
            before = [last_end]
            before.extend(last_end + m.end() for m in re.finditer(rb"\r\n|\n|\r",data[last_end:start]))
            targets[tag].append({
                "number": n, "state": state, "row_sha256": sha(raw),
                "before_sha256": [sha(data[:i]) for i in before], "after_sha256": sha(data[:end]),
                "previous_b": last_b, "known_postcut_open": sorted(r[0] for group in opened.values() for r in group),
            })
        relevant = device=="Spark B" or mentions_b(device)
        if relevant:
            if n>CUT and tag and state in ("RESERVED","RELEASED"):
                # Spark A, a different ticket, or a single-device return for a joint booking cannot close this key.
                domain="B" if device=="Spark B" else "includes-B:"+re.sub(r"\s+","",device).casefold()
                key = domain, tag
                when = utc_instant(head[0])
                if state=="RESERVED":
                    opened.setdefault(key,[]).append((n,when))
                elif key in opened and len(opened[key])==1 and opened[key][0][1]<=when:
                    del opened[key]
            if device=="Spark B":
                last_b={"number":n,"row_sha256":sha(raw),"state":state}
        last_end=end
    return {"schema":SCHEMA, "boundary":CUT, "historical_open_set":"UNPROVEN", "book":core, "targets":targets}


def validate_projection(p, book_sha):
    require_sha(book_sha)
    check(p["schema"]==SCHEMA and p["boundary"]==CUT and p["historical_open_set"]=="UNPROVEN",
          "different current-window proof or historical claim")
    core=p["book"]
    check(core["book_sha256"]==book_sha and core["device"]=="Spark B" and
          core["schema"]=="expert-windows-bookings/3" and type(core["physical_lines"]) is int
          and set(core["tickets"])==set(p["targets"])==set(TAGS.values()), "wrong current-book cut or tickets")
    return p


def current_arm(proof, host, booked, release, *, reservation_writer="Claude", release_writer="Claude"):
    tag=host["ticket"]
    check(tag in TAGS.values(), "ticket outside the two-window authorization")
    records=proof["targets"][tag]
    check(len(records)==2, "current book does not have exactly two original target rows")
    reserve,ret=records
    check(CUT < reserve["number"] < ret["number"] <= proof["book"]["physical_lines"],
          "target outside the authorized post-boundary windows")
    if reserve["known_postcut_open"]:
        raise ValueError("unreleased current Spark B or joint reservation at entry: "+str(reserve["known_postcut_open"]))
    check(ret["known_postcut_open"]==[reserve["number"]], "current Spark B interval does not end with its sole active ticket")
    for original,state,row,writer in ((booked,"RESERVED",reserve,reservation_writer),
                                      (release,"RELEASED",ret,release_writer)):
        signed=signed_row(original,tag,state,ledger_writer=writer)
        check((signed["number"],signed["row_sha256"],signed["state"])==
              (row["number"],row["row_sha256"],row["state"]), "original current Windows row differs")
        check(original["book_before_sha256"] in row["before_sha256"] and
              original["book_after_sha256"]==row["after_sha256"], state+" was not the recorded append to this book")
    check(utc_instant(booked["utc"]) <= utc_instant(release["utc"]) <= utc_instant(booked["until"]),
          "current Windows return outside the signed reservation")
    previous=reserve["previous_b"]
    check(previous is not None and previous["state"]=="RELEASED"
          and (booked["previous_number"],booked["previous_row_sha256"])==(previous["number"],previous["row_sha256"])
          and booked.get("previous_release_number",previous["number"])==previous["number"]
          and booked.get("previous_release_sha256",previous["row_sha256"])==previous["row_sha256"],
          "different current Spark B booking predecessor")
    check(ret["previous_b"]=={"number":reserve["number"],"row_sha256":reserve["row_sha256"],"state":"RESERVED"},
          "current release did not follow this reservation on Spark B")
    # This independently joins the observed reservation/return in the first TAR and the clearance to their two book lines.
    return bind_booking(proof["book"],host)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bookings",type=Path,required=True)
    parser.add_argument("--book-sha256",required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    write_json(args.out,project(args.bookings.read_bytes(),args.book_sha256))
