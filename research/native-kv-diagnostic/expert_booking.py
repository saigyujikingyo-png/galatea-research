"""Project only the expert targets and their signed Windows byte boundaries from an owner-local snapshot."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from expert_evidence import TAGS, utc_instant
from expert_prefix import MissingPrefix


SCHEMA = "expert-windows-bookings/3"


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def require_sha(value):
    if not isinstance(value,str) or re.fullmatch(r"[0-9a-f]{64}",value) is None:
        raise ValueError("invalid independent booking SHA")


def mentions_b(text):
    folded = re.sub(r"[\s_-]+","",text).casefold()
    return "sparkb" in folded or re.search(r"sparka(?:[+/&,]|and|和|与|及)?(?:spark)?b",folded) is not None


def project_bookings(data, expected_sha):
    require_sha(expected_sha)
    if digest(data) != expected_sha:
        raise ValueError("Windows booking snapshot bytes differ from independent pin")
    tickets = {tag:[] for tag in TAGS.values()}
    writes, device_rows, interval_rows = {}, [], []
    offset = 3 if data.startswith(b"\xef\xbb\xbf") else 0
    previous_nonblank_end = offset
    physical_lines = 0
    for line in re.finditer(rb"([^\r\n]*)(\r\n|\n|\r|$)",data[offset:]):
        if line.start()==line.end():
            break
        physical_lines += 1
        n = physical_lines
        raw = line.group(1)
        row = raw.decode("utf-8")
        if not row.strip():
            continue
        head, *fields = row.split("|")
        tag = fields[-1].strip() if fields else ""
        device = fields[-2].strip() if len(fields)>=2 else ""
        words=head.split()
        state=words[1] if len(words)>1 else ""
        signature=digest(raw)
        start, end = offset+line.start(),offset+line.end()
        canonical=row.split(" | ")
        if device=="Spark B":
            device_rows.append((n,state,tag))
        else:
            related=mentions_b(device)
            unrelated = (len(canonical)==4 and canonical[-2]==device=="Spark A" and
                         not mentions_b(row))
            interval_rows.append({"number":n,"row_sha256":signature,
                                  "classification":"related" if related else "other" if unrelated else "unresolved"})
        if tag in tickets:
            if len(canonical)!=4 or canonical[2:]!=["Spark B",tag] or state not in ("RESERVED","RELEASED"):
                raise ValueError("unexpected original expert booking row or device")
            utc_instant(words[0])
            if state=="RESERVED":
                if len(words)!=4 or words[2]!="until" or utc_instant(words[3])<=utc_instant(words[0]):
                    raise ValueError("invalid expert reservation interval in Windows book")
                # A writer can append separator blank lines. Keep all actual pre-write candidate byte cuts.
                offsets = [previous_nonblank_end]
                separators = data[previous_nonblank_end:start]
                offsets.extend(previous_nonblank_end+m.end() for m in re.finditer(rb"\r\n|\n|\r",separators))
                writes.setdefault(tag,{"until":words[3],
                                       "before_candidates":[{"bytes":k,"sha256":digest(data[:k])} for k in offsets],
                                       "through":{"bytes":end,"sha256":digest(data[:end])},
                                       "snapshot":{"bytes":len(data),"sha256":expected_sha}})
            elif len(words)!=2:
                raise ValueError("invalid expert release in Windows book")
            tickets[tag].append({"number":n,"state":state,"row_sha256":signature})
        previous_nonblank_end=end

    result = {}
    for tag, matches in tickets.items():
        record={"matches":matches,"intervening_b_rows":[],"unreleased_predecessor":None,
                "reservation_write":writes.get(tag),"interval_other_lines":[]}
        if len(matches)==2 and [m["state"] for m in matches]==["RESERVED","RELEASED"]:
            start,end=(m["number"] for m in matches)
            previous=next((r for r in reversed(device_rows) if r[0]<start),None)
            if previous and previous[1]!="RELEASED":
                record["unreleased_predecessor"]=previous[0]
            record["intervening_b_rows"]=[n for n,_,ticket in device_rows if start<n<end and ticket!=tag]
            record["interval_other_lines"]=[r for r in interval_rows if start<r["number"]<end]
        result[tag]=record
    return {"schema":SCHEMA,"device":"Spark B","book_sha256":expected_sha,"physical_lines":physical_lines,"tickets":result}


def load_projection(path, projection_sha, book_sha):
    require_sha(projection_sha)
    require_sha(book_sha)
    raw=path.read_bytes()
    if digest(raw)!=projection_sha:
        raise ValueError("independent booking projection bytes differ")
    result=json.loads(raw)
    if result.get("schema") not in (SCHEMA,"expert-windows-bookings/2") or result.get("device")!="Spark B" or result.get("book_sha256")!=book_sha:
        raise ValueError("booking proof is for another source or device")
    if type(result.get("physical_lines")) is not int or result["physical_lines"]<1 or set(result["tickets"])!=set(TAGS.values()):
        raise ValueError("incomplete booking projection")
    return result


def bind_booking(proof, host):
    release=host["released"]
    record=proof["tickets"][host["ticket"]]
    hits=record["matches"]
    if not isinstance(hits,list) or len(hits)!=2 or [h["state"] for h in hits]!=["RESERVED","RELEASED"]:
        raise ValueError("expert ticket must occur once RESERVED and once RELEASED in observed book")
    originals=[(host["reservation_number"],host["row_sha256"]),(release["number"],release["row_sha256"])]
    for hit,(n,checksum) in zip(hits,originals,strict=True):
        if type(hit["number"]) is not int or not 0<hit["number"]<=proof["physical_lines"] or hit["number"]!=n or hit["row_sha256"]!=checksum:
            raise ValueError("Windows book row number or SHA differs from physical receipts")
    if record["unreleased_predecessor"] is not None or record["intervening_b_rows"]!=[]:
        raise ValueError("another Spark B ledger row or unresolved predecessor overlaps the registered window")
    if any(r["classification"]=="related" for r in record.get("interval_other_lines",[])):
        raise ValueError("joint-device activity in the registered interval")
    if any(r["classification"]!="other" for r in record.get("interval_other_lines",[])):
        raise MissingPrefix("unresolved other-device evidence inside the registered interval")
    return {"book_sha256":proof["book_sha256"],"physical_lines":proof["physical_lines"],
            "reserved":hits[0]["number"],"released":hits[1]["number"]}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bookings",type=Path,required=True)
    parser.add_argument("--book-sha256",required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    projected=project_bookings(args.bookings.read_bytes(),args.book_sha256)
    with args.out.open("x",encoding="utf-8",newline="\n") as out:
        json.dump(projected,out,sort_keys=True,indent=2)
        out.write("\n")
