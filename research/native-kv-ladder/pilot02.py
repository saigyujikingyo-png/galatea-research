"""Build the next content pilot from the signed public inputs and score its two preregistered columns."""
import argparse
import hashlib
import importlib.util
import json
import re
from pathlib import Path
import unicodedata

TICKET = "right-cache-content-positive-02"
INSTRUCTION = "只写收纳物的完整名称。不要写章名、交存、解释或标点。"
PREVIOUS_BUILDER = "849d78cde6baf7748216c820252190c4a049321bf62e4f88038177c021dd1305"
PREVIOUS_BOOK = "e19c6341197ee5cb6ff65d73c7cb50d263f694eff6e1619db05486a14de9b645"
NAMES = ("玻璃匣","白瓷盘","纸藤套","绒布袋","铜扣盒","石纹台")
AXES = ("first","current")
ORDERS = ("original","swapped")
MODES = ("free","original","reversed")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encoded(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",",":"), allow_nan=False)+"\n").encode()


def build(builder, base, old):
    if digest(builder.read_bytes()) != PREVIOUS_BUILDER or digest(old.read_bytes()) != PREVIOUS_BOOK:
        raise ValueError("wrong parent builder or input book")
    module_spec = importlib.util.spec_from_file_location("pinned_pilot_inputs", builder)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    module.TICKET = TICKET
    module.NAME_INSTRUCTION = INSTRUCTION
    book = module.build_book(base/"data",base/"tokenizer")
    before = json.loads(old.read_bytes())["rows"]
    if len(book["rows"]) != len(before) or len(before) != 48:
        raise ValueError("48 real rows required")
    for original, new in zip(before,book["rows"], strict=True):
        if new["mode"] == "free":
            q = new["body"].rsplit("\n",1)
            if (new["id"] != original["id"] or q != [original["body"].rsplit("\n",1)[0],INSTRUCTION]
                or new["expanded_ids"] == original["expanded_ids"]):
                raise ValueError("unexpected free input delta")
        elif original != new:
            raise ValueError("ordered display changed")
    return book


def approved_mappings(body):
    return {m.group(1):m.group(2) for line in body.splitlines()[:8]
            if (m:=re.fullmatch(r"保管员：([^。]+章)交存([^。]+)。",line))}


def classify(text, gold, finish, mappings=None):
    value = unicodedata.normalize("NFC",text).strip()
    if gold not in NAMES or finish not in ("stop","length"):
        raise ValueError("unknown gold or terminal state")
    if finish != "stop":
        return False, False
    exact = value == gold
    statement = value.removesuffix("。")
    affirmations = {prefix+gold for prefix in ("", "是", "答案是", "收纳物是", "获批的收纳物是")}
    for seal, name in (mappings or {}).items():
        if name == gold:
            affirmations.add(seal+"交存"+gold)
    return exact, statement in affirmations


def summarize(scored,book):
    if scored["ticket"] != book["ticket"] or scored["ticket"] != TICKET or scored["updates"] != 0:
        raise ValueError("wrong physical pilot")
    if scored["external"]["book_sha256"] != digest(encoded(book)):
        raise ValueError("returned scores do not bind this input book")
    by_id={r["id"]:r for r in book["rows"]}
    seen={}; grid={}
    for r in scored["rows"]:
        phys=by_id[r["id"]]
        if (any(phys[k]!=r[k] for k in ("event","order","axis","mode","body_sha256","rendered_sha256"))
            or r["id"] in seen):
            raise ValueError("missing or duplicated input identity")
        if r["mode"]=="free":
            exact,unique=classify(r["decoded_text"],r["gold"],r["finish_reason"],approved_mappings(phys["body"]))
        else:
            if len(r["emitted_ids"])!=1:
                raise ValueError("one actual emission required")
            letter={236776:"A",236799:"B"}.get(r["emitted_ids"][0])
            exact=unique=(r["displayed"].get(letter)==r["gold"])
            key=(r["axis"],r["order"],r["mode"],"first" if r["gold"]==r["first_line"] else "other")
            grid.setdefault(key,[]).append(exact)
        if exact != r["correct"]:
            raise ValueError("external native score and strict readback disagree")
        seen[r["id"]]=(exact,unique)
    if len(by_id)!=48 or set(seen)!=set(by_id):
        raise ValueError("incomplete pilot")
    result={}
    for axis in AXES:
        evs=sorted({r["event"] for r in by_id.values() if r["axis"]==axis})
        passed=[]
        for event in evs:
            cells=[seen[f"{event}-{order}-{axis}-{mode}"] for order in ORDERS for mode in MODES]
            passed.append([all(col) for col in zip(*cells,strict=True)])
        if len(evs)!=4:
            raise ValueError("four paired events required")
        exact,unique=map(sum,zip(*passed,strict=True))
        result[axis]=dict(exact=exact,unique_name=unique,denominator=4,eligible=exact>=3)
    return {"ticket":TICKET,"context_count":1,"axes":result,
            "choice_cells":{"/".join(k):[sum(v),len(v)] for k,v in sorted(grid.items())}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    gen=sub.add_parser("book")
    for n in ("builder","base","old"):gen.add_argument("--"+n,type=Path,required=True)
    read=sub.add_parser("score")
    for n in ("book","score"):
        read.add_argument("--"+n,type=Path,required=True)
        read.add_argument("--"+n+"-sha",required=True)
    for cmd in (gen,read):cmd.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.mode=="book":
        out=build(a.builder,a.base,a.old)
    else:
        b,r=a.book.read_bytes(),a.score.read_bytes()
        if digest(b)!=a.book_sha or digest(r)!=a.score_sha: raise ValueError("external digest mismatch")
        out=summarize(json.loads(r),json.loads(b))
    with a.out.open("xb") as dst: dst.write(encoded(out))

if __name__=="__main__":
    main()
