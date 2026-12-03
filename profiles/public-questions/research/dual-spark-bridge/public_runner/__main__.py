"""Portable owner-side allocation and packing. Model execution is the registered station's run_booked entry."""
import argparse
import io
import json
from pathlib import Path
import tarfile

from .book import canonical, digest, open_board, plan, require, sha_file, verify_plan
from .receipts import project, put


def freeze_return(board, allocation, pin, raw_root, scope, pins, out):
    p = verify_plan(board, Path(allocation).read_bytes(), pin)
    root = raw_root / p["ticket"]
    originals = {}
    for role in ("A", "B"):
        file = root / role / "original.jsonl"
        require(not file.is_symlink() and sha_file(file) == pins[role], "independent raw digest for " + role)
        originals[role] = file
    packets = project(raw_root, p, scope)
    items = {"allocation.json":canonical(p), **{lane+".json":canonical(pk) for lane,pk in packets.items()}}
    # Freeze only named outputs. Do not copy a station's whole input directory into a return.
    for role, file in originals.items():
        data = file.read_bytes()
        require(digest(data) == packets["A2"]["original_sha256"][role] == pins[role], "raw changed during projection")
        items[role+"/original.jsonl"] = data
    manifest = {name:dict(bytes=len(data),sha256=digest(data)) for name,data in items.items()}
    items["members.json"] = canonical(manifest)
    with out.open("xb") as stream, tarfile.open(fileobj=stream,mode="w") as archive:
        for name, data in sorted(items.items()):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    with tarfile.open(out,"r:") as archive:
        require(archive.getnames() == sorted(items) and
                all(archive.extractfile(n).read() == items[n] for n in items), "return readback")
    return dict(archive_sha256=sha_file(out), bytes=out.stat().st_size, owner_original_sha256=pins,
                scope=scope, ticket=p["ticket"], members=manifest)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("device-zip","registration","tokenizer","prepared","out"):
        cli.add_argument("--"+name, type=Path, required=True)
    sub = cli.add_subparsers(dest="op", required=True)
    reg = sub.add_parser("register")
    reg.add_argument("--ticket",required=True)
    reg.add_argument("--generation", type=Path, required=True)
    group = reg.add_mutually_exclusive_group(required=True)
    group.add_argument("--contexts", nargs="+")
    group.add_argument("--all", action="store_true")
    ret = sub.add_parser("return")
    ret.add_argument("--raw-root",type=Path, required=True)
    ret.add_argument("--allocation",type=Path, required=True)
    ret.add_argument("--allocation-sha256", required=True)
    ret.add_argument("--origin",choices=("target","synthetic"), required=True)
    for role in ("a","b"):
        ret.add_argument("--"+role+"-sha256", required=True)
    args = cli.parse_args()
    board = open_board(args.device_zip,args.registration,args.tokenizer,args.prepared)
    if args.op == "register":
        p = plan(board,args.ticket,board.runs if args.all else args.contexts,json.loads(args.generation.read_bytes()))
        print(put(args.out,p),len(p["contexts"]),len(p["rows"]))
    else:
        result = freeze_return(board,args.allocation,args.allocation_sha256,args.raw_root,args.origin,
                               {"A":args.a_sha256,"B":args.b_sha256},args.out)
        print(canonical(result).decode(),end="")

if __name__ == "__main__":
    main()
