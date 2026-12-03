"""Register the existing public K20 book or verify and pack two first owner returns on CPU."""
import argparse
from pathlib import Path

from public_runner.receipts import put
from ring_inputs import canonical
from .handover import freeze
from .inputs import Panel
from .runner import allocation


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("device-zip", "tokenizer", "science-manifest", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    sub = cli.add_subparsers(dest="op", required=True)
    sub.add_parser("register").add_argument("--ticket", required=True)
    ret = sub.add_parser("return")
    for name in ("raw-root", "allocation"):
        ret.add_argument("--" + name, type=Path, required=True)
    for name in ("allocation-sha256", "a-sha256", "b-sha256"):
        ret.add_argument("--" + name, required=True)
    ret.add_argument("--origin", choices=("target", "synthetic"), required=True)
    args = cli.parse_args()
    panel = Panel(args.device_zip, args.tokenizer, args.science_manifest)
    if args.op == "register":
        print(put(args.out, allocation(panel, args.ticket)))
    else:
        result = freeze(panel, args.allocation, args.allocation_sha256, args.raw_root, args.origin,
                        {"A": args.a_sha256, "B": args.b_sha256}, args.out)
        print(canonical(result).decode(), end="")


if __name__ == "__main__":
    main()
