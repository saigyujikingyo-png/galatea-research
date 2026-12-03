"""Custodian child for one issued native evaluator. It emits one complete, redacted JSON result."""
import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--preflight",action="store_true",help="read no stdin; verify roles, immutable inputs and assigned hardware")
    args=parser.parse_args()
    # Native libraries may log on file descriptor 1. Keep a private handle for the final protocol record only.
    reply=os.fdopen(os.dup(1),"wb")
    with open(os.devnull,"wb") as silent:
        os.dup2(silent.fileno(),1)
        os.dup2(silent.fileno(),2)
    try:
        import torch
        from issued_config import PROFILE, PINS, CHILD
        from panel_eval import load_requests, evaluate, require
        from target_readout import digest
        from target_site import open_target
        torch.set_num_threads(1)
        data=args.checkpoint.read_bytes()
        if args.preflight:
            from target_readout import canonical
            from fixed_site_preflight import probe
            result=probe(PROFILE,PINS,CHILD,data)
        else:
            job=load_requests(sys.stdin.buffer)
            require(digest(data)==job["checkpoint"],"different candidate bytes")
            with open_target(PROFILE,job["panel"],job["checkpoint"],PINS,CHILD,data,job["images"]) as backend:
                result=evaluate(job,backend)
        reply.write(json.dumps(result,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode("utf-8"))
        return 0
    except BaseException:
        return 2
    finally:
        reply.close()


if __name__=="__main__":
    raise SystemExit(main())
