"""Create the public operator ZIP containing the evaluator and its 72 pinned upstream research modules."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from target_runtime import verify_checkout


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--research",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    here=Path(__file__).resolve().parent
    pins=json.loads((here/"target_source_pins.json").read_bytes())
    verify_checkout(args.research,pins)
    files={"research/"+k:args.research/k for k in pins}
    own=[*here.glob("*.py"),here/"target_source_pins.json",here/"README.md"]
    files.update({"research/public-panel-evaluator/"+p.name:p for p in own})
    with args.out.open("xb") as output,zipfile.ZipFile(output,"w") as z:
        for name,path in sorted(files.items()):
            data=path.read_bytes().replace(b"\r\n",b"\n")
            info=zipfile.ZipInfo(name,(2026,1,1,0,0,0))
            info.create_system=3
            info.external_attr=0o644<<16
            info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,data)
    with zipfile.ZipFile(args.out) as z:
        if set(z.namelist())!=set(files) or len(z.namelist())!=len(files):
            raise ValueError("different delivered source set")
        for name,path in files.items():
            if hashlib.sha256(z.read(name)).digest()!=hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).digest():
                raise ValueError("different delivered member")
    with args.out.open("rb") as f:
        sha=hashlib.file_digest(f,"sha256").hexdigest()
    print(json.dumps({"sha256":sha,"bytes":args.out.stat().st_size,"entries":len(files),"checked_upstream":len(pins)}))


if __name__=="__main__":
    main()
