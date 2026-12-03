"""Package the native child after checking the issued terminal checkpoint, site and entire source manifest."""
import argparse
import hashlib
import json
from pathlib import Path

from build_adapter import HERE, archive
from target_readout import candidate, digest, frozen_loss, require, signed_json
from target_runtime import verify_checkout


def main():
    p=argparse.ArgumentParser()
    for name in ("checkpoint","site","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--site-sha256",required=True)
    args=p.parse_args()
    site=signed_json(args.site.read_bytes(),args.site_sha256)
    fields={"format","panel","checkpoint","training","training_sha256","cold","cold_sha256","locations",
            "locations_sha256","prepared","prepared_sha256","research","board","source_python","source_uuid","source_visible_device","source_pythonpath"}
    require(set(site)==fields and site["format"]=="galatea.public-panel.native-site.v1" and
            all(isinstance(site[k],str) and len(site[k])==64 and all(c in "0123456789abcdef" for c in site[k])
                for k in ("panel","checkpoint","training_sha256","cold_sha256","prepared_sha256","locations_sha256")) and
            set(site["board"])=={"uuid","class","reserve_mib","expert_cache_mib"} and
            site["board"]["class"] in ("rtx-server","gb10") and isinstance(site["source_pythonpath"],list),
            "incomplete issued native installation")
    pins=json.loads((HERE/"target_source_pins.json").read_bytes())
    verify_checkout(Path(site["research"]),pins)
    train=signed_json(Path(site["training"]).read_bytes(),site["training_sha256"])
    cold=signed_json(Path(site["cold"]).read_bytes(),site["cold_sha256"])
    conf=signed_json(Path(site["locations"]).read_bytes(),site["locations_sha256"])
    plan=signed_json(Path(conf["plan"]).read_bytes(),"51c6faefc2e17b25ff2c08409f5505df117069400793e2b761f00101aaa9eccb")
    require(cold["parent_sha256"]==site["training_sha256"],"wrong cold terminal")
    prep=signed_json(Path(site["prepared"]).read_bytes(),site["prepared_sha256"])
    candidate(args.checkpoint.read_bytes(),site["checkpoint"],train,cold,plan["max_steps"],prep,site["prepared_sha256"],frozen_loss(Path(site["research"])))
    files={n:(HERE/n).read_bytes().replace(b"\r\n",b"\n") for n in (
        "fixed_site_preflight.py","native_source_child.py","panel_eval.py","target_site.py","target_runtime.py","target_readout.py")}
    files["__main__.py"]=(HERE/"target_entry.py").read_bytes().replace(b"\r\n",b"\n")
    files["issued_config.py"]=("PROFILE="+ascii(site)+"\nPINS="+ascii(pins)+"\nCHILD="+repr(files["native_source_child.py"])+"\n").encode("ascii")
    data=archive(files)
    with args.out.open("xb") as f:
        f.write(data)
    print(json.dumps({"status":"ASSEMBLED_AFTER_TERMINAL_VALIDATION","bytes":len(data),"sha256":digest(data),
                      "site_sha256":args.site_sha256,"model_requests":0,"target_execution":"NOT_RUN"}))


if __name__=="__main__":
    main()
