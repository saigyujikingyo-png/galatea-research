"""Run the three supported CPU checks with separate, create-only evidence directories."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    a.out.mkdir()
    runs = {
        "regression": ["test_v2.py", "--reference", str(a.reference)],
        "historic": ["run.py", "--reference", str(a.reference), "posthoc", "--timezone", "UTC",
                     "--out", str(a.out / "old-rows")],
        "real-retrieval": ["cpu_check.py", "--reference", str(a.reference),
                           "--out", str(a.out / "retrieval.json")],
        "loopback": ["loopback_check.py", "--reference", str(a.reference),
                     "--out",str(a.out/"synthetic-loopback")],
        "partial-return": ["loopback_check.py", "--reference", str(a.reference),
                           "--out",str(a.out/"partial-loopback"),"--fault"],
    }
    result = {}
    for name, (script, *args) in runs.items():
        tmp = a.out / (name + "-tmp")
        tmp.mkdir()
        env = dict(os.environ, TEMP=str(tmp), TMP=str(tmp), TMPDIR=str(tmp),
                   CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false")
        began = monotonic()
        with (a.out / (name + ".log")).open("xb") as f:
            rc = subprocess.run([sys.executable, "-I", "-B", str(HERE/script), *args], env=env,
                                stdout=f, stderr=subprocess.STDOUT, check=False,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).returncode
        result[name] = {"code": rc, "elapsedSeconds": round(monotonic()-began, 3)}
        print(name, rc, flush=True)
    (a.out / "checks.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    return int(any(x["code"] != 0 for x in result.values()))


if __name__ == "__main__":
    raise SystemExit(main())
