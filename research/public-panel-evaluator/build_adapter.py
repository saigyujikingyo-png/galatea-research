"""Make the single-file custody evaluator from an identified public Git tree."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile


BASE = "246482f0c1eb7d563f86548db0cce5450b9b0666"
SHARED_SOURCE = "8c0eb1b9ac93e58fe9ac75339fb1611ea07c3fbd4b78a27292789e1e1696045d"
HERE = Path(__file__).resolve().parent


def archive(files):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as output:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o644 << 16
            output.writestr(info, data)
    return stream.getvalue()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True, help="frozen research/dual-gemma-channels")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    warmup = (a.source / "sender_warmup.py").read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(warmup).hexdigest() != SHARED_SOURCE:
        raise ValueError("different frozen sender/reader implementation")
    files = {"__main__.py": (HERE / "panel_eval.py").read_bytes().replace(b"\r\n", b"\n"),
             "selected_backend.py": (HERE / "fixture_backend.py").read_bytes().replace(b"\r\n", b"\n"),
             "sender_warmup.py": warmup}
    output = archive(files)
    with a.out.open("xb") as f:
        f.write(output)
    print(json.dumps({"base": BASE, "profile": "public-fixture-only",
                      "sha256": hashlib.sha256(output).hexdigest(), "bytes": len(output)}))


if __name__ == "__main__":
    main()
