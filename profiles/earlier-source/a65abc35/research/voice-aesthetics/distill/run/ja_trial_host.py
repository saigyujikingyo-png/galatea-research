"""Verify a voice research release and install its bounded Linux training environment."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import signal
import subprocess
import sys
import time


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def verify(bundle, expected):
    bundle = bundle.resolve(strict=True)
    manifest = bundle / "RELEASE.json"
    require(digest(manifest) == expected, "release digest mismatch")
    d = json.loads(manifest.read_bytes())
    require(d["schema"] == "galatea.voice-ja-conditioned.release.v1", "unknown release")
    # Python and the speech SDK load relative modules and assets from these execution trees.
    for part in ("research", "vendor", "inputs"):
        actual_names = {entry.relative_to(bundle).as_posix() for entry in (bundle / part).rglob("*")
                        if entry.is_file() and "__pycache__" not in entry.parts}
        named = {name for name in d["files"] if name.startswith(part + "/")}
        require(actual_names == named, "release file set differs under " + part)
    for name, wanted in d["files"].items():
        n = PurePosixPath(name)
        require(n.parts and not n.is_absolute() and ".." not in n.parts and "\\" not in name, "invalid release member")
        actual = (bundle / n).resolve(strict=True)
        require(actual.is_relative_to(bundle) and digest(actual) == wanted, "different member: " + name)
    return d


def bounded(argv, env, deadline, log):
    require(time.monotonic() < deadline, "setup deadline expired")
    job = subprocess.Popen(list(map(str, argv)), env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        rc = job.wait(timeout=max(0, deadline-time.monotonic()))
    except BaseException:
        if job.poll() is None:
            os.killpg(job.pid, signal.SIGTERM)
            try:
                job.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(job.pid, signal.SIGKILL)
                job.wait()
        raise
    require(rc == 0, f"setup process exited {rc}")


def setup(a):
    root = a.bundle.resolve(strict=True)
    require(sys.platform == "linux" and sys.version_info[:2] == (3, 12), "Linux CPython 3.12 required")
    require(math.isfinite(a.max_seconds) and a.max_seconds > 0, "finite setup deadline required")
    dest = a.environment.resolve()
    verify(root, a.release_sha256)
    dest.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + a.max_seconds
    cache = a.cache.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PIP_CACHE_DIR=str(cache / "pip"), HF_HOME=str(cache / "hf"),
               HF_ENDPOINT="https://huggingface.co", HF_HUB_DOWNLOAD_TIMEOUT="30", HF_HUB_ETAG_TIMEOUT="15")
    cloud = root / "research/voice-aesthetics/distill/cloud"
    try:
        with (dest / "setup.log").open("xb") as log:
            bounded([sys.executable, "-m", "venv", str(dest / "venv")], env, deadline, log)
            py = dest / "venv/bin/python"
            pkg = [py, "-m", "pip", "--isolated", "install", "--no-input", "--disable-pip-version-check",
                   "--timeout", "30", "--retries", "1", "--cache-dir", str(cache / "pip"),
                   "--index-url", "https://pypi.org/simple"]
            reqs = (cloud / "reqs/qwen.txt").read_text().splitlines()
            named = [x for x in reqs if x.strip() and not x.lstrip().startswith("#")]
            cuda = [x for x in named if x.startswith(("torch==","torchvision=="))]
            other = [x for x in named if x not in cuda]
            require(len(cuda) == 2 and all("==" in x for x in other), "pinned dependency set required")
            bounded([*pkg, "--no-deps", *other], env, deadline, log)
            bounded([py,"-m","pip","--isolated","install","--no-deps","--no-input","--timeout","30",
                     "--retries","1","--cache-dir",str(cache/"pip"),"--index-url","https://download.pytorch.org/whl/cu130",*cuda],
                    env, deadline, log)
            bounded([*pkg,"--require-hashes","--no-deps","-r",cloud/"reqs/dsp-ja.txt"],env,deadline,log)
            # The shipped source is the original student environment's Qwen package and 12 Hz-only import stubs.
            site = next((dest/"venv/lib").glob("python3.12/site-packages"))
            (site/"galatea_qwen_vendor.pth").write_text(str(root/"vendor")+"\n",encoding="utf-8")
            bounded([py, "-B", "-c", "import pathlib,sys,torch,qwen_tts,transformers,fugashi,unidic_lite; "
                     "assert pathlib.Path(qwen_tts.__file__).resolve().is_relative_to(pathlib.Path(sys.argv[1])); "
                     "assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(12,0); "
                     "print(torch.__version__,transformers.__version__,torch.cuda.get_device_name())",
                     root / "vendor"], env, deadline, log)
        (dest/"COMPLETE.json").write_text(json.dumps({"python":str(py),"release_sha256":a.release_sha256}),encoding="utf-8")
    except BaseException as exc:
        (dest/"FAILED.json").write_text(json.dumps({"error":repr(exc),"release_sha256":a.release_sha256}),encoding="utf-8")
        raise


def fetch(a):
    # Only the public base and ASR weights may be fetched here. The private SFT-2 and D1 stay with their owner.
    root = a.bundle.resolve(strict=True)
    verify(root, a.release_sha256)
    assets = json.loads((root/"inputs/assets.json").read_bytes())
    os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "30"
    os.environ["HF_HUB_ETAG_TIMEOUT"] = "15"
    from huggingface_hub import hf_hub_download
    spec = assets[a.model]
    repo = {"base":"Qwen/Qwen3-TTS-12Hz-1.7B-Base","whisper":"openai/whisper-large-v3"}[a.model]
    out=a.destination.resolve()
    out.mkdir(parents=True,exist_ok=True)
    for name, expected in spec["files"].items():
        path=out/name
        if not path.is_file():
            hf_hub_download(repo, name, revision=spec["revision"], local_dir=out, endpoint="https://huggingface.co")
        require(digest(path)==expected, "downloaded file differs: "+name)
    print(out)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="action",required=True)
    for mode in ("verify","setup","fetch"):
        p=sub.add_parser(mode)
        p.add_argument("--bundle",type=Path,required=True)
        p.add_argument("--release-sha256",required=True)
        if mode=="setup":
            p.add_argument("--environment",required=True,type=Path)
            p.add_argument("--cache",required=True,type=Path)
            p.add_argument("--max-seconds",required=True,type=float)
        elif mode=="fetch":
            p.add_argument("--model",choices=("base","whisper"),required=True)
            p.add_argument("--destination",type=Path,required=True)
    a=ap.parse_args()
    if a.action=="verify":
        print(len(verify(a.bundle,a.release_sha256)["files"]))
    elif a.action=="setup":
        setup(a)
    else:
        fetch(a)


if __name__=="__main__":
    main()
