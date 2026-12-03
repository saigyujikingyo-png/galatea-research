"""Operate the frozen Japanese language-mode comparison on an approved research host.

The experimenter runs the two model passes and obtains the raw Japanese ASR.
A separate reviewer can run `score` from those files without loading a TTS model.
"""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys


HERE = Path(__file__).resolve().parent
NAMES = ("base-auto", "base-japanese", "epoch8-auto", "epoch8-japanese")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(package, expected):
    manifest = package / "MANIFEST.json"
    if digest(manifest) != expected:
        raise ValueError("package manifest differs from the issued digest")
    spec = load(manifest)
    if spec["schema"] != "galatea.ja-language-package.v1":
        raise ValueError("unsupported package")
    wanted = spec["files"]
    actual = set()
    for p in package.rglob("*"):
        if p.is_symlink():
            raise ValueError("release contains a symbolic link")
        if p.is_file():
            actual.add(p.relative_to(package).as_posix())
    if actual != set(wanted) | {"MANIFEST.json"}:
        raise ValueError("release is incomplete or contains extra files")
    for name, sha in wanted.items():
        if digest(package.joinpath(*PurePosixPath(name).parts)) != sha:
            raise ValueError(f"release file changed: {name}")
    panel = load(package / "inputs/panel.json")
    if panel["schema"] != "galatea.ja-language-panel.v1" or not panel["items"]:
        raise ValueError("invalid development panel")
    return len(panel["items"])


@contextlib.contextmanager
def run_lock(directory):
    # The OS drops the lock on exit. An interrupted owner leaves its data for --resume.
    with (directory / ".owner.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def call(python, script, *args):
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([python, "-B", str(HERE / script), *map(str, args)], env=env, check=True)


def run(a, pkg, n):
    out = a.out.resolve()
    inputs = [pkg, a.base.resolve(), a.epoch8.resolve(), a.whisper.resolve(), a.master.resolve()]
    if any(p == out or p in out.parents or out in p.parents for p in inputs):
        raise ValueError("use a separate results directory outside the release and models")
    for p in inputs[1:]:
        if not p.exists():
            raise FileNotFoundError(p)
    if a.resume:
        if not out.is_dir():
            raise ValueError("--resume needs the original output directory")
    else:
        out.mkdir(parents=True, exist_ok=False)
    with run_lock(out):
        marker = out / "run.json"
        expected = {"schema": "galatea.ja-language-run.v1", "manifest_sha256": a.manifest_sha256}
        if a.resume:
            if load(marker) != expected:
                raise ValueError("this output belongs to a different release")
        else:
            write_json(marker, expected)
        common = ("--panel", pkg / "inputs/panel.json", "--assets", pkg / "inputs/assets.json")
        rend = out / "renders"
        for model, loc in (("base", a.base), ("epoch8", a.epoch8)):
            print(f"Rendering or verifying {model}", flush=True)
            call(a.tts_python, "ja_language_render.py", *common, "--model", model,
                 "--model-dir", loc.resolve(), "--master", a.master.resolve(), "--out", rend)
        print("Transcribing or verifying the four arms with local Whisper", flush=True)
        call(a.asr_python or a.tts_python, "ja_language_score.py", "transcribe", *common,
             "--renders", rend, "--asr-model", a.whisper.resolve(), "--out", out / "asr", "--device", "cuda")
        reports = {}
        asr_inputs = {}
        expected_jobs = []
        panel_path = pkg / "inputs/panel.json"
        ids = [r["id"] for r in load(panel_path)["items"]]
        for arm in NAMES:
            p = rend / arm / "render.json"
            payload = load(p)
            if (payload.get("complete") is not True or payload.get("arm") != arm
                    or [row["id"] for row in payload["rows"]] != ids):
                raise ValueError(f"incomplete render report for {arm}")
            reports[arm] = digest(p)
            asr_inputs[arm] = {"render_sha256": reports[arm], "items_sha256": digest(p.with_name("items-ja.jsonl"))}
            expected_jobs.extend(f"{arm}/{row['id']}/{row['wav_sha256']}" for row in payload["rows"])
        asr = out / "asr/receipt.json"
        transcript = out / "asr/asr.jsonl"
        evidence = load(asr)
        raw_ids = [json.loads(line)["job_id"] for line in transcript.read_text(encoding="utf-8").splitlines()]
        if (evidence.get("complete") is not True or evidence.get("jobs") != len(expected_jobs)
                or evidence.get("renders") != asr_inputs
                or evidence.get("panel_sha256") != digest(panel_path)
                or evidence.get("assets_sha256") != digest(pkg / "inputs/assets.json")
                or evidence.get("asr_sha256") != digest(transcript) or raw_ids != expected_jobs
                or len(set(raw_ids)) != len(raw_ids)):
            raise ValueError("ASR did not return one bound transcript per planned waveform")
        verify(pkg, a.manifest_sha256)
        write_json(out / "RETURN_READY.json", {**expected, "schema": "galatea.ja-language-return.v1",
                   "panel_size": n, "expected_utterances": n * len(NAMES), "render_sha256": reports,
                   "asr_receipt_sha256": digest(asr)})
        print(f"RETURN_READY: {n} sentences in each of four arms. Independent scoring can start.", flush=True)


def score(a, pkg):
    data = a.data.resolve()
    returned = data / "RETURN_READY.json"
    if digest(returned) != a.return_sha256:
        raise ValueError("returned run differs from the digest supplied by the experimenter")
    ret = load(returned)
    renders = data / "renders"
    asr = data / "asr/receipt.json"
    if (ret.get("schema") != "galatea.ja-language-return.v1"
            or ret.get("manifest_sha256") != a.manifest_sha256
            or ret.get("asr_receipt_sha256") != digest(asr)
            or ret.get("render_sha256") != {arm: digest(renders / arm / "render.json") for arm in NAMES}):
        raise ValueError("returned evidence differs from its completion record")
    dest = a.out.resolve()
    if dest.exists() or pkg in dest.parents or data in dest.parents:
        raise ValueError("write the independent score to a new file outside the raw return and release")
    dest.parent.mkdir(parents=True, exist_ok=True)
    call(a.score_python, "ja_language_score.py", "score", "--panel", pkg / "inputs/panel.json",
         "--assets", pkg / "inputs/assets.json", "--renders", renders, "--asr-dir", data / "asr",
         "--terms", pkg / "research/voice-aesthetics/tools/ja_terms.json", "--out", dest)
    verify(pkg, a.manifest_sha256)
    print(f"Independent score SHA256 {digest(dest)}", flush=True)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="stage", required=True)
    for name in ("verify", "run", "score"):
        p = sub.add_parser(name)
        p.add_argument("--manifest-sha256", required=True, help="use the digest issued separately with this release")
        if name == "run":
            for key in ("base", "epoch8", "master", "whisper", "out"):
                p.add_argument(f"--{key}", type=Path, required=True)
            p.add_argument("--tts-python", default=sys.executable)
            p.add_argument("--asr-python", help="defaults to the same Python as synthesis")
            p.add_argument("--resume", action="store_true")
        if name == "score":
            p.add_argument("--return-sha256", required=True, help="use the signed-off return digest sent by the experimenter")
            p.add_argument("--data", type=Path, required=True)
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--score-python", default=sys.executable)
    args = cli.parse_args(argv)
    pkg = HERE.parents[3]
    n = verify(pkg, args.manifest_sha256)
    if args.stage == "verify":
        print(f"Verified release, {n} development sentences, {len(NAMES)} arms")
    elif args.stage == "run":
        run(args, pkg, n)
    else:
        score(args, pkg)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, ValueError, subprocess.CalledProcessError) as err:
        sys.exit(f"Japanese comparison stopped: {err}")
