"""Download the pinned models for the distillation run and check every file's sha256 (CLOUD-RUN-PLAN 8.7).

Pins come from the files that already pinned them: fish-s2pro.json (Fish S2 Pro: repo, revision, files_sha256) and
the edge download receipts (Qwen3-TTS 1.7B Base with its speech tokenizer, Whisper large-v3, Paraformer-zh: repo,
revision, file list with sha256). All four repositories are public and not gated, so no token is used.
A file whose hash differs is deleted and the run stops.

--source modelscope (for AutoDL, where huggingface.co is out of reach): the same files from ModelScope, checked against
the same sha256 pins (RL-READING 7.3: on 2026-11-27 every pinned weight and config file of the four repositories was
byte-identical there; only README.md and .gitattributes differ, and those docs are skipped). ModelScope serves its
master branch, so the HF revision does not apply; the pins fix the content, and a changed file stops the run.

usage: python fetch_models.py --receipts DIR --fish-json fish-s2pro.json --out DIR [--source hf|modelscope]
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def plan(receipts, fish_json):
    out = []
    fish = json.loads(Path(fish_json).read_text(encoding="utf-8"))["model"]
    # the small Fish config files are not hash-pinned in fish-s2pro.json; the git revision fixes their content, and
    # their sha256 goes into the fetch receipt (None = record only)
    extras = {k: None for k in ("config.json", "model.safetensors.index.json", "tokenizer_config.json",
                                "special_tokens_map.json", "chat_template.jinja")}
    out.append(("fish-s2pro", fish["repo"], fish["revision"], {**extras, **fish["files_sha256"]}))
    names = {"Qwen/Qwen3-TTS-12Hz-1.7B-Base": "Qwen3-TTS-12Hz-1.7B-Base", "openai/whisper-large-v3": "whisper-large-v3",
             "funasr/paraformer-zh": "paraformer-zh"}
    for p in sorted(Path(receipts).glob("DOWNLOAD-RECEIPT*.json")):
        for repo, m in json.loads(p.read_text(encoding="utf-8")).get("models", {}).items():
            if repo in names:
                out.append((names[repo], repo, m["revision"], {k: v["sha256"] for k, v in m["files"].items()}))
    got = {o[1] for o in out}
    missing = [r for r in [fish["repo"], *names] if r not in got]
    if missing:
        raise SystemExit(f"no pin found for {missing}")
    return out


MS_REPO = {"fishaudio/s2-pro": "fishaudio/s2-pro", "Qwen/Qwen3-TTS-12Hz-1.7B-Base": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
           "openai/whisper-large-v3": "AI-ModelScope/whisper-large-v3",
           "funasr/paraformer-zh": "iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"}
MS_SKIP = {"README.md", ".gitattributes"}


def ms_download(repo, name, target):
    """One file from ModelScope's resolve URL, streamed to a temporary name and moved into place."""
    import urllib.parse
    import urllib.request
    url = "https://www.modelscope.cn/models/%s/resolve/master/%s" % (MS_REPO[repo], urllib.parse.quote(name))
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "galatea-fetch/1"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        for block in iter(lambda: r.read(1 << 22), b""):
            f.write(block)
    os.replace(tmp, target)


def main(argv=None):
    ap = argparse.ArgumentParser()
    for k in ("--receipts", "--fish-json", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--source", choices=("hf", "modelscope"), default="hf")
    a = ap.parse_args(argv)
    if a.source == "hf":
        from huggingface_hub import hf_hub_download
    report = {}
    for local, repo, rev, files in plan(a.receipts, a.fish_json):
        d = Path(a.out) / local
        d.mkdir(parents=True, exist_ok=True)
        got_hashes = {}
        skipped = []
        for name, digest in sorted(files.items()):
            target = d / name
            if a.source == "modelscope" and name in MS_SKIP:
                skipped.append(name)
                continue
            if not (target.exists() and (digest is None or sha_file(target) == digest)):
                if a.source == "hf":
                    hf_hub_download(repo_id=repo, filename=name, revision=rev, local_dir=str(d))
                else:
                    ms_download(repo, name, target)
            got = sha_file(target)
            if digest is not None and got != digest:
                os.remove(target)
                raise SystemExit(f"{repo}@{rev} {name}: sha256 {got} != pinned {digest}")
            got_hashes[name] = got
        report[local] = {"repo": repo, "revision": rev, "source": a.source,
                         "modelscope_repo": MS_REPO[repo] if a.source == "modelscope" else None, "files": got_hashes,
                         "unpinned_recorded": sorted(k for k, v in files.items() if v is None), "skipped_docs": skipped}
        print(json.dumps({local: {"revision": rev, "files": len(got_hashes), "source": a.source}}), flush=True)
    (Path(a.out) / "FETCH-RECEIPT.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
