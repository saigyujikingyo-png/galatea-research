"""Child operations for the pinned official Gemma snapshot and physical GPU verification."""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import sys
from uuid import uuid4

MODEL = "nvidia/Gemma-4-26B-A4B-NVFP4"
REVISION = "a19cfe00be84568a6867111c9a68c9c44fdcffe6"


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def registry(path):
    module = importlib.util.spec_from_file_location("gemma_release_registry", path)
    loaded = importlib.util.module_from_spec(module)
    sys.modules[module.name] = loaded
    module.loader.exec_module(loaded)
    if loaded.REV != REVISION:
        raise ValueError("model revision changed")
    return loaded


def local_copy(src, dst):
    src = Path(src).resolve(strict=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def model(args):
    reg = registry(args.registry)
    target = args.target
    # The signature and complete model loader allowlist come from the released pilot.
    # The Hugging Face download cache is separate from the clean from_pretrained view.
    if target.exists():
        state = reg.inputs_identity(target, weights=True)
        return {"status": "COMPLETE", "cache": "verified_existing", "files": state}
    temp = target.parent / ("prepare-" + uuid4().hex)
    temp.mkdir(parents=True, exist_ok=False)
    for name in sorted(set(reg.ASSETS) | set(reg.SHARDS) | {"model.safetensors.index.json"}):
        if args.fixture_source is not None:
            src = args.fixture_source / name
        else:
            from huggingface_hub import hf_hub_download
            src = hf_hub_download(repo_id=MODEL, revision=REVISION, filename=name,
                                  endpoint="https://huggingface.co", cache_dir=str(args.hf_cache))
        local_copy(src, temp / name)
    state = reg.inputs_identity(temp, weights=True)
    temp.rename(target)
    return {"status": "COMPLETE", "cache": "validated_download", "files": state}


def installed(wanted):
    values = {k: importlib.metadata.version(k) for k in wanted}
    for name, want in wanted.items():
        if values[name] != want:
            raise ValueError("different installed version for %s: %s" % (name, values[name]))
    packages = sorted({(x.metadata["Name"], x.version) for x in importlib.metadata.distributions()
                       if x.metadata.get("Name")})
    return {"status": "COMPLETE", "required": values, "python": platform.python_version(), "packages": packages}


def gpu(args):
    import torch
    if torch.cuda.device_count() != 1:
        raise ValueError("role does not see exactly one GPU")
    p = torch.cuda.get_device_properties(0)
    uuid = str(p.uuid).lower().removeprefix("gpu-")
    if uuid != args.uuid.lower().removeprefix("gpu-"):
        raise ValueError("torch and scheduler name different physical GPUs")
    if (p.major, p.minor) != (12,0):
        raise ValueError("expected SM120")
    x = torch.tensor([1.,2.], device="cuda:0")
    y = x.square().sum()
    torch.cuda.synchronize()
    if y.item() != 5:
        raise ValueError("role CUDA operation failed")
    return {"status": "COMPLETE", "uuid": str(p.uuid), "name": p.name,
            "capacity_bytes": p.total_memory, "sm": [p.major,p.minor], "logical_device": 0,
            "torch": torch.__version__, "cuda_build": torch.version.cuda, "probe_result": y.item()}


def main():
    p = argparse.ArgumentParser()
    cmds = p.add_subparsers(dest="op", required=True)
    m = cmds.add_parser("model")
    for field in ("registry","target","hf-cache"):
        m.add_argument("--" + field, type=Path, required=True)
    m.add_argument("--fixture-source", type=Path)
    i = cmds.add_parser("installed")
    i.add_argument("--wanted", required=True)
    g = cmds.add_parser("gpu")
    g.add_argument("--uuid", required=True)
    for parser in (m,i,g):
        parser.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    load = {"model": lambda: model(a), "installed": lambda: installed(json.loads(a.wanted)), "gpu": lambda: gpu(a)}
    save(a.out, load[a.op]())


if __name__ == "__main__":
    main()
