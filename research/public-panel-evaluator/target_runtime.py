"""Load the issued O300 and public trainer in exactly the same receiver-side dependency order."""
from contextlib import contextmanager, ExitStack
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace


def module_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def normalized_sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()


def verify_checkout(root, pins):
    canonical=json.dumps(pins,sort_keys=True,separators=(",",":")).encode()
    if hashlib.sha256(canonical).hexdigest()!="984b6e4be3bf8b40fd2a6f7cadc36769051bfe549069899f16b805f22ab6113f":
        raise ValueError("different registered training checkout")
    for name, expected in pins.items():
        if normalized_sha(root/name) != expected:
            raise ValueError("different issued Python source: "+Path(name).name)


def config(config_bytes, root, board):
    data = json.loads(config_bytes)
    names = ("model","source_kit","plan","index","o","sender","pilot","decoder","transformers_wheel","fit12","train")
    a = SimpleNamespace(**{k:Path(data[k]).resolve(strict=True) for k in names},
        cpu_fixture=False,expected_uuid=board["uuid"],device_class=board["class"],
        reserve_mib=board["reserve_mib"],expert_cache_mib=board["expert_cache_mib"])
    a.research = Path(root).resolve(strict=True)
    return a


@contextmanager
def training_environment(a, pins):
    """Source vLLM runs in a separate process. This Python owns the original training-wheel overlay."""
    verify_checkout(a.research,pins)
    fit = a.research/"dual-gemma-paired-sender"
    add = [str(fit),str(a.research/"dual-gemma-oracle")]
    sys.path[:0]=add
    from fixed_o300_records import source_kit
    source_kit(a.source_kit)
    from campaign_overlay import training_transformers
    with training_transformers(a.transformers_wheel):
        for name in ("sender_module","sender_distill"):
            module_file(name,a.research/"dual-gemma-channels"/(name+".py"))
        from paired_run import source_id
        from target_readout import TRAIN_CODE, require
        require(source_id()==TRAIN_CODE,"changed paired trainer modules")
        yield
