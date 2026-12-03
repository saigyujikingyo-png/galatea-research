"""Operator-side imports and custody of the existing F2q implementation."""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

DISPATCH_SHA = "caaa85fc223010aa66d085e03e822e3772df1320be8151f5b1fc679979a7be53"
INDEX_SHA = "792c9ae6de4ec432a71a63756ebc830b496bb7630fd99d78c3fffaf970bb3e04"
CAPTURE_SHA = "2eaa407dc803a419c6e9813567af8b48db670b77e85e0e293faf4ef27b868058"
RESPONSE_SHA = "a82efc07d5dca1b48b438f784b2f615085c66a26bf53c90aa1e5d92b7603f589"
OLD_ROWS_SHA = "bf74adf1b121e98511b26b99b03526df2d6a608d8f6592e49157f1eae812ccdf"
OLD_REQUESTS_SHA = "b95b1a02e5bd8c9cde5e2d2bd0c4c9cd0253d3968d93f9299e4e6c24079c2038"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pinned(path, expected):
    if sha(path) != expected:
        raise ValueError("source digest mismatch: " + str(path))
    return Path(path)


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",",":"),
                                     sort_keys=True,allow_nan=False).encode()).hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


class Reference:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.plan = read(pinned(self.directory/"dispatch.json",DISPATCH_SHA))
        self.index = read(pinned(Path(self.plan["old_out"])/"INDEX.json",INDEX_SHA))
        frozen = Path(self.plan["frozen_dir"])
        for name,h in self.index["codeSha256"].items():
            pinned(frozen/name,h)
        sys.path.insert(0,str(frozen))
        self.original = module("run_exp26b",frozen/"run_exp26b.py")
        self.R, self.B, self.Q = self.original.R, self.original.B, self.original.Q
        if self.original.check_vendor() != self.index["vendorSha256"]:
            raise ValueError("vendored F2q implementation changed")
        self.capture = module("native26b_capture", pinned(self.directory/"capture26b-03.py",CAPTURE_SHA))
        self.response = module("native26b_response",pinned(self.directory/"gemma_response_03.py",RESPONSE_SHA))

    def dialogues(self):
        rows = self.R.load_dialogues(*self.R.PINS["public"])
        ids = [r["dialogueId"] for r in rows]
        if ids != self.index["roster"] or len(set(ids)) != 60:
            raise ValueError("World A enrollment changed")
        return rows

    def context(self, client, counter):
        R = self.R
        bank = R.load_bank(*R.PINS["bank"],*R.PINS["vectors"])
        ft = R.load_form_tools()
        # This is the reference evaluator's already enrolled public, non-revoked
        # World A bank; no dialogue can add to it or read a sibling's predictions.
        encoder = R.E5QueryEncoder()
        ranker = R.NodeCoreRanker(bank,R.CORE_REPO)
        settings = dict(model="gemma",max_tokens=4096,temperature=0.0,top_p=1.0,
                        thinking="off",structured_mode="response_format")
        return self.B.Context(client,counter,encoder,ranker,bank,settings,ft["lang_of"])

    def historical(self):
        a = self.directory/"actual-03"/"records"
        return self.original.read_jsonl(str(pinned(a/"F2q.jsonl",OLD_ROWS_SHA)))


def quiet_children():
    if os.name == "nt":
        base = subprocess.Popen
        class Hidden(base):
            def __init__(self,*args,**kwargs):
                kwargs["creationflags"] = kwargs.get("creationflags",0) | subprocess.CREATE_NO_WINDOW
                super().__init__(*args,**kwargs)
        subprocess.Popen = Hidden
