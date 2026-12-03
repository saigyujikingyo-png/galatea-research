"""Verify the public fixture over the actual custody-child process without evaluating protected material."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(engine, checkpoints, which, doc, success=True):
    args = [sys.executable, "-B", str(engine), "--checkpoint", str(checkpoints / f"checkpoint-{which}.pt")]
    proc = subprocess.run(args, input=json.dumps(doc, ensure_ascii=False).encode(), capture_output=True,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=120)
    if success:
        if proc.returncode or proc.stderr or not proc.stdout:
            raise ValueError("public fixture child failed")
        result = json.loads(proc.stdout)
        assert set(result) == {"schema", "panel", "checkpoint", "events", "anchors"}
        assert result["schema"] == "galatea.private-evaluation.returns.v1"
        assert result["panel"] == doc["panel"] and result["checkpoint"] == doc["checkpoint"]
        assert len(result["events"]) == 192 and len(result["anchors"]) == 64
        return result
    assert proc.returncode != 0 and not proc.stdout and proc.stderr.strip() == b"PANEL_EVALUATOR_FAILED"
    return proc.returncode


def change_after_validation(engine, checkpoints, req, tmpdir):
    import importlib
    import io
    import tempfile
    import zipimport
    from types import SimpleNamespace
    from unittest.mock import patch

    module_code = zipimport.zipimporter(str(engine)).get_code("__main__")
    namespace = {"__name__":"isolated_custody_main"}
    exec(module_code, namespace)
    previous = sys.modules.pop("selected_backend", None)
    try:
        sys.path.insert(0, str(engine))
        backend = importlib.import_module("selected_backend")
        original = backend.open_backend
        with tempfile.TemporaryDirectory(dir=tmpdir) as testdir:
            live = Path(testdir)/"candidate.pt"
            live.write_bytes((checkpoints/"checkpoint-a.pt").read_bytes())
            b = (checkpoints/"checkpoint-b.pt").read_bytes()

            def swap(*args):
                live.write_bytes(b)
                return original(*args)

            pipe = io.BytesIO()
            with patch.object(backend,"open_backend",swap), patch.object(sys,"argv",["evaluator","--checkpoint",str(live)]), \
                 patch.object(sys,"stdin",SimpleNamespace(buffer=io.BytesIO(json.dumps(req).encode()))), \
                 patch.object(sys,"stdout",SimpleNamespace(buffer=pipe)):
                assert namespace["main"]() == 0
            assert live.read_bytes() == b
            return json.loads(pipe.getvalue())
    finally:
        sys.path.remove(str(engine))
        sys.modules.pop("selected_backend", None)
        if previous is not None:
            sys.modules["selected_backend"] = previous


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--evaluator", required=True, type=Path)
    p.add_argument("--fixture", required=True, type=Path)
    p.add_argument("--legacy-evaluator", type=Path)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    sys.path.insert(0, str(a.source))
    import numpy as np
    import torch
    from fixture_backend import open_backend
    from panel_eval import image_rgb

    torch.set_num_threads(1)
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    req = {v: json.loads((a.fixture / f"request-{v}.json").read_bytes()) for v in "ab"}
    results = {v: run(a.evaluator, a.fixture, v, req[v]) for v in "ab"}
    aa, bb = results["a"], results["b"]
    race = change_after_validation(a.evaluator, a.fixture, req["a"], os.environ["TEMP"])
    assert race == aa
    legacy_seen = None
    if a.legacy_evaluator:
        legacy = change_after_validation(a.legacy_evaluator, a.fixture, req["a"], os.environ["TEMP"])
        legacy_seen = legacy["checkpoint"] == req["a"]["checkpoint"] and legacy["events"] == bb["events"] and legacy["anchors"] == bb["anchors"]
        assert legacy_seen
    again = run(a.evaluator, a.fixture, "a", req["a"])
    assert aa == again
    cross = sum(x[c] != y[c] for x,y in zip(aa["events"], bb["events"], strict=True) for c in ("matched","swapped"))
    hist = sum(x["matched"] != x["swapped"] for x in aa["events"])
    assert hist > 0 and cross > 0
    first = req["a"]["pairs"][0]["members"]
    swap = copy.deepcopy(req["a"])
    for j in range(2):
        for field in ("history", "png_sha256"):
            swap["pairs"][0]["members"][j][field] = first[1-j][field]
    mirror = run(a.evaluator, a.fixture, "a", swap)
    for i in (0, 1):
        assert mirror["events"][i]["matched"] == aa["events"][i]["swapped"]
        assert mirror["events"][i]["swapped"] == aa["events"][i]["matched"]
    assert mirror["events"][2:] == aa["events"][2:]
    changed = {}
    for field in ("history", "png_sha256"):
        modified = copy.deepcopy(req["a"])
        m = modified["pairs"][0]["members"][0]
        if field == "history":
            m[field] = "Entirely new public exercise: solid violet waves."
        else:
            source = m[field]
            m[field] = first[1][field]
            if not any(x["png_sha256"] == source for pair in modified["pairs"] for x in pair["members"]):
                del modified["images"][source]
        out = run(a.evaluator, a.fixture, "a", modified)
        changed[field] = sum(x[c] != y[c] for x,y in zip(aa["events"], out["events"], strict=True) for c in ("matched","swapped"))
        assert changed[field] == 2

    # An independently normalized full row pair, with identical anchor text on both paths.
    model = open_backend((a.fixture/"checkpoint-a.pt").read_bytes(), req["a"]["panel"], req["a"]["checkpoint"])
    differences = []
    with torch.inference_mode(), model.source() as encode, model.receiver() as read:
        for i, anchor in enumerate(req["a"]["anchors"]):
            pair = req["a"]["pairs"][i % 96]
            m = pair["members"][0]
            png = m["png_sha256"]
            with image_rgb(req["a"]["images"][png],png) as image:
                wire = encode(pair["pair"],m["event"],m["history"],image,png)
            rows = [read(anchor["prompt"],c,w).numpy().astype(np.float64) for c,w in (("off",None),("unrelated",wire))]
            assert [len(z) for z in rows] == [256,256]
            probs = [np.exp(z-z.max()) / np.exp(z-z.max()).sum() for z in rows]
            expected = (probs[0] * (np.log(probs[0])-np.log(probs[1]))).sum()
            differences.append(abs(float(expected)-aa["anchors"][i]["kl"]))
    assert max(differences) < 1e-12
    wrong = run(a.evaluator,a.fixture,"b",req["a"],False)
    duplicate = copy.deepcopy(req["a"])
    duplicate["pairs"][1]["members"][0]["event"] = first[0]["event"]
    foreign = dict(req["a"],panel="a"*64)
    failures = {"wrong_checkpoint":wrong, "duplicate_event":run(a.evaluator,a.fixture,"a",duplicate,False),
                "unregistered_panel":run(a.evaluator,a.fixture,"a",foreign,False)}
    report = {"scope":"public fixture CPU only","evaluator_sha256":sha(a.evaluator.read_bytes()),
              "checkpoints":{v: req[v]["checkpoint"] for v in "ab"},
              "source_per_candidate":192,"receiver_member_conditions_per_candidate":384,
              "receiver_anchor_conditions_per_candidate":128,"full_vocabulary":256,"choice_ids":[65,66],
              "within_weight_event_rows_different":hist,"across_weights_different_conditions":cross,
              "same_weight_repeat_exact":True,"post_hash_path_replacement_kept_signed_a":True,
              "legacy_path_replacement_reported_a_used_b":legacy_seen,"mirror_first_pair_conditions":4,
              "changed_conditions_on_one_input":changed,"kl_same_prompt_checked":len(differences),
              "kl_max_independent_abs_error":max(differences),"weight_changed_anchor_kls":sum(x!=y for x,y in zip(aa["anchors"],bb["anchors"],strict=True)),
              "anchors_off_to_open_range":[min(x["kl"] for x in aa["anchors"]),max(x["kl"] for x in aa["anchors"])],
              "failures":failures,"official_panel_runs":0,"full_model_requests":0}
    with a.out.open("x",encoding="utf-8") as f:
        json.dump(report,f,sort_keys=True,indent=2,allow_nan=False)
    print(json.dumps(report,sort_keys=True))


if __name__ == "__main__":
    main()
