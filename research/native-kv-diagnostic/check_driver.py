"""Exercise terminal states with a prior *synthetic CPU* stream; never pass device returns here."""

import argparse
import asyncio
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace, ModuleType

import torch


async def run_case(src, out, mode, driver, device):
    if not (src / "wave-status.json").exists():
        raise ValueError("expected full author CPU fixture")

    class Engine:
        def __init__(self):
            self.n = 0
            self.active = None

        async def collective_rpc(self, name, args):
            action, r = args
            assert name == "native_diag"
            if action == "attach":
                return [
                    {
                        "model_class": "Gemma4ForConditionalGeneration",
                        "global_sites": [6, 12, 18, 24, 30],
                    }
                ]
            if action == "detach":
                return [True]
            if action == "arm":
                self.active = r
                return [True]
            if action == "take":
                r = self.active
                s = torch.load(
                    src / (r["arm"] + "-" + r["row_id"] + ".pt"), weights_only=True, map_location="cpu"
                )
                s["uid"] = r["uid"] + "-cpu"
                s["nonce"] = r["nonce"]
                if mode == "missing_layer" and r["index"] == 10:
                    del s["local"][6]
                if mode == "unstable" and r["index"] == 1:
                    s["native_logits"] = s["native_logits"].clone()
                    s["native_logits"].flatten()[7] = -torch.inf
                if mode == "bad_all" and r["index"] == 13:
                    s["local"][1]["same_donor_dense"]["rel_l2"] = 0.1
                if mode == "bad_local" and r["index"] == 10:
                    s["local"][6]["same_donor_dense"]["rel_l2"] = 0.1
                if mode == "bad_rebuild" and r["index"] == 11:
                    s["local"][6]["replay_vs_captured"]["K"]["rel_l2"] = 0.1
                out = io.BytesIO()
                torch.save(s, out)
                return [out.getvalue()]
            raise AssertionError(action)

        async def generate(self, prompt, params, uid):
            r = self.active
            self.n += 1
            if mode == "lost" and r["index"] == 3:
                raise RuntimeError("lost simulated acknowledgement")
            s = torch.load(
                src / (r["arm"] + "-" + r["row_id"] + ".pt"), weights_only=True, map_location="cpu"
            )
            yield SimpleNamespace(
                finished=True, request_id=uid, outputs=[SimpleNamespace(token_ids=[s["argmax"]])]
            )

    e = Engine()
    calls = []

    def guard(r, **kw):
        calls.append(kw)
        if mode == "stop" and len(calls) == 4:
            raise RuntimeError("synthetic STOP")

    def allowed(arm):
        return mode != ("budget_" + arm)

    try:
        ret = await driver.evaluate(
            e,
            json.loads((device / "wave-inputs.json").read_bytes()),
            device / "event.png",
            out,
            reservation="CPU-mock",
            assert_live=guard,
            can_start_arm=allowed,
        )
    except (RuntimeError, ValueError):
        if mode not in ("stop", "lost", "missing_layer"):
            raise
        ret = None
    j = json.loads((out / "wave-status.json").read_bytes())
    expect = {
        "unstable": ("complete", 14, 14, True),
        "bad_all": ("numerical_stop", 14, 14, False),
        "bad_local": ("numerical_stop", 13, 13, False),
        "bad_rebuild": ("numerical_stop", 13, 13, False),
        "missing_layer": ("interrupted", 11, 10, None),
        "lost": ("interrupted", 4, 3, None),
        "stop": ("interrupted", 2, 2, None),
        "budget_capture_match": ("boundary_stop", 6, 6, True),
        "budget_self_local": ("boundary_stop", 10, 10, True),
        "budget_all_local": ("boundary_stop", 13, 13, True),
    }
    actual = (j["outcome"], j["intents"], j["returned"], ret)
    assert actual == expect[mode] and e.n == j["intents"], (mode, actual, expect[mode], e.n)
    if mode == "unstable":
        assert not j["repeat_stable"] and j["all_local_pass"]
    return actual


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("device", "cpu_wave", "out"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    sys.path.insert(0, str(a.device))
    fake = ModuleType("vllm")
    fake.SamplingParams = lambda **k: SimpleNamespace(**k)
    sys.modules["vllm"] = fake
    import diagnose

    a.out.mkdir(exist_ok=False)
    tests = (
        "unstable",
        "bad_local",
        "bad_rebuild",
        "bad_all",
        "missing_layer",
        "lost",
        "stop",
        "budget_capture_match",
        "budget_self_local",
        "budget_all_local",
    )
    res = {m: asyncio.run(run_case(a.cpu_wave, a.out / m, m, diagnose, a.device)) for m in tests}
    print(json.dumps(res, sort_keys=True))
