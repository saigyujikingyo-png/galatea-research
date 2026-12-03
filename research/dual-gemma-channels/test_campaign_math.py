"""Campaign entry controls for native evidence and the open B adapter's actual RoPE call."""
import copy
import unittest
from types import SimpleNamespace

import torch

from bridge_campaign import check_cache_runtime
from campaign_model import build_arm, forward
from campaign_plan import receiver_math
from language_math import language_correction, rotate_with_table, torch_route
from language_math_ops import CudaRotation
from pilot_hf_check import small_model
from shared_receiver import TextView


class CPUArithmetic:
    def __init__(self):
        self.positions = []

    def rotations(self, inner):
        def rotate(pos, q, k, width, cache, neox):
            self.positions.append(pos.tolist())
            values = q.reshape(len(pos), -1, width)
            values.copy_(rotate_with_table(values, cache[pos]))
        return {kind:CudaRotation(8,1.,10000.,128,torch.device("cpu"),rotate)
                for kind in set(inner.config.layer_types)}

    def projection(self, router):
        return lambda x, w: x.float() @ w.float().T

    route = staticmethod(torch_route)


class CampaignMath(unittest.TestCase):
    def setUp(self):
        self.spec = {"cache":"vllm-modelopt", "expert":"w4a4-ste", "language":"combined"}
        self.plan = {"scope":"two-step-device-smoke", "receiver_math":self.spec}

    def test_plan_rejects_an_unknown_or_partial_choice(self):
        self.assertIsNone(receiver_math({}))
        self.assertEqual(receiver_math(self.plan), self.spec)
        for spec in [None, {}, {**self.spec,"cache":"hf"}, {**self.spec,"language":"new"}, {**self.spec,"extra":True}]:
            with self.assertRaises(ValueError):
                receiver_math({**self.plan,"receiver_math":spec})
        with self.assertRaises(ValueError):
            receiver_math({**self.plan,"scope":"tiny_cpu_fixture"})

    def test_native_source_and_donor_must_use_same_frozen_weights_as_student(self):
        identity = {"verified_model_files":{"x":"a"}, "worker":{"gpu":"trainer"}, "scope":self.plan["scope"]}
        native = {"backend":"vllm-modelopt","verified_model_files":{"x":"a"},"scope":self.plan["scope"]}
        cache = SimpleNamespace(parts={r:(None,{"runtime_identity":copy.deepcopy(native)})
                                       for r in ("source","receiver")})
        check_cache_runtime(cache,{**identity,"receiver_math":self.spec})
        with self.assertRaises(ValueError):
            check_cache_runtime(cache,identity)
        for role in cache.parts:
            for key, value in [("backend","hf"),("verified_model_files",{"x":"b"}),("scope","tiny_cpu_fixture")]:
                copy_cache = copy.deepcopy(cache)
                copy_cache.parts[role][1]["runtime_identity"][key] = value
                with self.assertRaises(ValueError):
                    check_cache_runtime(copy_cache,{**identity,"receiver_math":self.spec})

    def test_five_open_sites_use_the_same_rotation_as_the_model(self):
        from transformers import Gemma4ForConditionalGeneration
        torch.manual_seed(42)
        torch.set_num_threads(1)
        cfg = small_model().config
        cfg.text_config.enable_moe_block = True
        cfg.text_config.num_experts = 4
        cfg.text_config.top_k_experts = 2
        cfg.text_config.moe_intermediate_size = 8
        cfg.text_config._experts_implementation = "eager"
        model = Gemma4ForConditionalGeneration(cfg).eval().bfloat16().requires_grad_(False)
        view = TextView(model)
        adapter = build_arm("B",view,torch.device("cpu"))
        wire = torch.randn(1,8,16,dtype=torch.bfloat16)
        ids = torch.tensor([[2,3,4,5,6]])
        math = CPUArithmetic()
        with language_correction(model,"combined",math):
            stock,_,_ = forward("B",adapter,view,ids,2,None,"off")
            for step in (1,2):
                adapter.zero_grad(set_to_none=True)
                math.positions.clear()
                logits,_,trace = forward("B",adapter,view,ids,2,wire,"matched",observe=True)
                self.assertEqual(math.positions.count([1]*8),5)
                self.assertEqual(trace["sites"],[6,12,18,24,30])
                if step == 1:
                    self.assertTrue(torch.equal(logits,stock))
                logits[:32].float().sum().backward()
                for site in adapter.sites.values():
                    self.assertTrue(torch.isfinite(site.gate.grad) and site.gate.grad.abs() > 0)
                    for matrix in (site.map.down, site.map.up):
                        grad = matrix.weight.grad
                        self.assertTrue(torch.isfinite(grad).all())
                        self.assertEqual(bool(grad.abs().max() > 0),step == 2)
                    if step == 1:
                        with torch.no_grad():
                            site.gate.add_(site.gate.grad,alpha=-.1)


if __name__ == "__main__":
    unittest.main()
