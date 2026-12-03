"""Numerical and backward controls for the two language-only factors."""
import inspect
import types
import unittest

import torch
from torch import nn
from transformers.models.gemma4 import modeling_gemma4 as hf

from language_math import (GateProjection, NativeRotation, SelectedWeights, language_correction,
                           native_scale_rows, rotate_with_table, torch_route)


def cpu_project(x, w):
    return x.float() @ w.float().T


class FixtureRotation:
    def __init__(self, dim, partial=False):
        angle = torch.arange(5, dtype=torch.float32)[:, None] * torch.tensor([.375, 0. if partial else .8125])
        self.cos_sin_cache = torch.cat((angle.cos(), angle.sin()), dim=-1).bfloat16()
        self.head_size = dim

    def __call__(self, positions, q, k):
        require_none = k is None
        assert require_none
        x = q.view(len(positions), -1, self.head_size)
        # Distinct implementation of the FP32 half-pair rotation inside the fixture operator.
        c, s = self.cos_sin_cache[positions].float().chunk(2, -1)
        z = x.float().reshape(len(x), -1, 2, self.head_size//2)
        matrix = torch.stack((c, -s, s, c), dim=1).reshape(len(x), 2, 2, -1)
        out = torch.einsum("tijc,thjc->thic", matrix, z)
        q.copy_(out.reshape_as(q).to(q.dtype))
        return q, None


class ArithmeticFixture:
    def __init__(self):
        self.op = FixtureRotation(4)

    def rotations(self, layer):
        return {"full_attention": self.op, "sliding_attention": self.op}

    def projection(self, router):
        return cpu_project

    route = staticmethod(torch_route)


def build_fixture(depth=1):
    from transformers import Gemma4TextConfig
    config = Gemma4TextConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=depth, num_attention_heads=2, num_key_value_heads=1, head_dim=4,
        global_head_dim=4, num_global_key_value_heads=1, layer_types=["sliding_attention"]*(depth-1)+["full_attention"],
        hidden_size_per_layer_input=0, enable_moe_block=True, moe_intermediate_size=8,
        num_experts=4, top_k_experts=2, use_cache=False, max_position_embeddings=64)
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    model = hf.Gemma4TextModel(config).eval().bfloat16()
    # Stock Gemma initializes this scalar to one in its conditional model wrapper.
    model.layers[0].layer_scalar.fill_(1.0)
    model.layers[0].router.per_expert_scale.data.fill_(1.0)
    return model, types.SimpleNamespace(model=types.SimpleNamespace(language_model=model))


class TestLanguageMath(unittest.TestCase):
    def test_rope_bf16_forward_partial_and_adjoint(self):
        torch.manual_seed(31)
        x = torch.randn(2, 3, 2, 4, dtype=torch.bfloat16, requires_grad=True)
        pos = torch.tensor([[0, 2, 4]])
        old = x.detach().clone()
        g = torch.randn_like(x)
        for partial in (True, False):
            op = FixtureRotation(4, partial)
            y = NativeRotation.apply(x, pos, op)
            coeff = op.cos_sin_cache[pos.expand(2, -1)]
            self.assertTrue(torch.equal(y, rotate_with_table(x, coeff)))
            dx, = torch.autograd.grad(y, x, g)
            self.assertTrue(torch.equal(dx, rotate_with_table(g, coeff, transpose=True)))
            self.assertTrue(torch.equal(x, old))
            self.assertTrue(torch.equal(y[:, 0], x[:, 0]))
            if partial:
                self.assertTrue(torch.equal(y[..., [1, 3]], x[..., [1, 3]]))

    def test_registered_tables_include_nonrotated_global_frequencies(self):
        from language_math_ops import CudaRotation
        from language_math_physical import local_table
        pos = torch.tensor([0,4,5,133,260,261,348])
        sliding = CudaRotation(256,1.,10000.,262144,torch.device("cpu"),None)
        full = CudaRotation(512,.25,1e6,262144,torch.device("cpu"),None)
        sliding.prepare(pos)
        full.prepare(pos)
        self.assertTrue(torch.equal(local_table(pos).bfloat16(),sliding.cos_sin_cache[pos]))
        c,s = full.cos_sin_cache.chunk(2,-1)
        self.assertTrue(torch.equal(c[:,64:],torch.ones_like(c[:,64:])))
        self.assertTrue(torch.equal(s[:,64:],torch.zeros_like(s[:,64:])))
        self.assertTrue(s[1,:64].abs().min()>0)
        with self.assertRaisesRegex(ValueError,"outside model"):
            full.prepare(torch.tensor([-1,0]))

    def test_scale_order_and_fp32_accumulation(self):
        torch.manual_seed(37)
        x = torch.randn(16, 2816).bfloat16()
        s = torch.randn(2816).bfloat16()
        w = torch.randn(8, 2816).bfloat16()
        old = (x*s)*(2816**-.5)
        new = native_scale_rows(x, s)
        self.assertGreater(torch.count_nonzero(old != new).item(), 0)
        native = GateProjection.apply(new, w, cpu_project)
        self.assertEqual(native.dtype, torch.float32)
        self.assertGreater(torch.count_nonzero(native != torch.nn.functional.linear(new, w).float()).item(), 0)

    def test_fp32_projection_vjp(self):
        x = torch.tensor([[1., 2., 3.], [-4., 6., 8.]], requires_grad=True)
        w = torch.tensor([[4., 1., -2.], [1., 3., 5.]], requires_grad=True)
        y = GateProjection.apply(x, w, cpu_project)
        g = torch.tensor([[.5, -.5], [2., 1.]])
        dx, dw = torch.autograd.grad(y, (x,w), g)
        self.assertTrue(torch.equal(dx, g@w))
        self.assertTrue(torch.equal(dw, g.T@x))

    def test_native_topk_ties_and_fixed_route_vjp(self):
        x = torch.tensor([[2., 2., -0., +0., -2.], [-1., 1., 0., .5, -3.]], requires_grad=True)
        s = torch.tensor([1., 2., .5, 0., 1.], requires_grad=True)
        y, ids = SelectedWeights.apply(x, s, 3, torch_route)
        self.assertEqual(ids.tolist(), [[0,1,3],[1,3,2]])
        g = torch.tensor([[.5, .25, 1.], [1.25,-.5,3.]])
        dx, ds = torch.autograd.grad(y, (x,s), g)
        continuous = torch.softmax(x.gather(1, ids), -1) * s[ids]
        expected = torch.autograd.grad(continuous, (x,s), g)
        torch.testing.assert_close(dx, expected[0])
        torch.testing.assert_close(ds, expected[1])
        self.assertTrue(torch.equal(dx[:, 4], torch.zeros(2)))

    def test_official_language_forward_and_input_vjp(self):
        torch.manual_seed(71)
        model, wrapper = build_fixture()
        arithmetic = ArithmeticFixture()
        x = torch.randn(1, 4, 16, dtype=torch.bfloat16, requires_grad=True)
        g = torch.randn_like(x)
        original = hf.apply_rotary_pos_emb
        unpatched = inspect.getattr_static(model.rotary_emb, "forward")
        for mode in ("baseline","rope","router","combined"):
            hits=[]
            def observe(d, rows, logits):
                hits.append((d, logits.dtype))
            with language_correction(wrapper, mode, arithmetic, observe):
                z = model(inputs_embeds=x, use_cache=False).last_hidden_state
                grad, = torch.autograd.grad(z, x, g)
            self.assertTrue(torch.isfinite(grad).all() and grad.abs().max()>0)
            self.assertEqual(hits, [(1, torch.float32)] if mode in ("router","combined") else [])
            self.assertIs(original, hf.apply_rotary_pos_emb)
            self.assertIs(inspect.getattr_static(model.rotary_emb,"forward"), unpatched)

    def test_six_layer_observers_through_public_hf_forward(self):
        from language_math_run import compare_sites, observe_layers
        torch.manual_seed(13)
        model, wrapper = build_fixture(6)
        ids = [1,2,3,4]
        x = torch.randn(1,len(ids),16,dtype=torch.bfloat16)
        for mode in ("rope","router","combined"):
            with observe_layers(wrapper, True, ids, mode) as (trace, note):
                with language_correction(wrapper, mode, ArithmeticFixture(), note):
                    model(inputs_embeds=x,use_cache=False)
            snap = {"ids": trace.ids, "positions": trace.positions, "layers": trace.layers}
            report = compare_sites(trace,snap)
            self.assertEqual(report[1]["routes"]["same_set_rows"],len(ids))
            self.assertEqual(report[6]["attn_q"]["different_rows"],0)

    def test_vision_falls_through_and_exception_restores(self):
        model, wrapper = build_fixture()
        orig = hf.apply_rotary_pos_emb
        x = torch.randn(1,2,2,4)
        c, s = torch.randn(1,2,4), torch.randn(1,2,4)
        expected = orig(x, c, s, 2)
        with self.assertRaisesRegex(RuntimeError, "simulated"):
            with language_correction(wrapper, "combined", ArithmeticFixture()):
                self.assertTrue(torch.equal(expected, hf.apply_rotary_pos_emb(x, c, s, 2)))
                raise RuntimeError("simulated")
        self.assertIs(orig, hf.apply_rotary_pos_emb)


if __name__ == "__main__":
    unittest.main()
