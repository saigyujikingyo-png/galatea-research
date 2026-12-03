"""Small CPU controls for the independent native-input/FP4 ablations."""
import unittest
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from native_counterfactual import projected_image
from native_expert_math import ActivationSTE, block_qdq, layer_scales, up_with_gate_scale
from native_scatter_check import reconstruct
from pilot_inputs import IMAGE


class NativeMathTests(unittest.TestCase):
    def test_explicit_rne_and_identity_vjp(self):
        src=torch.tensor([.25,.75,1.25,1.75,2.5,3.5,5.,6.],dtype=torch.bfloat16)
        x=torch.cat((src,-src))[None].requires_grad_()
        expected=torch.tensor([0,1,1,2,2,4,4,6],dtype=src.dtype)
        result=ActivationSTE.apply(x,torch.tensor(1.))
        self.assertTrue(torch.equal(result[0],torch.cat((expected,-expected))))
        dx,=torch.autograd.grad(result.sum(),(x,))
        self.assertTrue(torch.equal(dx,torch.ones_like(x)))
        self.assertEqual(torch.count_nonzero(block_qdq(0*x,torch.tensor(1.))).item(),0)

    def test_bound_native_image_and_hook_lifetime(self):
        block=nn.Identity()
        x=torch.ones(1,2,4,dtype=torch.bfloat16)
        native=x[0]*2
        with projected_image(block,native,{}) as _:
            self.assertTrue(torch.equal(block(x)[0],native))
        with self.assertRaises(ValueError):
            with projected_image(block,native[:1],{}):
                block(x)
        self.assertFalse(block._forward_hooks)
        self.assertTrue(torch.equal(block(x),x))

    def test_no_visual_on_blind_prompt(self):
        words={10:torch.ones(4,dtype=torch.bfloat16)}
        ids=torch.tensor([10,IMAGE,10])
        y=reconstruct(words,ids,torch.zeros(1,4,dtype=torch.bfloat16),4)
        self.assertTrue(torch.equal(y[:,0],torch.tensor([2,0,2],dtype=torch.bfloat16)))
        with self.assertRaises(ValueError):
            reconstruct(words,ids[:1],y[1:2],4)

    def test_gate_scale_and_cache_are_independent(self):
        # The real decoder is supplied by the pinned module through expert_matrix's globals.
        # Make scalar-rescaling observable before the result is rounded.
        def decode(packed, block, scale):
            self.assertEqual(packed.item(),6)
            self.assertEqual(block.item(),1)
            return (packed.float()*block.float()*scale).bfloat16()
        class Reader:
            capacity=2
            cached_bytes=0
            decode_count=0
            def raw(self,name):
                values={"up_proj.weight":6,"up_proj.weight_scale":1,"up_proj.weight_scale_2":9,
                        "gate_proj.weight_scale_2":3}
                return torch.tensor(values[name])
            def expert_matrix(self,name): return name
        reader=Reader()
        reader.cache=OrderedDict()
        with patch.dict(reader.expert_matrix.__func__.__globals__,{"dequant_nvfp4":decode}):
            first=up_with_gate_scale(reader,"")
            self.assertEqual(first.item(),18)
            self.assertIs(up_with_gate_scale(reader,""),first)
            self.assertEqual(reader.decode_count,1)
            self.assertNotIn("up_proj",reader.cache)

    def test_activation_scales_include_all_unrouted_experts(self):
        data={}
        for i in range(3):
            for j,p in enumerate(("gate_proj","up_proj","down_proj")):
                data[f"layers.0.{i}.{p}.input_scale"]=torch.tensor(float(1+3*i+j))
                data[f"layers.0.{i}.{p}.weight_scale_2"]=torch.tensor(float(2 if i==1 and j==1 else 1))
        class Source:
            def get_tensor(self,key):return data[key]
        reader=SimpleNamespace(files={"s":Source()},index=dict.fromkeys(data,"s"),device="cpu")
        scales,proof=layer_scales(SimpleNamespace(prefix="layers.0",count=3,reader=reader))
        self.assertEqual([x.item() for x in scales],[8,9])
        self.assertEqual(proof["different_w1_w3_globals"],1)


if __name__=="__main__":
    unittest.main()
