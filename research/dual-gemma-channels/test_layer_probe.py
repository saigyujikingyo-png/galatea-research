"""Controls use actual Transformers 5.22.2 eager attention, RMS and MoE on a small CPU model."""
from contextlib import ExitStack
from copy import deepcopy
import unittest
from unittest.mock import patch

import torch
from transformers.models.gemma4 import modeling_gemma4 as hf

from layer_probe import attention_replay, read_layers, route_differences
from layer_probe_hooks import Hooks
from pilot_inputs import IMAGE


class LayerControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(4619)
        cfg=hf.Gemma4TextConfig(hidden_size=16,intermediate_size=24,vocab_size=64,num_hidden_layers=2,
            num_attention_heads=2,num_key_value_heads=1,head_dim=8,global_head_dim=8,num_global_key_value_heads=1,
            layer_types=["sliding_attention","full_attention"],use_bidirectional_attention="vision",
            num_experts=4,top_k_experts=2,moe_intermediate_size=12,enable_moe_block=True,
            hidden_size_per_layer_input=0,sliding_window=12,use_cache=False,max_position_embeddings=64)
        cfg._attn_implementation="eager"
        cfg._experts_implementation="eager"
        cls.model=hf.Gemma4TextModel(cfg).eval().to(torch.bfloat16)
        cls.ids=[2,6,IMAGE,IMAGE,IMAGE,7,8]
        cls.x=torch.randn(1,len(cls.ids),16,dtype=torch.bfloat16)
        cls.pos=torch.arange(len(cls.ids))[None]
        types=torch.tensor([[int(i==IMAGE) for i in cls.ids]])
        cls.mask=hf.create_masks_for_vision_model(cfg,cls.x,torch.ones_like(types),None,cls.pos,
                    hf.get_block_sequence_ids_for_mask(types,cls.x.device))

    def capture(self, intervention=None):
        model=self.model
        with torch.no_grad(), ExitStack() as stack:
            if intervention=="rms":
                def change(_,args,x):
                    out=x.clone()
                    out[0,3,0]+=0.25
                    return out
                stack.callback(model.layers[0].input_layernorm.register_forward_hook(change).remove)
            if intervention=="expert":
                def change(_,args,x):
                    out=x.clone()
                    out[-1,1]+=0.25
                    return out
                stack.callback(model.layers[0].experts.register_forward_hook(change).remove)
            observer=Hooks(model.layers,"hf",stack)
            observer.install_hf_attention(hf)
            observer.start(self.ids)
            mask=self.mask if intervention!="mask" else {**self.mask,"sliding_attention":self.mask["full_attention"]}
            model(inputs_embeds=self.x,position_ids=self.pos,attention_mask=mask,use_cache=False)
            return observer.take()

    def test_repeated_real_forward_all_stages_equal(self):
        a,b=self.capture(),self.capture()
        verdict=read_layers(a,b)
        self.assertIsNone(verdict["earliest_observed_numeric_difference"])
        self.assertEqual(verdict["layers"][1]["routes"]["same_set_rows"],7)

    def test_rms_intervention_localizes_to_image_row(self):
        a,b=self.capture(),self.capture("rms")
        first=read_layers(a,b)["earliest_observed_numeric_difference"]
        self.assertEqual(first,dict(layer=1,sites=["rms"],first_token_by_site={"rms":3}))

    def test_mask_changes_context_with_equal_actual_rotary_inputs(self):
        a,b=self.capture(),self.capture("mask")
        self.assertEqual(read_layers(a,b)["earliest_observed_numeric_difference"]["sites"],["context"])
        bias=a["layers"][1]["attention"]["mask"]
        x=attention_replay(a,bias,"same QKV")
        self.assertTrue(x["hf_support_equals_registered_support"])
        self.assertLess(x["cases"]["actual_hf_bias"]["image_max_abs"],x["cases"]["causal"]["image_max_abs"])
        self.assertFalse(attention_replay(b,b["layers"][1]["attention"]["mask"],"causal")["hf_support_equals_registered_support"])

    def test_expert_intervention_and_permutation(self):
        a,b=self.capture(),self.capture("expert")
        self.assertEqual(read_layers(a,b)["earliest_observed_numeric_difference"]["sites"],["expert_output"])
        x=a["layers"][1]["sites"]
        y={name: {"full":x[name]["full"].flip([-1])} for name in ("route_ids","route_weights")}
        d=route_differences(x,y)
        self.assertEqual(d["ordered_id_rows_differ"],7)
        self.assertEqual(d["expert_set_rows_differ"],0)
        self.assertEqual(d["max_abs_weight_by_expert_on_same_sets"],0.)

    def test_native_kernel_arguments_and_optional_routes(self):
        import sys
        from types import SimpleNamespace
        from layer_probe import Trace
        n=len(self.ids)
        attn=SimpleNamespace(scaling=1.,head_dim=4,num_heads=2,num_kv_heads=1,is_sliding=True)
        meta=SimpleNamespace(query_start_loc=torch.tensor([0,n]),seq_lens=torch.tensor([n]),
                             mm_prefix_range={0:[(2,4)]},mm_prefix_range_tensor=None,causal=True)
        ctx=SimpleNamespace(get_forward_context=lambda:SimpleNamespace(attn_metadata={"site":meta}))
        impl=SimpleNamespace(scale=1.,sliding_window=(11,0))
        mod=SimpleNamespace(layer_name="site",impl=impl)
        with ExitStack() as stack:
            h=Hooks([],"native",stack)
            h.trace=Trace(self.ids,1)
            h.native_config=SimpleNamespace(sliding_window=12)
            q,k,v=(torch.randn(n,w) for w in (8,4,4))
            with patch.dict(sys.modules,{"vllm.forward_context":ctx}):
                h.native_attention(1,attn,mod,(q,k,v))
            record=h.trace.layers[1]
            self.assertEqual(record["attention"]["settings"]["metadata"]["mm_prefix_range"],{"0":[[2,4]]})
            self.assertEqual(record["attention"]["settings"]["impl_window"],[11,0])
            self.assertTrue(torch.equal(record["sites"]["attn_q"]["full"],q))
            fused=SimpleNamespace(__name__="fixture",flashinfer_cutlass_fused_moe=lambda **kw:kw["input"])
            h.install_cutlass(fused)
            h.in_expert=1
            arg=dict(token_selected_experts=torch.tensor([[1,3]]).expand(n,2),
                     token_final_scales=torch.ones(n,2),input=torch.ones(n,4,dtype=torch.uint8),
                     input_sf=torch.arange(n),quant_scales=[torch.ones(3)])
            self.assertIs(fused.flashinfer_cutlass_fused_moe(**arg),arg["input"])
            self.assertEqual(record["experts"]["actual_input_sf"].tolist(),list(range(n)))
            self.assertEqual(record["sites"]["route_ids"]["full"].shape,(n,2))

    def test_missing_site_and_wrong_member_refused(self):
        a=self.capture()
        b=deepcopy(a)
        del b["layers"][1]["sites"]["raw_k"]
        with self.assertRaises(ValueError): read_layers(a,b)
        b=deepcopy(a)
        b["ids"][0]=5
        with self.assertRaises(ValueError): read_layers(a,b)


if __name__=="__main__":
    unittest.main()
