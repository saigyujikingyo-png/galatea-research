"""Read actual Gemma4 module arguments at the vLLM and Transformers forward entry points."""
import hashlib
import inspect
import io
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch

from layer_probe import Trace
from pilot_inputs import IMAGE, require
from pilot_worker import cpu, one_tensor, same, tensor_sha


def classname(x):
    return type(x).__module__ + "." + type(x).__qualname__


def source_id(module):
    return hashlib.sha256(Path(inspect.getsourcefile(module)).read_bytes()).hexdigest()


def metadata_value(v):
    if isinstance(v, torch.Tensor):
        return {"shape": list(v.shape), "dtype": str(v.dtype), "value": cpu(v).tolist()}
    if isinstance(v, dict):
        return {str(k): metadata_value(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):
        return [metadata_value(x) for x in v]
    if v is None or isinstance(v,(int,float,bool,str)):
        return v
    return {"unread_type":classname(v)}


class Hooks:
    """Only one exclusive unpadded prefill is armed. All model hooks return None."""
    def __init__(self, layers, backend, stack):
        self.layers, self.backend, self.stack = list(layers), backend, stack
        self.trace = None
        self.in_expert = None
        for d, layer in enumerate(self.layers, 1):
            self.install_layer(d, layer)

    def start(self, ids):
        require(self.trace is None, "already armed")
        self.trace = Trace(ids,len(self.layers))

    def take(self):
        t, self.trace = self.trace, None
        self.in_expert = None
        return t.finish()

    def value(self, d, name, x, *, attention_heads=False):
        if self.trace is None:
            return
        if self.backend == "hf" and attention_heads:
            require(x.ndim == 4 and x.shape[0] == 1, "invalid HF attention batch")
            x = x[0].transpose(0,1)
        elif self.backend == "hf" and x.ndim >= 3 and x.shape[0] == 1 and x.shape[1] == len(self.trace.ids):
            x = x[0]
        self.trace.put(d,name,x)

    def pre(self, mod, fn):
        self.stack.callback(mod.register_forward_pre_hook(fn).remove)

    def post(self, mod, fn):
        self.stack.callback(mod.register_forward_hook(fn).remove)

    def install_layer(self, d, layer):
        attn = layer.self_attn
        require(not getattr(attn,"is_kv_shared_layer",False), "shared KV outside the registered model")
        def pin(mod, name):
            self.pre(mod, lambda _, args: self.value(d,name,args[0]))
        def pout(mod, name):
            self.post(mod, lambda _, args, out: self.value(d,name,out[0] if isinstance(out,tuple) else out))
        pin(layer.input_layernorm,"input")
        pout(layer.input_layernorm,"rms")
        for k in "qkv":
            norm = getattr(attn,k+"_norm")
            pin(norm,"raw_"+k)
            pout(norm,"norm_"+k)
        pin(attn.o_proj,"context")
        pin(layer.post_attention_layernorm,"attn_projected")
        pout(layer.post_attention_layernorm,"post_attn_norm")
        pin(layer.pre_feedforward_layernorm,"ff_residual")
        pout(layer.pre_feedforward_layernorm,"dense_input")
        pout(layer.mlp,"dense_output")
        pout(layer.post_feedforward_layernorm_1,"dense_norm")
        pout(layer.pre_feedforward_layernorm_2,"expert_input")
        pout(layer.router.norm,"router_norm")
        pin(layer.router.proj,"router_project_in")
        pout(layer.router.proj,"router_logits")
        pin(layer.post_feedforward_layernorm_2,"expert_output")
        pout(layer.post_feedforward_layernorm_2,"expert_norm")
        pin(layer.post_feedforward_layernorm,"ff_sum")
        pout(layer.post_feedforward_layernorm,"ff_norm")
        pout(layer,"output")
        if self.backend == "hf":
            def at_experts(_, args):
                if self.trace is not None:
                    self.value(d,"route_ids",args[1])
                    self.value(d,"route_weights",args[2])
                    self.trace.layers[d]["experts"]["route_source"] = classname(layer.experts)+".forward"
            self.pre(layer.experts,at_experts)
        else:
            self.pre(attn.attn, lambda mod,args: self.native_attention(d,attn,mod,args))
            def enter(_,args):
                if self.trace is not None:
                    require(self.in_expert is None, "overlapping MoE invocation")
                    self.in_expert = d
                    routed = layer.experts.routed_experts
                    self.trace.layers[d]["experts"]["quant_method"] = classname(routed.quant_method)
            def leave(_,args,out):
                if self.trace is not None:
                    self.in_expert = None
            self.pre(layer.experts,enter)
            self.post(layer.experts,leave)

    def native_attention(self, d, attn, mod, args):
        if self.trace is None:
            return
        from vllm.forward_context import get_forward_context
        for k,x in zip("qkv",args[:3],strict=True):
            self.value(d,"attn_"+k,x)
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata,list):
            require(len(metadata) == 1, "expected one attention microbatch")
            metadata = metadata[0]
        m = metadata[mod.layer_name]
        fields = ("causal","query_start_loc","seq_lens","num_actual_tokens","max_query_len","max_seq_len",
                  "mm_prefix_range","mm_prefix_range_tensor","mm_prefix_query_range_tensor",
                  "sliding_window_left","window_left","use_cascade")
        require(any(hasattr(m,k) for k in ("query_start_loc","seq_lens","num_actual_tokens","max_query_len")),
                "no active native attention metadata")
        impl = mod.impl
        # Keep both module and selected implementation arguments. Some backends store
        # their window as an inclusive left/right tuple (-1,-1 means unbounded).
        settings = {"scale": float(attn.scaling), "head_dim": attn.head_dim, "num_heads":attn.num_heads,
                    "num_kv_heads":attn.num_kv_heads,
                    "sliding_window_tokens": self.native_config.sliding_window if attn.is_sliding else None,
                    "module_window": metadata_value(getattr(mod,"sliding_window",None)),
                    "impl":classname(impl), "impl_window":metadata_value(getattr(impl,"sliding_window",None)),
                    "impl_scale":metadata_value(getattr(impl,"scale",None)),
                    "logit_softcap":metadata_value(getattr(impl,"logits_soft_cap",None)),
                    "metadata_class": classname(m), "layer_name":mod.layer_name,
                    "metadata":{k:metadata_value(getattr(m,k)) for k in fields if hasattr(m,k)}}
        self.trace.layers[d]["attention"] = {"settings":settings}

    def install_hf_attention(self, module):
        old = module.eager_attention_forward
        by_attn = {layer.self_attn:i for i,layer in enumerate(self.layers,1)}
        def invoke(mod, q, k, v, mask, *args, **kwargs):
            if mod in by_attn and self.trace is not None:
                d = by_attn[mod]
                for name,x in zip("qkv",(q,k,v),strict=True):
                    self.value(d,"attn_"+name,x,attention_heads=True)
                require(not args and mask is not None and mask.shape == (1,1,len(self.trace.ids),len(self.trace.ids))
                        and mask.is_floating_point(), "expected explicit additive bias on this unpadded eager prefill")
                settings = {"impl":old.__module__+"."+old.__name__, "scale":float(kwargs["scaling"]),
                            "head_dim":mod.head_dim, "num_heads":q.shape[1], "num_kv_heads":k.shape[1],
                            "sliding_window_tokens":kwargs["sliding_window"], "logit_softcap":kwargs.get("softcap"),
                            "dropout":kwargs["dropout"],"attention_mode":mod.config._attn_implementation,
                            "mask_shape":list(mask.shape), "mask_dtype":str(mask.dtype), "mask_sha256":tensor_sha(mask)}
                target = self.trace.layers[d]["attention"] = {"settings":settings}
                if d == 1:
                    target["mask"] = cpu(mask[0,0])
            return old(mod,q,k,v,mask,*args,**kwargs)
        self.stack.enter_context(patch.object(module,"eager_attention_forward",invoke))

    def install_cutlass(self, module):
        # This callsite passes the selected ten/few expert IDs and weights to FlashInfer.
        # If another path is used its IDs are left unobserved; router logits are still captured.
        old = module.flashinfer_cutlass_fused_moe
        def call(*args, **kw):
            if self.trace is not None and self.in_expert is not None:
                d = self.in_expert
                self.value(d,"route_ids",kw["token_selected_experts"])
                self.value(d,"route_weights",kw["token_final_scales"])
                def describe(x, read=False):
                    if not isinstance(x,torch.Tensor):
                        return None
                    row={"shape":list(x.shape),"dtype":str(x.dtype)}
                    if read or x.numel()<=128:
                        row["bytes_sha256"]=tensor_sha(x)
                    if x.numel()<=128:
                        row["values"]=x.detach().cpu().float().flatten().tolist()
                    return row
                self.trace.layers[d]["experts"].update(route_source=module.__name__+".flashinfer_cutlass_fused_moe",
                    kernel_input=describe(kw["input"],True), input_sf=describe(kw.get("input_sf"),True),
                    quant_scales=[describe(x) for x in (kw.get("quant_scales") or [])],
                    tp_size=kw.get("tp_size"),ep_size=kw.get("ep_size"))
                if d==1:
                    for k in ("input","input_sf"):
                        if isinstance(kw.get(k),torch.Tensor):
                            self.trace.layers[d]["experts"]["actual_"+k]=cpu(kw[k])
            return old(*args,**kw)
        self.stack.enter_context(patch.object(module,"flashinfer_cutlass_fused_moe",call))


class LayerWorker:
    """vLLM 0.32 V1 worker extension; normal sampling executes in AsyncLLM.generate."""
    def gemma_layers(self, action, data):
        if action == "attach":
            import transformers
            import vllm
            from vllm.model_executor.layers.fused_moe.experts import flashinfer_cutlass_moe
            from vllm.model_executor.models import gemma4, gemma4_mm
            from transformers.models.gemma4 import modeling_gemma4
            require(not hasattr(self,"_gemma_layer_stack") and not self.use_v2_model_runner, "requires fresh V1 worker")
            model = self.model_runner.get_model()
            require(isinstance(model,gemma4_mm.Gemma4ForConditionalGeneration), "unexpected native model")
            src = {m.__name__:source_id(m) for m in (gemma4,gemma4_mm,flashinfer_cutlass_moe,modeling_gemma4)}
            expected = ("e3922b9373db89b1aec00b06f4128448056f324e36c9ce7b81927bda04da3a33",
                        "21f216a93c2386ee37b983d5da788c685e8465d9c18356c48c3bda912087bdd4",
                        "82e1784f277df2d4e079b61c3af68fa11375e0f71f6cd9a7a95111c885e75963",
                        "edc123ab83fbb25548ec65536eaecee998c088653adf683be3ef69d62e2bfea9")
            require(tuple(src.values()) == expected and transformers.__version__=="5.19.0"
                    and vllm.__version__.split("+")[0]=="0.32.0","different native software")
            with ExitStack() as setup:
                inner = model.language_model.model
                require(len(inner.layers)==30,"wrong native layer count")
                hooks = Hooks(inner.layers[:6],"native",setup)
                hooks.native_config = model.config.text_config
                hooks.install_cutlass(flashinfer_cutlass_moe)
                original = model.embed_multimodal
                def encode(**kwargs):
                    result = original(**kwargs)
                    if hooks.trace is not None:
                        require("encoded_image" not in self._gemma_layer_fields,"duplicate image")
                        fields=self._gemma_layer_fields
                        fields["encoded_image"] = cpu(one_tensor(result))
                        pixels = one_tensor(kwargs["pixel_values"])
                        pixels = pixels.reshape(-1,pixels.shape[-1])
                        fields["pixels"] = {"shape":list(pixels.shape),"dtype":str(pixels.dtype),"sha256":tensor_sha(pixels)}
                        fields["patch_positions"] = cpu(one_tensor(kwargs["pixel_position_ids"]).reshape(-1,2))
                    return result
                setup.enter_context(patch.object(model,"embed_multimodal",encode))
                before_logits=model.compute_logits
                def sampled(*args,**kwargs):
                    result=before_logits(*args,**kwargs)
                    if hooks.trace is not None:
                        self._gemma_layer_fields["sampler_argmax"]=int(result[0].argmax())
                    return result
                setup.enter_context(patch.object(model,"compute_logits",sampled))
                setup.callback(model.register_forward_hook(self._gemma_observe_forward,with_kwargs=True).remove)
                def logits(_,args,out):
                    if hooks.trace is not None:
                        fields = self._gemma_layer_fields
                        require("logits" not in fields,"repeated logits")
                        fields["logits"] = cpu(out)
                setup.callback(model.language_model.logits_processor.register_forward_hook(logits).remove)
                self._gemma_layer_hooks, self._gemma_layer_stack = hooks, setup.pop_all()
            return {"sources":src,"vllm":vllm.__version__,"transformers":transformers.__version__,
                    "gpu":torch.cuda.get_device_name(),"torch":str(torch.__version__)}
        hooks = self._gemma_layer_hooks
        if action == "arm":
            require(hooks.trace is None and data["external_uid"].endswith(data["nonce"]),"invalid arm")
            self._gemma_layer_fields = dict(nonce=data["nonce"],external_uid=data["external_uid"])
            hooks.start(data["ids"])
            return True
        if action == "take":
            fields = self._gemma_layer_fields
            fields["trace"] = hooks.take()
            require("physical_uid" in fields and fields["logits"].shape==(1,262144),"incomplete physical call")
            buf = io.BytesIO()
            torch.save(fields,buf)
            del self._gemma_layer_fields
            return buf.getvalue()
        if action == "detach":
            self._gemma_layer_stack.close()
            del self._gemma_layer_stack,self._gemma_layer_hooks
            return True
        raise ValueError("unknown layer operation")

    def _gemma_observe_forward(self, model, args, kw, result):
        hooks, runner = self._gemma_layer_hooks,self.model_runner
        if hooks.trace is None:
            return
        ids,fields = hooks.trace.ids,self._gemma_layer_fields
        uids = list(runner.input_batch.req_ids)
        require(len(uids)==1 and "physical_uid" not in fields,"nonexclusive or repeated native forward")
        uid = uids[0]
        req = runner.requests[uid]
        external = fields["external_uid"]
        import re
        require(uid==external or re.fullmatch(re.escape(external)+r"-[0-9a-f]{8}",uid), "different physical request")
        bounds = list(map(int,runner.query_start_loc.np[:2]))
        pos = kw["positions"] if "positions" in kw else args[1]
        require(int(runner.input_batch.num_computed_tokens_cpu[0])==0 and bounds==[0,len(ids)]
                and list(req.prompt_token_ids)==ids and cpu(pos).reshape(-1).tolist()==list(range(len(ids)))
                and result.shape[0]==len(ids),"partial, padded or mismatched prefill")
        actual = hooks.trace.layers[1]["sites"]["input"]["full"]
        img = torch.tensor(ids)==IMAGE
        encoded = fields.get("encoded_image")
        require((encoded is not None)==bool(img.any()) and (encoded is None or same(actual[img],encoded)),
                "vision boundary differs from first language input")
        fields.update(physical_uid=uid,bounds=bounds,computed=0,positions=cpu(pos).reshape(-1))
