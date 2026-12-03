"""Single-rank, eager vLLM 0.32 research hooks for the pinned Gemma 4 multimodal model."""
from contextlib import ExitStack
import hashlib
import io

import torch

from pilot_inputs import IMAGE, require


def cpu(x):
    return x.detach().to("cpu").contiguous().clone()


def tensor_sha(x):
    return hashlib.sha256(x.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def same(a,b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def one_tensor(x):
    if isinstance(x, (list,tuple)):
        require(len(x) == 1, "expected a single image")
        x = x[0]
    require(isinstance(x,torch.Tensor), "missing tensor")
    return x


class PilotWorker:
    def gemma_pilot(self, action, data):
        if action == "attach":
            require(not hasattr(self,"_pilot_capture"), "capture already installed")
            runner = self.model_runner
            require(not getattr(self,"use_v2_model_runner",False), "this worker requires the v0.32 V1 input batch")
            model = runner.get_model()
            from vllm.model_executor.models.gemma4_mm import Gemma4ForConditionalGeneration
            require(isinstance(model,Gemma4ForConditionalGeneration), "wrong vLLM model class")
            observer = PilotObserver(runner, model)
            self._pilot_capture = observer
            return {**observer.identity,"gpu":torch.cuda.get_device_name(),"torch":str(torch.__version__),
                    "device_capability":list(torch.cuda.get_device_capability())}
        probe = self._pilot_capture
        if action == "arm":
            require(probe.active is None, "capture already armed")
            probe.active = {"nonce":data["nonce"], "kind":data["kind"], "fields":{}}
            return True
        if action == "take":
            state, probe.active = probe.active, None
            require(state is not None, "unarmed capture")
            payload = io.BytesIO()
            torch.save(state, payload)
            return payload.getvalue()
        if action == "detach":
            probe.close()
            del self._pilot_capture
            return True
        raise ValueError("unknown pilot action")


class PilotObserver:
    def __init__(self, runner, model):
        self.active = None
        self.stack = ExitStack()
        self.runner, self.model = runner, model
        inner = model.language_model.model
        global_sites = [n for n,layer in enumerate(inner.layers,1) if not layer.self_attn.is_sliding]
        require(global_sites == [6,12,18,24,30], "unexpected global attention layout")
        # Verify the executing packed experts, in addition to checking the files on disk.
        names = {name:type(module.quant_method).__name__ for name,module in inner.named_modules()
                 if getattr(module,"quant_method",None) is not None
                 and "nvfp4" in type(module.quant_method).__name__.lower()}
        require(any("expert" in k for k in names), "no executing NVFP4 expert method")
        self.identity = {"model_class":type(model).__name__, "global_sites":global_sites,
                         "packed_methods":names}
        def install_method(obj, name, wrap):
            old = getattr(obj,name)
            was_instance_method = name in vars(obj)
            setattr(obj,name,wrap(old))
            if was_instance_method:
                self.stack.callback(setattr,obj,name,old)
            else:
                self.stack.callback(delattr,obj,name)
        try:
            install_method(model, "embed_multimodal", self.wrap_encoder)
            install_method(model, "embed_input_ids", self.wrap_embeddings)
            install_method(model, "compute_logits", self.wrap_logits)
            self.stack.callback(model.register_forward_hook(self.forward,with_kwargs=True).remove)
            self.stack.callback(model.language_model.logits_processor.register_forward_hook(self.logits).remove)
            for depth in (24,30):
                self.stack.callback(inner.layers[depth-1].register_forward_hook(self.layer(depth),with_kwargs=True).remove)
            for depth in global_sites:
                attn = inner.layers[depth-1].self_attn
                require(not attn.is_kv_shared_layer, "unexpected cross-layer KV sharing")
                self.stack.callback(attn.qkv_proj.register_forward_hook(self.kv(depth,attn)).remove)
        except BaseException:
            self.close()
            raise

    def close(self):
        self.stack.close()
        self.active = None

    def record(self,key,value):
        fields = self.active["fields"]
        require(key not in fields, f"repeated active observation: {key}")
        fields[key] = value

    def wrap_encoder(self,before):
        def invoke(**kwargs):
            result = before(**kwargs)
            if self.active is not None:
                pixels = one_tensor(kwargs["pixel_values"])
                patches = one_tensor(kwargs["pixel_position_ids"])
                # vLLM can batch uniform images or pass one unbatched image tensor in a list.
                pixels, patches = pixels.reshape(-1,pixels.shape[-1]), patches.reshape(-1,2)
                self.record("pixels",{"sha256":tensor_sha(pixels), "dtype":str(pixels.dtype),
                                      "shape":list(pixels.shape)})
                self.record("patch_positions",cpu(patches))
                self.record("encoded_image",cpu(one_tensor(result)))
            return result
        return invoke

    def wrap_embeddings(self,before):
        def invoke(input_ids,*args,**kwargs):
            out = before(input_ids,*args,**kwargs)
            if self.active is not None:
                ids = cpu(input_ids)
                self.record("embed_ids",ids)
                mm = kwargs.get("is_multimodal")
                mask = ids == IMAGE
                if mm is not None:
                    require(torch.equal(cpu(mm).reshape(-1),mask), "worker MM mask differs from soft rows")
                if mask.any():
                    actual = cpu(out)[mask]
                    encoded = self.active["fields"]["encoded_image"]
                    require(same(actual,encoded.to(actual.dtype)), "encoded image did not reach token embedding")
                self.record("embeddings_sha256",tensor_sha(out))
            return out
        return invoke

    def layer(self,depth):
        def observe(module,args,kwargs,out):
            if self.active is None:
                return
            positions = kwargs["positions"] if "positions" in kwargs else args[0]
            h,residual = out
            require(residual is None and h.ndim == 2 and h.dtype == torch.bfloat16,"unexpected decoder block")
            self.record(f"positions_{depth}",cpu(positions))
            self.record(f"layer_{depth}",cpu(h if self.active["kind"] == "right" else h[-1:]))
        return observe

    def kv(self,depth,attn):
        def observe(module,args,out):
            if self.active is None or self.active["kind"] != "right":
                return
            z,_ = out
            _,k,v = z.split([attn.q_size,attn.kv_size,attn.kv_size],dim=-1)
            require(same(k,v), f"actual raw shared K/V differ at L{depth}")
            self.record(f"raw_kv_{depth}",cpu(k))
        return observe

    def forward(self,module,args,kwargs,out):
        if self.active is None:
            return
        runner = self.runner
        uids = list(runner.input_batch.req_ids)
        require(len(uids) == 1,"nonexclusive physical batch")
        uid = uids[0]
        req = runner.requests[uid]
        require(req.sampling_params.extra_args.get("gemma_pilot") == self.active["nonce"],
                "different physical request")
        ids = self.active["fields"]["embed_ids"]
        n = len(ids)
        bounds = list(map(int,runner.query_start_loc.np[:2]))
        computed = int(runner.input_batch.num_computed_tokens_cpu[0])
        require(bounds == [0,n] and computed == 0 and list(req.prompt_token_ids) == ids.tolist(),
                "partial, reused or mismatched prefill")
        pos = kwargs["positions"] if "positions" in kwargs else args[1]
        require(torch.equal(cpu(pos).reshape(-1),torch.arange(n)) and out.shape[0] == n,"padded prefill")
        emb = kwargs["inputs_embeds"]
        require(emb is not None and tensor_sha(emb) == self.active["fields"]["embeddings_sha256"],
                "observed embeddings differ from actual model input")
        self.record("position_ids",cpu(pos).reshape(-1))
        self.record("batch",{"uid":uid,"bounds":bounds,"computed":computed})
        self.record("sampled_hidden",cpu(out[-1:]))

    def logits(self,module,args,out):
        if self.active is not None:
            # Before the multimodal model applies its optional token suppression in-place.
            self.record("native_logits",cpu(out))

    def wrap_logits(self,before):
        def invoke(hidden_states):
            if self.active is not None:
                require(same(cpu(hidden_states),self.active["fields"]["sampled_hidden"]),
                        "logits did not consume the final prompt row")
            final = before(hidden_states)
            if self.active is not None:
                self.record("sampler_argmax",int(final[0].argmax()))
            return final
        return invoke
