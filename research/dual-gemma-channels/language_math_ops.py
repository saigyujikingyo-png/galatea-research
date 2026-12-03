"""Registered GB10 CUDA arithmetic, without constructing a second engine or model."""
from pathlib import Path

import torch

from pilot_inputs import file_sha, require
from pilot_worker import tensor_sha


WHEEL_FILES = {
    "model_executor/models/gemma4.py":"e3922b9373db89b1aec00b06f4128448056f324e36c9ce7b81927bda04da3a33",
    "_custom_ops.py":"36428c27bad9bf5ffe5debf9e34bccbc888adb68ad3eb972f6c9ff080e7f683e",
    "model_executor/layers/fused_moe/router/gate_linear.py":"41adaba8228b0efc9b99c4851cac30c9785380192091f2a793d7eea4f467ca63",
    "model_executor/layers/rotary_embedding/__init__.py":"b0487bc2998033fe5e8007759329728342c8827b1f2d6e55e750abe826513c74",
    "model_executor/layers/rotary_embedding/base.py":"c81804498f08f072356a26b41967f211475df2694dabf5da9f488c074d1fdef5",
    "model_executor/layers/rotary_embedding/gemma4_rope.py":"b181e6e49d76feb3c82cf5486deb869322a35062b7e0e96d6785e64b451ffd31",
}


def verify_wheel():
    import vllm
    root = Path(vllm.__file__).resolve().parent
    require(vllm.__version__.split("+")[0] == "0.32.0" and
            all(file_sha(root/p) == expected for p, expected in WHEEL_FILES.items()),
            "different native release or arithmetic source")
    return root


class CudaRotation:
    def __init__(self, width, fraction, base, max_position, device, op):
        self.width = width
        self.angles = int(width*fraction)//2
        self.base = base
        self.limit = max_position
        self.device = device
        self.op = op
        self.cos_sin_cache = torch.empty(0,width,device=device,dtype=torch.bfloat16)

    def prepare(self, positions):
        # The source cache is row-separable. Build only the prefix used by this prefill.
        last = int(positions.max()) + 1
        require(int(positions.min()) >= 0 and last <= self.limit, "positions outside model geometry")
        if last <= self.cos_sin_cache.shape[0]:
            return
        arange = torch.arange(0,2*self.angles,2,device=self.device,dtype=torch.float32)
        freq = 1.0 / (self.base ** (arange/self.width))
        if self.angles < self.width//2:
            zeros = freq.new_zeros(self.width//2 - self.angles)
            freq = torch.cat((freq,zeros))
        t = torch.arange(last, device=self.device, dtype=torch.float32)
        phase = torch.einsum("i,j->ij",t,freq)
        self.cos_sin_cache = torch.cat((phase.cos(),phase.sin()), -1).bfloat16()

    def __call__(self, positions, q, k):
        self.op(positions,q,k,self.width,self.cos_sin_cache,True)
        return q,k


def create_tables(inner, op):
    cfg = inner.config
    dev = next(inner.parameters()).device
    result = {}
    for key, width, fraction, base in (("sliding_attention",256,1.,10000.),("full_attention",512,.25,1e6)):
        declared = cfg.rope_parameters[key]
        att = next(layer.self_attn for layer in inner.layers if layer.self_attn.layer_type == key)
        require(att.head_dim == width and declared["rope_theta"] == base and
                declared.get("partial_rotary_factor",1.) == fraction and
                declared["rope_type"] == ("default" if fraction == 1.0 else "proportional"),
                "different declared rotary geometry")
        result[key] = CudaRotation(width,fraction,base,cfg.max_position_embeddings,dev,op)
    return result


class CudaArithmetic:
    def __init__(self):
        verify_wheel()
        from vllm import _custom_ops
        from vllm.model_executor.models.gemma4 import gemma4_fused_routing_kernel_triton
        self.rope = _custom_ops.rotary_embedding
        self.route = gemma4_fused_routing_kernel_triton
        self._tables = None
        self._gate_depths = set()

    def rotations(self, inner):
        if self._tables is None:
            self._tables = create_tables(inner,self.rope)
        return self._tables

    def projection(self, router):
        w = router.proj.weight
        require(w.dtype == torch.bfloat16 and w.shape == (128,2816) and router.proj.bias is None and w.is_cuda,
                "wrong unquantized router operands")
        self._gate_depths.add(id(router))
        def apply(x, weight):
            require(x.ndim == 2 and x.dtype == weight.dtype and weight is w, "wrong router input")
            # Tier 1 needs family 90/100 and at most 16 rows; tiers 2 and 3 need FP32 weights.
            if x.shape[0] <= 16 and torch.cuda.get_device_capability(x.device)[0] in (9,10):
                raise ValueError("short-batch Hopper/SM100 native gate dispatch is a different configuration")
            return torch.mm(x, weight.T, out_dtype=torch.float32)
        return apply

    def identities(self):
        return {"sources":WHEEL_FILES,"gate_instances":len(self._gate_depths),
                "gate":"GateLinear tier 5, torch.mm BF16 x BF16 with FP32 output",
                "route":self.route.__module__+"."+self.route.__name__,
                "rope_op":self.rope.__module__+"."+self.rope.__name__,
                "rotary":{k:{"width":op.width,"angles":op.angles,"base":op.base,
                             "dtype":str(op.cos_sin_cache.dtype),"shape":list(op.cos_sin_cache.shape),
                             "rows_0_to_348_sha256":tensor_sha(op.cos_sin_cache[:349])}
                          for k,op in (self._tables or {}).items()}}


if __name__ == "__main__":
    verify_wheel()
    from vllm import _custom_ops
    from vllm.model_executor.models.gemma4 import gemma4_fused_routing_kernel_triton
    print(_custom_ops.rotary_embedding.__name__,gemma4_fused_routing_kernel_triton.__name__)
