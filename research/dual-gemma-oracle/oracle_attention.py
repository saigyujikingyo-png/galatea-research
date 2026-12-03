"""Read the real B merge-fp32 intermediates on the last query of selected forwards."""
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
import channels
from pilot_inputs import require

LAYERS = (6,12,18,24,30)
STEPS = (1,50,100,200,300)


def measure_site(site, ordinary, layer_no, emit, *args, **kwargs):
    # ReadOnlySlots supplies this exact signature positionally on the registered B route.
    layer, rope, actual, stock, raw, positions, allowed, method, existing, cap = args
    require(not kwargs and method=="merge-fp32" and existing is None and allowed[0,-1].any().item(),
            "expected the registered visible merge-fp32 prefill")
    last = actual["hidden_states"].shape[1]-1
    evidence = {}
    original_partition = channels.partition
    def partition(*values):
        result = original_partition(*values)
        require("external" not in evidence, "unexpected extra external partition")
        evidence["external"] = result[0][0,:,last].detach().to("cpu",torch.float64)
        return result

    class Trace:
        def update(self, values):
            require("self" not in evidence,"duplicate native trace")
            evidence["self"]=values["self_head"][0,:,last].to("cpu",torch.float64)
            evidence["p"]=values["memory_fraction"][0,:,last,0].to("cpu",torch.float64)
            evidence["delta"]=values["head_delta"][0,:,last].to("cpu",torch.float64)

    with patch.object(channels,"partition",partition):
        output = ordinary(layer,rope,actual,stock,raw,positions,allowed,method,Trace(),cap)
    external, own, fraction = (evidence[k] for k in ("external","self","p"))
    difference = external-own
    require(torch.isfinite(external).all().item() and torch.isfinite(own).all().item()
            and torch.isfinite(fraction).all().item() and torch.all((fraction>=0)&(fraction<=1)).item(),
            "invalid actual head entries")
    # The merge uses this exact FP32 multiplication; verify the tapped H_e and H_s participate.
    calculated=fraction.float()[:,None]*(external.float()-own.float())
    require(torch.equal(calculated,evidence["delta"].float()),"captured head states do not reproduce actual merge delta")
    with torch.no_grad():
        native_gate=site.gate.tanh()
        if cap!=1.0:
            native_gate=native_gate*cap
        g=native_gate.float().item()
        own_norm=own.norm(dim=-1)
        delta_norm=difference.norm(dim=-1)
        ratios=[(num/den).item() if den.item()>0 else None for num,den in zip(delta_norm,own_norm,strict=True)]
        whole=own.norm().item()
    emit({"layer":layer_no,"last_query_position":last,"heads":len(fraction),"cap":float(cap),
          "parameter_gate_bf16":site.gate.detach().float().item(),"effective_gate":g,
          "p_external_by_head":fraction.tolist(),"effective_gate_times_p_by_head":(g*fraction).tolist(),
          "external_minus_self_over_self_by_head":ratios,
          "external_minus_self_over_self":difference.norm().item()/whole if whole else None,
          "zero_self_head_denominators":sum(v is None for v in ratios)})
    return output


@contextmanager
def measure_forward(adapter, emit):
    require(tuple(int(key)+1 for key in adapter.sites)==LAYERS,"expected the five actual global sites")
    observed=[]
    with ExitStack() as stack:
        for key,site in adapter.sites.items():
            k=int(key)+1
            ordinary=site.forward
            require(getattr(ordinary,"__func__",None) is channels.MemorySite.forward,
                    "another implementation owns this memory site")
            def record(*args,_site=site,_old=ordinary,_k=k,**kwargs):
                def row(data):
                    observed.append(_k)
                    emit(data)
                return measure_site(_site,_old,_k,row,*args,**kwargs)
            stack.enter_context(patch.object(site,"forward",record))
        yield
    require(tuple(observed)==LAYERS,"failed to read all five original sites in order")
