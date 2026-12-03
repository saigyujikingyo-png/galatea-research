"""CPU acceptance for attention replacement, native-vocabulary gating and public input expectations."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from controls import c0_row, two_event_public, VOCAB
from native_attention import DEPTHS, GLOBAL, EventKV, from_raw_global, install_prefill, suffix_attention
from pilot02 import approved_mappings, classify, encoded


def dense(q,k,v,qpos,kpos,window,scale=1,cap=None):
    # Independent oracle: one concatenated softmax; materialize repeated KV heads as stock GQA would.
    rep=q.shape[1]//k.shape[1]
    k=k.repeat_interleave(rep,dim=1).float()
    v=v.repeat_interleave(rep,dim=1).float()
    a=torch.einsum("thd,shd->hts",q.float(),k)*scale
    if cap: a=cap*torch.tanh(a/cap)
    mask=kpos[None,:]<=qpos[:,None]
    if window: mask &= kpos[None,:]>qpos[:,None]-window
    a=a.masked_fill(~mask,float("-inf")).softmax(-1)
    return torch.einsum("hts,shd->thd",a,v).to(q.dtype)


def reject(func):
    try:
        func()
    except (ValueError,KeyError): return
    raise AssertionError("invalid evidence accepted")


def verify():
    torch.manual_seed(120101)
    rows=0
    largest={"torch.float32":0.,"torch.bfloat16":0.}
    n,start,end=17,3,11
    pos=torch.arange(n)
    for dtype in (torch.float32,torch.bfloat16):
        for heads,kvh in ((4,1),(6,2),(8,4)):
            q=torch.randn(n,heads,8).to(dtype)
            k,v=(torch.randn(n,kvh,8).to(dtype) for _ in range(2))
            joint=EventKV(k,v,pos)
            for window in (None,1,4):
                for kept in (pos[start:end],pos[start:end:3],pos[:0]):
                    for cap in (None,2.5):
                        ext=EventKV(k[kept],v[kept],kept)
                        got=suffix_attention(q,joint,ext,start,end,window=window,scale=0.75,cap=cap)
                        use=torch.cat((pos[:start],kept,pos[end:]))
                        want=dense(q[end:],k[use],v[use],pos[end:],use,window,0.75,cap)
                        if dtype==torch.float32:
                            torch.testing.assert_close(got,want,rtol=2e-5,atol=2e-5)
                        else:
                            assert torch.all((got==want) | (torch.nextafter(want,got)==got))
                        largest[str(dtype)]=max(largest[str(dtype)],float((got.float()-want.float()).abs().max()))
                        rows+=1
    reject(lambda: suffix_attention(q,joint,EventKV(k[:2],v[:2],torch.tensor([3,3])),
                                    start,end,window=None,scale=1))
    reject(lambda: suffix_attention(q,joint,EventKV(k[:2],v[:2],torch.tensor([2,3])),
                                    start,end,window=None,scale=1))
    # Deliberately duplicating the event changes the denominator in a direct single-softmax reference.
    q=torch.ones(5,2,2)
    k=torch.ones(5,1,2)
    v=torch.zeros_like(k)
    v[1:3]=1
    mk=torch.tensor([0,1,2,3,4,1,2])
    good=dense(q[3:],k,v,torch.tensor([3,4]),torch.arange(5),None)
    bad=dense(q[3:],k[mk],v[mk],torch.tensor([3,4]),mk,None)
    assert (good-bad).abs().max()>0.1

    vec=torch.zeros(VOCAB)
    vec[112]=float("-inf")
    for delta,passed in ((0,True),(0.125,True),(0.13,False)):
        other=vec.clone()
        other[236776]=delta
        assert c0_row(vec,other,236776,236776)["passed"]==passed
    assert not c0_row(vec,vec,236776,236799)["passed"]
    invalid=vec.clone()
    invalid[113]=float("-inf")
    reject(lambda: c0_row(vec,invalid,236776,236776))
    reject(lambda: c0_row(vec[:19],vec[:19],7,7))
    for text,expected in (("纸藤套",(1,1)),("答案是纸藤套。",(0,1)),("芦纹章交存纸藤套",(0,1)),
                          ("竹纹章交存纸藤套",(0,0)),("不是纸藤套",(0,0)),("也许是纸藤套",(0,0)),
                          ("纸藤套、纸藤套",(0,0)),("纸藤套或绒布袋",(0,0)),("纸藤套？",(0,0))):
        assert classify(text,"纸藤套","stop",{"芦纹章":"纸藤套","竹纹章":"绒布袋"})==expected
        assert classify(text,"纸藤套","length",{})==(0,0)
    assert approved_mappings("保管员：芦纹章交存纸藤套。\n核对员：提议撤回。")=={"芦纹章":"纸藤套"}
    return {"partition_comparisons":rows,"largest_absolute_difference":largest,
            "public_I_versions":len(two_event_public()["cases"]),"positive_classification_pairs":18}


class FakeAttention(nn.Module):
    def __init__(self,window):
        super().__init__()
        self.window=window

    def forward(self,q,k,v):
        n=len(q)
        return dense(q.reshape(n,16,4),k.reshape(n,2,4),v.reshape(n,2,4),
                     torch.arange(n),torch.arange(n),self.window).flatten(1)


class FakeHost(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.is_sliding=d not in GLOBAL
        self.is_kv_shared_layer=False
        self.num_heads,self.num_kv_heads,self.head_dim,self.scaling=16,2,4,1.
        self.attn=FakeAttention(1024 if self.is_sliding else None)


class FakeInner(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.ModuleList([nn.ModuleDict({"self_attn":FakeHost(d)}) for d in DEPTHS])

    def forward(self,ids,positions):
        q=torch.randn(len(ids),64).bfloat16()
        k=torch.randn(len(ids),8).bfloat16()
        v=torch.randn_like(k)
        return [host.self_attn.attn(q,k,v) for host in self.layers]


def check_raw_replay():
    class Receiver:
        is_sliding=False
        is_kv_shared_layer=False
        kv_size=8
        num_kv_heads=2
        head_dim=4
        q_size=16

        def k_norm(self,x):
            return torch.nn.functional.rms_norm(x.float(),(4,)).to(x.dtype)*2

        def v_norm(self,x):
            return torch.nn.functional.rms_norm(x.float(),(4,)).to(x.dtype)

        def rotary_emb(self,pos,q,k):
            angle=pos.float().reshape(-1,1)/10
            out=k.clone()
            out[:,::2]=k[:,::2]*angle.cos()-k[:,1::2]*angle.sin()
            out[:,1::2]=k[:,::2]*angle.sin()+k[:,1::2]*angle.cos()
            return q,out

    host=Receiver()
    pos=torch.arange(4,10)
    x=torch.randn(6,8).bfloat16()
    original=x.clone()
    got=from_raw_global(host,x,pos)
    expected_k=host.k_norm(x.clone().reshape(-1,2,4)).flatten(1)
    _,expected_k=host.rotary_emb(pos,torch.ones(6,16),expected_k)
    expected_v=host.v_norm(x.clone().reshape(-1,2,4))
    assert torch.equal(got.key.flatten(1),expected_k) and torch.equal(got.value,expected_v)
    assert torch.equal(x,original) and not torch.equal(got.key,got.value)
    assert not torch.equal(from_raw_global(host,x,pos+1).key,got.key)
    reject(lambda: from_raw_global(host,x[:,:4],pos))
    return len(pos)


def check_hook():
    n=12
    ids=[2,105,2364,107,255999,258880,258882,55,19,38,811,101]
    request=SimpleNamespace(prompt_token_ids=ids,sampling_params=SimpleNamespace(max_tokens=1,extra_args={"native_kv_nonce":"n"}))
    runner=SimpleNamespace(input_batch=SimpleNamespace(req_ids=["uid"],num_computed_tokens_cpu=[0]),
                           requests={"uid":request},query_start_loc=SimpleNamespace(np=[0,n]))
    model=FakeInner();positions=torch.arange(n)
    saved=torch.get_rng_state()
    baseline=model(ids,positions)
    stack,observed=install_prefill(model,runner,ids=ids,nonce="n",start=4,end=8,
                                   arm="bare-mask",donors={})
    with stack:
        torch.set_rng_state(saved)
        values=model(ids,positions)
        assert observed()
        assert all(torch.equal(a[:8],b[:8]) for a,b in zip(baseline,values,strict=True))
        assert all(not torch.equal(a[8:],b[8:]) for a,b in zip(baseline,values,strict=True))
        reject(lambda: model(ids,positions))
    with install_prefill(model,runner,ids=ids,nonce="wrong",start=4,end=8,arm="bare-mask",donors={})[0]:
        reject(lambda: model(ids,positions))
    reject(lambda: install_prefill(model,runner,ids=ids,nonce="n",start=4,end=8,arm="C0",donors={}))
    torch.set_rng_state(saved)
    assert all(torch.equal(a,b) for a,b in zip(baseline,model(ids,positions),strict=True))
    return len(values)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--panel",type=Path,required=True)
    args=p.parse_args()
    result=verify()
    result.update(hook_sites=check_hook(),native_transform_rows=check_raw_replay(),torch=str(torch.__version__),device="cpu",weights_loaded=0)
    with args.out.open("xb") as f: f.write(encoded(result))
    with args.panel.open("xb") as f: f.write(encoded(two_event_public()))
