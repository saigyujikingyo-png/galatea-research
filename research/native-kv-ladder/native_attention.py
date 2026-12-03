"""Single-request prefill reference for the zero-update native KV ladder. No model is loaded here."""
from dataclasses import dataclass
import math
import torch


@dataclass(frozen=True)
class EventKV:
    """Native *post* norm/RoPE K and post norm V with receiver-coordinate token positions."""
    key: torch.Tensor
    value: torch.Tensor
    positions: torch.Tensor


def validate_event(event, kv_heads, dim, reference):
    k, v, pos = event.key, event.value, event.positions
    if (k.shape != v.shape or k.ndim != 3 or k.shape != (pos.numel(),kv_heads,dim)
        or pos.ndim != 1 or pos.dtype != torch.int64 or k.device != reference.device
        or pos.device != k.device or v.device != k.device
        or k.dtype != reference.dtype or v.dtype != k.dtype):
        raise ValueError("external K/V geometry, precision, positions or device differs")
    if pos.numel() and (pos[0] < 0 or not torch.all(pos[1:] > pos[:-1])):
        raise ValueError("positions must be increasing and unique")


def _partition(q, event, qpos, window, scale, cap):
    # Keep grouped query heads adjacent to their native KV head. Scores and normalizers use FP32.
    n, nh, dim = q.shape
    kvh = event.key.shape[1]
    qg = q.float().reshape(n,kvh,nh//kvh,dim)
    if not event.positions.numel():
        return qg.new_zeros(qg.shape), qg.new_full(qg.shape[:-1],float("-inf"))
    score = torch.einsum("ahgd,bhd->ahgb",qg,event.key.float())*scale
    if cap is not None:
        score = cap*torch.tanh(score/cap)
    age = qpos[:,None] - event.positions[None,:]
    allowed = age >= 0
    if window is not None:
        allowed &= age < window
    score = score.masked_fill(~allowed[:,None,None,:],float("-inf"))
    norm = torch.logsumexp(score,dim=-1)
    safe = torch.where(torch.isfinite(norm), norm, 0.)
    weighted = torch.einsum("ahgb,bhd->ahgd",torch.exp(score-safe[...,None]),event.value.float())
    return weighted, norm


def suffix_attention(q, joint, external, start, end, *, window, scale, cap=None):
    """Replace event columns for suffix queries only. Positions before end retain native model output."""
    n, nh, dim = q.shape
    if (not 0 < start < end < n or joint.key.ndim!=3 or nh%joint.key.shape[1]
        or scale<=0 or (window is not None and window<=0) or (cap is not None and cap<=0)):
        raise ValueError("invalid range, GQA geometry, scale, window or cap")
    positions=torch.arange(n,device=q.device)
    validate_event(joint,joint.key.shape[1],dim,q)
    validate_event(external,joint.key.shape[1],dim,q)
    if not torch.equal(joint.positions,positions):
        raise ValueError("unbatched full prefill required")
    if external.positions.numel() and (external.positions[0]<start or external.positions[-1]>=end):
        raise ValueError("external position outside the registered event")
    keep=(positions<start)|(positions>=end)
    local=EventKV(joint.key[keep],joint.value[keep],positions[keep])
    qpos=positions[end:]
    a,za=_partition(q[end:],local,qpos,window,scale,cap)
    b,zb=_partition(q[end:],external,qpos,window,scale,cap)
    z=torch.logaddexp(za,zb)
    if not torch.isfinite(z).all():
        raise ValueError("uncovered or nonfinite suffix row")
    return (a*torch.exp(za-z)[...,None]+b*torch.exp(zb-z)[...,None]).reshape(n-end,nh,dim).to(q.dtype)


def from_raw_global(attn, raw, positions):
    """Replay one *shared* global BF16 projection through the receiver's original K/V transforms."""
    if attn.is_sliding or attn.is_kv_shared_layer or raw.ndim!=2 or raw.shape!=(len(positions),attn.kv_size):
        raise ValueError("requires a global raw projection of the exact layer")
    raw=raw.to(device=positions.device)
    heads=raw.reshape(-1,attn.num_kv_heads,attn.head_dim)
    k=attn.k_norm(heads).flatten(1)
    v=attn.v_norm(heads)
    # v0.32.0's rotary_emb accepts a K input with fewer heads than Q.
    dummy=raw.new_zeros((len(positions),attn.q_size))
    _,k=attn.rotary_emb(positions,dummy,k)
    return EventKV(k.reshape_as(heads),v,positions)


GLOBAL=(6,12,18,24,30)
SLIDING=tuple(i for i in range(1,31) if i not in GLOBAL)
DEPTHS=tuple(range(1,31))


def event_differences(joint, external, start, end):
    """Compare the two actual attention inputs after normalization and position rotation."""
    if not torch.equal(external.positions, joint.positions[start:end]):
        raise ValueError("external event must supply every original position exactly once")

    def measure(native, supplied):
        reference = native[start:end]
        if (reference.shape != supplied.shape or reference.dtype != torch.bfloat16
                or supplied.dtype != reference.dtype or supplied.device != reference.device):
            raise ValueError("layer difference requires corresponding native BF16 elements")
        diff = (supplied.float() - reference.float()).abs()
        unequal = (supplied.contiguous().view(torch.int16) !=
                   reference.contiguous().view(torch.int16)).count_nonzero()
        mean, maximum = diff.mean().item(), diff.amax().item()
        if not (math.isfinite(mean) and math.isfinite(maximum)):
            raise ValueError("nonfinite K/V difference")
        return {"elements": diff.numel(), "mean_abs": mean, "max_abs": maximum,
                "unequal": unequal.item()}

    return {"start": start, "end": end, "K": measure(joint.key, external.key),
            "V": measure(joint.value, external.value)}


def enabled_depths(arm):
    return {"self_feed":GLOBAL,"C0":GLOBAL,"L0":DEPTHS,"L1":GLOBAL,"L2":SLIDING,"L3-last":(29,30),
            "L3-mid":(17,18),"bare-mask":(),"I":DEPTHS,"M":DEPTHS}[arm]


def install_prefill(inner, runner, *, ids, nonce, start, end, arm, donors, cap=None, kv_diffs=None, observe=None):
    """Return an ExitStack scoped to one nonce, one uncached prefill, max_tokens=1, eager TP=1.

    donors[depth] is an EventKV or (one global raw BF16 projection, receiver positions).
    For the direct path in C0 other layers execute untouched. Other arms must mask all omitted layers.
    """
    from contextlib import ExitStack
    if (len(inner.layers)!=30 or len(ids)<=end or not 0<start<end or 258882 not in ids[start:end]
        or any(x in (255999,258880,258882) for x in ids[end:])):
        raise ValueError("requires a registered completed multimodal event and a text-only suffix")
    allowed=enabled_depths(arm)
    if set(donors) != (set() if arm == "self_feed" else set(allowed)):
        raise ValueError("donor layer set differs from arm")
    touched=GLOBAL if arm in ("self_feed", "C0") else DEPTHS
    seen=set()
    def verify_request(module,args,kwargs):
        uids=list(runner.input_batch.req_ids)
        if len(uids)!=1: raise ValueError("more than one scheduled request")
        req=runner.requests[uids[0]]
        sampling=req.sampling_params
        if ((sampling.extra_args or {}).get("native_kv_nonce")!=nonce or sampling.max_tokens!=1
            or list(req.prompt_token_ids)!=ids or list(map(int,runner.query_start_loc.np[:2]))!=[0,len(ids)]
            or int(runner.input_batch.num_computed_tokens_cpu[0])!=0):
            raise ValueError("different request, partial prefill or prefix reuse")
        pos=kwargs["positions"] if "positions" in kwargs else args[1]
        if pos.shape!=(len(ids),) or not torch.equal(pos,torch.arange(len(ids),device=pos.device)):
            raise ValueError("different, padded or noncontiguous actual positions")
    def replace(depth,host):
        def hook(module,args,out):
            if depth in seen or len(args)!=3 or any(x is None for x in args):
                raise ValueError("unexpected runtime attention signature or repeated layer")
            q,k,v=args
            if (q.dtype!=torch.bfloat16 or any(x.ndim!=2 or x.shape[0]!=len(ids) for x in (q,k,v,out))
                or q.shape!=out.shape or host.num_heads!=16 or host.scaling!=1.0):
                raise ValueError("requires the frozen eager TP1 BF16 Gemma4 prefill")
            seen.add(depth)
            pos=torch.arange(len(ids),device=q.device)
            q=q.reshape(-1,host.num_heads,host.head_dim)
            joint=EventKV(k.reshape(-1,host.num_kv_heads,host.head_dim),
                          v.reshape(-1,host.num_kv_heads,host.head_dim),pos)
            donor=donors.get(depth)
            if arm == "self_feed":
                ext = EventKV(joint.key[start:end], joint.value[start:end], pos[start:end])
            elif donor is None:
                ext=EventKV(joint.key[:0],joint.value[:0],pos[:0])
            elif isinstance(donor,EventKV):
                ext=EventKV(donor.key.to(q.device),donor.value.to(q.device),donor.positions.to(q.device))
            else:
                raw,p=donor
                ext=from_raw_global(host,raw,p.to(q.device))
            if depth in allowed and arm in ("self_feed", "C0", "L0", "L1", "L2"):
                if not torch.equal(ext.positions, pos[start:end]):
                    raise ValueError("external event is shifted or incomplete")
                if kv_diffs is not None:
                    kv_diffs[depth] = event_differences(joint, ext, start, end)
            suffix=suffix_attention(q,joint,ext,start,end,window=1024 if host.is_sliding else None,
                                    scale=host.scaling,cap=cap).flatten(1)
            if observe is not None:
                observe(depth, host, q, joint, ext, out[end:].reshape_as(q[end:]), suffix.reshape_as(q[end:]))
            return torch.cat((out[:end],suffix))
        return hook
    stack=ExitStack()
    try:
        stack.callback(inner.register_forward_pre_hook(verify_request,with_kwargs=True).remove)
        for d in touched:
            host=inner.layers[d-1].self_attn
            if host.is_sliding!=(d in SLIDING) or host.is_kv_shared_layer:
                raise ValueError("different native attention topology")
            stack.callback(host.attn.register_forward_hook(replace(d,host)).remove)
        yield_check=lambda: set(touched)==seen
        return stack,yield_check
    except BaseException:
        stack.close()
        raise
