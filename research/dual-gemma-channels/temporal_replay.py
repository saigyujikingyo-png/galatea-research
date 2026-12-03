"""Replay the actual event timeline from an empty KV cache against immutable committed text."""
from contextlib import ExitStack
from dataclasses import dataclass, replace
from threading import Lock

import torch

from channels import Event, receiver_dispatch_lock
from pilot_worker import tensor_sha
from static_b_slots import ModelBinding


@dataclass(frozen=True)
class _RingSnapshot:
    ring_identity: object
    epoch: int
    ordinal: int
    sequence: int


def _snapshot_locked(ring):
    return _RingSnapshot(ring.identity, ring.epoch, ring.ordinal, ring.sequence)


def ring_snapshot(ring):
    """Capture the observation watermark when Core registers this text boundary."""
    with ring.lock:
        return _snapshot_locked(ring)


@dataclass(frozen=True)
class CoreContext:
    ids: torch.Tensor
    text_revision: int
    grant: object
    policy_revision: int
    now_ns: int
    clock_domain: str
    ring_snapshot: _RingSnapshot
    boundary: int | None = None


@dataclass(frozen=True)
class _Original:
    ordinal: int
    slow_tick: int | None
    handle: object
    input_sha256: str | None
    rms: float
    variance: float


@dataclass(frozen=True)
class _Frame:
    boundary: int
    end: int
    prefix_sha256: str
    ordinal: int
    sequence: int
    observed_versions: tuple
    time_ns: int
    grant: object
    policy_revision: int
    members: tuple


@dataclass
class _Resolved:
    frame: _Frame
    groups: tuple
    caps: tuple
    payload: torch.Tensor | None
    rms: float
    variance: float
    digest: str | None


class _Rejected(Exception):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def _context(current):
    c = current()
    if (not isinstance(c, CoreContext) or not isinstance(c.ring_snapshot, _RingSnapshot)
            or c.ids.dtype != torch.long or c.ids.ndim != 2 or c.ids.shape[0] != 1 or not c.ids.shape[1]
            or any(type(n) is not int or n < 0 for n in (c.now_ns, c.text_revision, c.policy_revision))):
        raise ValueError("invalid committed Core text, revision or time")
    if c.boundary is not None and (type(c.boundary) is not int or not 0 <= c.boundary < c.ids.shape[1]):
        raise ValueError("invalid registered text boundary")
    # Snapshot mutable collection arguments as well as the Core revision counter.
    return replace(c, grant=replace(c.grant, allowed_sources=frozenset(c.grant.allowed_sources),
                                    caps=tuple(c.grant.caps)))


def _stamp(resolved):
    return tuple((r.caps,r.digest,tuple((lag,tuple(m.handle for m in band)) for lag,band in r.groups))
                 for r in resolved)


def _origins(r):
    return [{"age_code":lag, "members":[{"event":m.handle.event,"version":m.handle.version,
             "source":m.handle.source,"encoder":m.handle.encoder,"sender":m.handle.sender,
             "source_sha256":m.input_sha256,"wire_sha256":m.handle.sha256,
             "third_party":m.handle.third_party,"visible_ns":m.handle.visible_ns,"expires_ns":m.handle.expires_ns,
             "ordinal":m.ordinal,"slow_tick":m.slow_tick} for m in band]} for lag,band in r.groups]


class TemporalReplay:
    """One request and one frozen receiver. Only frame metadata survive an attempt.

    read(current, boundary=i) records a new query interval [i,len(ids)).
    read(current) rebuilds all recorded intervals with today's permissions.
    The caller supplies one atomic CoreContext snapshot each time current() is called.
    """

    def __init__(self, ring, uid, adapter, receiver):
        if not uid or len(adapter.sites) != 5 or receiver.network.training or adapter.training:
            raise ValueError("one UID and a fixed five-site inference receiver required")
        self.ring, self.uid, self.adapter, self.receiver = ring,uid,adapter,receiver
        self.model = ModelBinding(adapter,receiver)
        self.versions = tuple(t._version for _,t in self.model.tensors)
        self.lock = Lock()
        self.frames = ()
        self.attempts = []
        self.text_revision = -1
        self.policy_revision = -1
        self.last_grant = None
        self._expected_uses = ({},{})
        with ring.lock:
            self.epoch = ring.epoch
            if self._uses() != self._expected_uses:
                raise ValueError("another owner already recorded this request")

    def _uses(self):
        return ({k:v for k,v in self.ring.uses.items() if k[1] == self.uid},
                {k:v for k,v in self.ring.earliest.items() if k[2] == self.uid})

    def _check_model(self):
        self.model.verify()
        if self.versions != tuple(t._version for _,t in self.model.tensors):
            raise _Rejected("RECEIVER_WEIGHTS_CHANGED")

    def _check_ring(self,c):
        ring=self.ring
        if ring.epoch != self.epoch:
            raise _Rejected("NEED_CLEAN_PARENT_DISCONNECTED")
        if c.grant.session != ring.session:
            raise _Rejected("WRONG_SESSION")
        if c.clock_domain != ring.clock_domain:
            raise _Rejected("WRONG_CORE_CLOCK_DOMAIN")
        if c.ring_snapshot != _snapshot_locked(ring):
            raise _Rejected("CORE_RING_SNAPSHOT_CHANGED")
        if c.now_ns < ring.clock_ns:
            raise _Rejected("STALE_CORE_CLOCK")
        if self._uses() != self._expected_uses:
            raise _Rejected("REQUEST_LEDGER_CHANGED")
        ring._advance_locked(c.now_ns)

    def _candidate_frames(self,c,ids,boundary):
        n=ids.shape[1]
        for f in self.frames:
            if n < f.end or tensor_sha(ids[:,:f.end]) != f.prefix_sha256:
                raise _Rejected("COMMITTED_PREFIX_CHANGED")
        if (c.policy_revision < self.policy_revision or
                (c.policy_revision == self.policy_revision and c.grant != self.last_grant)):
            raise _Rejected("STALE_POLICY_REVISION")
        if c.text_revision < self.text_revision:
            raise _Rejected("STALE_TEXT_REVISION")
        if boundary is None:
            if not self.frames or n != self.frames[-1].end:
                raise _Rejected("NEED_REGISTERED_TEXT_BOUNDARY")
            return self.frames
        if len(self.frames) >= 16:
            raise _Rejected("FRAME_LIMIT")
        if type(boundary) is not int or not 0 <= boundary < n or self.ring.ordinal < 0:
            raise _Rejected("INVALID_TEXT_OR_OBSERVATION_BOUNDARY")
        if self.frames and (boundary < self.frames[-1].end or c.text_revision <= self.text_revision):
            raise _Rejected("UNREGISTERED_OR_REPEATED_BOUNDARY")
        originals = tuple(_Original(m.ordinal,m.slow_tick,m.handle,m.input_sha256,m.entry[2],m.entry[3])
                          for m in self.ring.events.values()
                          if self.ring._reason(m.entry,c.grant,c.now_ns) == "ALLOWED")
        state = c.ring_snapshot
        versions = tuple(((m.handle.event, m.ordinal, m.slow_tick), m.handle.version) for m in originals)
        if self.frames and state.ordinal == self.frames[-1].ordinal:
            previous = self.frames[-1]
            prior_versions = dict(previous.observed_versions)
            corrected = any(key in prior_versions and version > prior_versions[key] for key, version in versions)
            if state.sequence <= previous.sequence or not corrected:
                raise _Rejected("UNREGISTERED_OR_REPEATED_BOUNDARY")
        return self.frames + (_Frame(boundary,n,tensor_sha(ids),state.ordinal,state.sequence,versions,
                                     c.now_ns,c.grant,c.policy_revision,originals),)

    def _resolve(self,frame,c):
        ring=self.ring
        caps=tuple(min(a,b) for a,b in zip(frame.grant.caps,c.grant.caps,strict=True))
        grants = (frame.grant, c.grant)
        retained = replace(frame.grant, caps=caps,
            max_rms=min((g.max_rms for g in grants if g.max_rms is not None), default=None),
            min_variance=max((g.min_variance for g in grants if g.min_variance is not None), default=None))
        allowed=[]
        for member in frame.members:
            h=member.handle
            if ring._reason((h,None,member.rms,member.variance),c.grant,c.now_ns) != "ALLOWED":
                continue
            live=ring.events.get(h.event)
            if h in ring.superseded or (live is not None and live.handle != h):
                continue
            allowed.append(member)
        # Commit the reduced authority with these past physical rows. A future grant
        # applies to a new interval and cannot restore their old causal prefix.
        frame = replace(frame, grant=retained, members=tuple(allowed) if any(caps) else ())
        groups=ring.groups_at(frame.members,frame.ordinal,frame.time_ns)
        parts=[]
        for _,band in groups:
            sources=[]
            for m in band:
                live=ring.events.get(m.handle.event)
                if live is None or live.handle != m.handle:
                    raise _Rejected("NEED_CLEAN_PARENT_MISSING_ORIGINAL")
                wire=live.entry[1]
                if tensor_sha(wire) != m.handle.sha256 or live.input_sha256 != m.input_sha256:
                    raise _Rejected("ORIGINAL_BYTES_CHANGED")
                sources.append(wire)
            if len(sources)==1:
                parts.append(sources[0])
            else:
                total=torch.zeros_like(sources[0],dtype=torch.float32)
                for wire in sources:
                    total.add_(wire.float())
                parts.append((total/len(sources)).bfloat16())
        if parts:
            data=torch.cat(parts,dim=1)
            values=data.float()
            rms,variance=values.square().mean().sqrt().item(),values.var(unbiased=False).item()
            if ((retained.max_rms is None or rms <= retained.max_rms) and
                    (retained.min_variance is None or variance >= retained.min_variance)):
                return _Resolved(frame,tuple(groups),caps,data,rms,variance,tensor_sha(data))
            frame = replace(frame, members=())
        return _Resolved(frame,(),caps,None,0.,0.,None)

    def _register_uses(self,resolved):
        new_uses,new_earliest={},{}
        for r in resolved:
            first=r.frame.boundary
            for _,members in r.groups:
                for m in members:
                    key=(m.handle,self.uid,r.caps)
                    value=(first,max(m.rms,r.rms),min(m.variance,r.variance))
                    if key in new_uses:
                        a,b,c=new_uses[key]
                        value=(min(first,a),max(value[1],b),min(value[2],c))
                    new_uses[key]=value
                    k=(self.ring.session,m.handle.event,self.uid)
                    new_earliest[k]=min(first,new_earliest.get(k,first))
        for dest,old,new in zip((self.ring.uses,self.ring.earliest), self._expected_uses,(new_uses,new_earliest),strict=True):
            for key in old:
                dest.pop(key)
            dest.update(new)
        self._expected_uses=(new_uses,new_earliest)
        self.ring.superseded.intersection_update(h for h,_,_ in self.ring.uses)

    @torch.no_grad()
    def read(self,current,*,boundary=None):
        with self.lock:
            attempt={"attempt":len(self.attempts)+1,"uid":self.uid,"action":"append" if boundary is not None else "rebuild"}
            self.attempts.append(attempt)
            try:
                c=_context(current)
                if boundary is not None and (type(boundary) is not int or c.boundary != boundary):
                    raise _Rejected("CORE_BOUNDARY_MISMATCH")
                ids=c.ids.detach().clone()
                with self.ring.lock:
                    self._check_ring(c)
                    frames=self._candidate_frames(c,ids,boundary)
                    resolved=tuple(self._resolve(f,c) for f in frames)
                with receiver_dispatch_lock(self.receiver):
                    self._check_model()
                    scores,cache,physical=_clean_forward(self.adapter,self.receiver,ids,resolved)
                    self._check_model()
                after=_context(current)
                if boundary is not None and after.boundary != boundary:
                    raise _Rejected("CORE_BOUNDARY_MISMATCH")
                if after.text_revision!=c.text_revision or tensor_sha(after.ids)!=tensor_sha(ids):
                    raise _Rejected("COMMITTED_PREFIX_CHANGED")
                if after.policy_revision!=c.policy_revision or after.grant!=c.grant:
                    raise _Rejected("AUTHORITY_CHANGED_DURING_PREFILL")
                with self.ring.lock:
                    self._check_ring(after)
                    if boundary is not None and c.ring_snapshot != after.ring_snapshot:
                        raise _Rejected("OBSERVATION_CHANGED_DURING_PREFILL")
                    checked = tuple(self._resolve(f,after) for f in frames)
                    if _stamp(resolved) != _stamp(checked):
                        raise _Rejected("CONTRIBUTORS_CHANGED_DURING_PREFILL")
                    self._check_model()
                    self._register_uses(checked)
                    self.frames=tuple(r.frame for r in checked)
                    self.text_revision=c.text_revision
                    self.policy_revision=c.policy_revision
                    self.last_grant=c.grant
                physical.update(uid=self.uid,session=self.ring.session,clock_domain=self.ring.clock_domain,
                                epoch=self.epoch,committed_ns=after.now_ns,text_sha256=tensor_sha(ids),
                                text_revision=c.text_revision,policy_revision=c.policy_revision)
                attempt.update(status="COMMITTED",frames=len(frames),text_sha256=tensor_sha(ids),
                               sampled_ring=(self.epoch,c.ring_snapshot.ordinal,c.ring_snapshot.sequence),
                               verified_ring=(self.epoch,after.ring_snapshot.ordinal,after.ring_snapshot.sequence),
                               policy_revision=c.policy_revision,text_revision=c.text_revision)
                return {"status":"COMMITTED","logits":scores,"kv":cache,"receipt":physical}
            except _Rejected as exc:
                attempt.update(status=exc.reason)
                return {"status":exc.reason}
            except BaseException as exc:
                attempt.update(status="EXECUTION_FAILED",error=type(exc).__name__)
                raise


def _clean_forward(adapter,view,ids,resolved):
    n=ids.shape[1]
    active=[r for r in resolved if r.payload is not None]
    slots=sum(r.payload.shape[1] for r in active)
    allowed=torch.zeros(1,n,slots,dtype=torch.bool,device=ids.device)
    caps=torch.zeros(len(adapter.sites),1,n,device=ids.device)
    positions=[]
    frames=[]
    cursor=0
    for r in resolved:
        f=r.frame
        size=r.payload.shape[1] if r.payload is not None else 0
        pos=[max(0,f.boundary-1)-lag for lag,_ in r.groups for _ in range(8)]
        if size:
            allowed[:,f.boundary:f.end,cursor:cursor+size]=True
            caps[:,0,f.boundary:f.end]=torch.tensor(r.caps,device=ids.device)[:,None]
            positions.extend(pos)
        frames.append({"boundary":f.boundary,"end":f.end,"ordinal":f.ordinal,"sampled_ns":f.time_ns,
                       "prefix_sha256":f.prefix_sha256,"policy_revision":f.policy_revision,
                       "caps":list(r.caps),"positions":pos,"groups":_origins(r),"wire_sha256":r.digest})
        cursor+=size
    actual_positions=[]
    sites=[]
    def witness(i,raw,slot_positions,mask,ceiling):
        sites.append({"layer":i+1,"raw_sha256":tensor_sha(raw),
                      "slot_positions":slot_positions[0].tolist(),"mask_sha256":tensor_sha(mask),
                      "allowed_per_query":mask[0].sum(-1).tolist(),"caps":ceiling[0].tolist()})
    def tap(module,args,kwargs):
        actual_positions.append(kwargs["position_ids"].detach().clone())
    def run_clean():
        return view.network(input_ids=ids,attention_mask=torch.ones_like(ids),past_key_values=None,use_cache=True,
                            mm_token_type_ids=torch.zeros_like(ids),logits_to_keep=0)
    with ExitStack() as hooks:
        for layer in view.model.layers:
            hooks.callback(layer.register_forward_pre_hook(tap,with_kwargs=True).remove)
        if active:
            wire=torch.cat([r.payload.to(ids.device) for r in active],dim=1)
            p=torch.tensor([positions],dtype=torch.long,device=ids.device)
            e=Event(wire,{int(i):wire for i in adapter.sites},p,torch.ones_like(p,dtype=torch.bool))
            output=adapter.forward_frames(view,ids,e,allowed,caps,run_clean,witness=witness)
        else:
            output=run_clean()
    pos=torch.arange(n,device=ids.device)[None]
    layers=output.past_key_values.layers
    if (active and [s['layer'] for s in sites] != [int(i)+1 for i in adapter.sites]):
        raise ValueError("actual memory read did not traverse all registered layers")
    if (len(layers)!=len(view.model.layers) or len(actual_positions)!=len(layers)
            or any(not torch.equal(x,pos) for x in actual_positions)
            or output.logits.shape[:2]!=(1,n) or output.logits.shape[-1]!=view.config.vocab_size):
        raise ValueError("physical clean prefill did not cover all layers, positions and vocabulary")
    receipt={"frames":frames,"sites":sites,"positions":pos[0].tolist(),"keys_values":[(tensor_sha(x.keys),tensor_sha(x.values))
             for x in layers],"logits_sha256":tensor_sha(output.logits),"vocabulary":output.logits.shape[-1],
             "query_slot_mask_sha256":tensor_sha(allowed),"layer_caps_sha256":tensor_sha(caps)}
    return output.logits,output.past_key_values,receipt
