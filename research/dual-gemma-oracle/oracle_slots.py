"""Paired oracle slots with the ordinary unrelated anchor and blind question left intact."""
import hashlib
import json
import math

import torch
from pilot_inputs import require
from pilot_worker import tensor_sha


def donor_map(ids, kinds, condition, split, seed):
    """Use only registered pair IDs and class names when choosing a donor."""
    require(condition in ("O", "S") and len(ids) == len(set(ids)), "invalid slot condition or pair IDs")
    if condition == "O":
        return {key: key for key in ids}
    groups = {}
    for key in ids:
        groups.setdefault(kinds[key], []).append(key)
    mapping = {}
    for kind, keys in groups.items():
        require(len(keys) > 1, "shuffled teacher needs at least two registered pairs in the same split and class")
        def rank(key):
            raw = json.dumps([seed, split, kind, key], separators=(",", ":"), ensure_ascii=False).encode()
            return hashlib.sha256(raw).digest(), key
        ordered = sorted(keys, key=rank)
        mapping.update(zip(ordered, ordered[1:] + ordered[:1], strict=True))
    require(set(mapping) == set(mapping.values()) == set(ids) and all(k != v for k,v in mapping.items()),
            "teacher permutation is not a fixed-point-free bijection")
    return mapping


def oracle_slots(receiver, donor, width, physical):
    original, teacher = receiver["wires"], donor["teacher_h"]
    require(tuple(original.shape)==(2,8,width) and tuple(teacher.shape)==(2,2,width)
            and original.dtype==teacher.dtype==torch.bfloat16 and original.device.type==teacher.device.type=="cpu",
            "wrong real eight-slot input, L24/L30 teacher, member count or dtype")
    require(torch.isfinite(original).all().item() and torch.isfinite(teacher).all().item(),
            "nonfinite real slots or teacher")
    # A separate positive scale per physical member preserves the relative L24/L30 signal.
    base = teacher.repeat(1,4,1)
    norm = lambda t: t.double().square().mean((1,2)).sqrt()
    wanted, current = norm(original), norm(base)
    require(torch.all((wanted>0) & (current>0)).item()
            and torch.all(teacher.double().square().sum(-1)>0).item(), "zero member or zero teacher layer")
    gain = wanted / current
    out = (base.double() * gain[:,None,None]).bfloat16()
    after = norm(out)
    require(torch.isfinite(gain).all().item() and torch.isfinite(out).all().item()
            and torch.all(after>0).item() and torch.all(out[:, :2].double().square().sum(-1)>0).item(),
            "invalid RMS-matched BF16 slots")
    records = []
    for i in range(2):
        seen = donor.get("donor_trace")
        trace = seen[i] if seen else None
        if physical:
            require(trace and trace["kind"]=="donor" and trace["pair"]==donor["pair"]
                    and trace["event"]==donor["events"][i] and trace["uid"]
                    and all(trace["hidden_sha256"][str(layer)]==tensor_sha(teacher[i,j:j+1])
                            for j,layer in enumerate((24,30))), "teacher does not bind this member, layer or UID")
        records.append({"member":i,"to_event":receiver["events"][i],"teacher_event":donor["events"][i],
                        "teacher_uid":trace["uid"] if trace else None,
                        "layer_sha256":[tensor_sha(teacher[i,j:j+1]) for j in (0,1)],
                        "sender_sha256":tensor_sha(original[i]),"slots_sha256":tensor_sha(out[i]),
                        "rms_sender":wanted[i].item(),"rms_teacher":current[i].item(),
                        "positive_gain":gain[i].item(),"rms_after_bf16":after[i].item()})
    return out, records


class OracleCache:
    def __init__(self, cache, kind, condition, split, seed, width, physical, emit, active_ids=None):
        self.base, self.split, self.emit = cache, split, emit
        self.width, self.physical = width, physical
        self.pair_ids, self.anchor_ids = cache.pair_ids, cache.anchor_ids
        self.manifest_sha256 = cache.manifest_sha256
        self.source_sha256, self.receiver_sha256 = cache.source_sha256, cache.receiver_sha256
        self.kinds = kind
        active=self.pair_ids if active_ids is None else active_ids
        require(len(set(active))==len(active) and set(active)<=set(self.pair_ids), "unregistered teacher pool")
        self.mapping = donor_map(active,kind,condition,split,seed)
        self.condition = condition

    def pair(self, key):
        row = self.base.pair(key)
        donor_id = self.mapping[key]
        other = row if donor_id==key else self.base.pair(donor_id)
        require(row["pair"]==key and other["pair"]==donor_id
                and row["kind"]==other["kind"]==self.kinds[key]
                and len(set(row["events"]))==len(set(other["events"]))==2,
                "wrong registered twin, class or donor")
        if donor_id!=key:
            require(set(row["events"]).isdisjoint(other["events"]), "different pairs share a sender event")
        wire, records = oracle_slots(row,other,self.width,self.physical)
        self.emit({"split":self.split,"condition":self.condition,"pair":key,"kind":row["kind"],"donor_pair":donor_id,
                   "layer_order":[24,30]*4,"blind_ids_sha256":tensor_sha(row["ids"]),
                   "boundary":row["boundary"],"members":records})
        return row | {"pair_wires":wire,"oracle_source_pair":donor_id,"oracle_members":records}

    def anchor(self,key):
        return self.base.anchor(key)
