"""Trainable eight-slot sender and the Core-controlled inference handoff."""
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math

import torch
from torch import nn
from torch.nn import functional as F

from campaign_cache import read_sender
from campaign_slots import SlotHandle
from pilot_inputs import file_sha, ids_sha, require
from pilot_worker import tensor_sha


@dataclass(frozen=True)
class SenderOptions:
    question_selector: bool = False
    expanded_values: bool = False
    diversity_weight: float = 0.

    def __post_init__(self):
        require(type(self.question_selector) is bool and type(self.expanded_values) is bool
                and math.isfinite(self.diversity_weight) and self.diversity_weight >= 0,
                "invalid sender options")


@dataclass(frozen=True)
class RightEvent:
    event: str
    pair: str
    run: str
    uid: str
    source_sha256: str
    encoder: str
    # Frozen, ordered post-layer states, every physical position at depths 24 and 30.
    hidden: torch.Tensor


@dataclass(frozen=True)
class BarePrompt:
    key: str
    kind: str
    run: str
    uid: str
    source_sha256: str
    ids_sha256: str

    def verify(self, ids):
        require(self.kind in ("question", "anchor") and self.key and self.run and self.uid
                and len(self.source_sha256) == 64 and isinstance(ids,torch.Tensor) and ids.dtype in (torch.int32, torch.int64)
                and ids.ndim == 2 and ids.shape[0] == 1 and ids.shape[1] > 0
                and ids_sha(ids[0].detach().cpu().tolist()) == self.ids_sha256,
                "bare selector prompt differs from the current visible input")


class EventSender(nn.Module):
    """Right perception is an input. Only the declared sender groups are optimized."""

    def __init__(self, base, options, *, trainable, seed=20261130):
        super().__init__()
        self.base = base
        self.options = options
        width = base.center.numel()
        key_dim = base.queries.shape[1]
        # Disabled factors consume no random numbers. Added layers have a private CPU seed.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            if options.question_selector:
                self.question_projection = nn.Linear(width, key_dim, bias=False)
                nn.init.zeros_(self.question_projection.weight)
            if options.expanded_values:
                # Two independent 2816 x 160 projections add 901,120 parameters.
                self.capacity_down = nn.Linear(width, 160, bias=False)
                self.capacity_up = nn.Linear(160, width, bias=False)
                nn.init.zeros_(self.capacity_up.weight)
        self.requires_grad_(trainable)

    @classmethod
    def from_original(cls, path, expected_sha, options=SenderOptions(), *, trainable=False):
        with torch.random.fork_rng(devices=[]):
            base, _ = read_sender(path, {"sender_sha256":expected_sha})
        return cls(base, options, trainable=trainable)

    def parameter_groups(self):
        groups = {"selection":[self.base.queries, self.base.keys.weight],
                  "values":[self.base.value_down.weight, self.base.value_up.weight]}
        if self.options.question_selector:
            groups["question"] = [self.question_projection.weight]
        if self.options.expanded_values:
            groups["capacity"] = [self.capacity_down.weight, self.capacity_up.weight]
        return [{"name":name, "params":[p for p in params if p.requires_grad]}
                for name, params in groups.items() if any(p.requires_grad for p in params)]

    def encode(self, right, *, prompt=None, ids=None, embedding=None):
        h = right.hidden.detach().to(self.base.center.device)
        width = self.base.center.numel()
        require(right.event and right.uid and right.run and right.encoder and len(right.source_sha256) == 64
                and h.dtype == torch.bfloat16 and h.ndim == 3 and h.shape[0] > 0
                and h.shape[1:] == (2,width) and torch.isfinite(h).all().item(),
                "invalid physical right-layer states")
        if not self.options.question_selector:
            require(prompt is None and ids is None and embedding is None, "blind sender received a left input")
        if not (self.options.question_selector or self.options.expanded_values or self.options.diversity_weight):
            return self.base(h), None

        # Order and arithmetic match the fitted SharedSender. Question information is used
        # only in softmax weights. Values depend solely on the frozen right states.
        normalized = F.rms_norm(h.float().mean(1) - self.base.center, (width,), eps=1e-6)
        queries = self.base.queries
        if self.options.question_selector:
            require(isinstance(prompt, BarePrompt) and prompt.run == right.run and embedding is not None,
                    "missing same-run bare question or frozen input embeddings")
            prompt.verify(ids)
            with torch.no_grad():
                embedded = embedding(ids).float()
                require(embedded.shape == (1,ids.shape[1],width) and torch.isfinite(embedded).all().item(),
                        "invalid embedded bare prompt")
                pooled = F.rms_norm(embedded.mean(dim=1), (width,), eps=1e-6)
            queries = queries + self.question_projection(pooled.to(queries.device))
        weights = (queries @ self.base.keys(normalized).T / math.sqrt(queries.shape[-1])).softmax(-1)
        values = normalized + self.base.value_up(F.gelu(self.base.value_down(normalized)))
        if self.options.expanded_values:
            values = values + self.capacity_up(F.gelu(self.capacity_down(normalized)))
        slots = (weights @ values).bfloat16()
        diversity = None
        if self.options.diversity_weight:
            directions = F.normalize(weights, dim=-1)
            gram = directions @ directions.T
            mask = ~torch.eye(8, dtype=torch.bool, device=gram.device)
            diversity = gram[mask].square().mean()
        return slots, diversity

    def save(self, path, *, original_sha, training, optimizer=None):
        saved = {"format":"galatea.event-sender.v1", "original_sha256":original_sha,
                 "options":asdict(self.options), "sender":self.state_dict(), "training":training}
        if optimizer is not None:
            names = {id(p):n for n,p in self.named_parameters()}
            saved["optimizer"] = optimizer.state_dict()
            saved["parameter_order"] = [[names[id(p)] for p in g["params"]] for g in optimizer.param_groups]
            saved["sender_cpu_rng"] = torch.get_rng_state()
        with path.open("xb") as stream:
            torch.save(saved,stream)
        return file_sha(path)


class DeployedSender:
    """A deployed revision is reconstructed from an independently pinned original or export."""

    def __init__(self, module, revision):
        require(not any(p.requires_grad for p in module.parameters()), "deployment requires frozen parameters")
        self.module = module.eval()
        self.revision = revision

    @classmethod
    def open(cls, original, original_sha, *, learned=None, learned_sha=None, expected_training=None, device="cpu"):
        require((learned is None) == (learned_sha is None), "supply both export and registered SHA")
        if learned is None:
            module = EventSender.from_original(original, original_sha)
            return cls(module.to(device), original_sha)
        require(file_sha(learned) == learned_sha, "different sender export")
        record = torch.load(learned, map_location="cpu", weights_only=True)
        require(record["format"] == "galatea.event-sender.v1" and record["original_sha256"] == original_sha,
                "different sender source revision")
        if expected_training is not None:
            require(all(record["training"].get(k) == v for k,v in expected_training.items()),
                    "export was fitted with another receiver, plan or capture")
        module = EventSender.from_original(original, original_sha, SenderOptions(**record["options"]))
        module.load_state_dict(record["sender"], strict=True)
        return cls(module.to(device), learned_sha)

    def request_revision(self, uid, prompt=None, ids=None):
        if not self.module.options.question_selector:
            require(prompt is None and ids is None, "blind revision has no query binding")
            return self.revision
        require(isinstance(prompt, BarePrompt) and isinstance(uid,str) and uid, "missing current request")
        prompt.verify(ids)
        parts = [self.revision, uid, asdict(prompt)]
        return hashlib.sha256(json.dumps(parts,sort_keys=True,separators=(",",":")).encode()).hexdigest()

    @torch.no_grad()
    def build_publication(self, right, *, session, version, source, visible_ns, expires_ns,
                third_party, uid=None, prompt=None, ids=None, embedding=None):
        revision = self.request_revision(uid, prompt, ids)
        slots, _ = self.module.encode(right, prompt=prompt, ids=ids, embedding=embedding)
        payload = slots.unsqueeze(0)
        handle = SlotHandle(session,right.event,version,source,right.encoder,revision,visible_ns,
                            expires_ns,third_party,tensor_sha(payload))
        if self.module.options.question_selector:
            handle = replace(handle, request_uid=uid, prompt_ids_sha256=prompt.ids_sha256)
        return handle, payload, {"sender_revision":self.revision,
                "source_uid":right.uid,"source_run":right.run,"source_sha256":right.source_sha256,
                "query":asdict(prompt) if prompt is not None else None}

    def publish(self, exchange, right, **publication):
        handle, payload, evidence = self.build_publication(right, **publication)
        return {"status":exchange.publish(handle,payload), "handle":handle, **evidence}

    def read_at_boundary(self, exchange, grant_for, clock, uid, execute, *, prompt=None, ids=None, expected_handle=None):
        expected = self.request_revision(uid, prompt, ids)

        def scoped_grant():
            grant = grant_for()
            # Never elevate the Core grant. Recheck at commit as with every SlotExchange read.
            return grant if grant.sender == expected else replace(grant, allowed_sources=frozenset())

        scope = {"prompt_ids_sha256":prompt.ids_sha256} if self.module.options.question_selector else {}
        return exchange.read_at_boundary(scoped_grant, clock, uid, execute, expected_handle=expected_handle, **scope)
