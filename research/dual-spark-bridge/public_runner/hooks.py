"""Worker instrumentation at the original Gemma4 attention sites. The ring math belongs to ring_attention."""
from dataclasses import replace
from contextlib import ExitStack
import torch

from model.payload import ALL, encode_packet
from model.runtime import topology
from native_attention import EventKV
from ring_attention import attend_queries, receiver_query_positions

from .book import require


class RequestHooks:
    """One nonce, one vLLM request and one local KV history. Dispose on success, STOP or error."""
    def __init__(self, worker, request, mounts, layout):
        self.runner = worker.model_runner
        self.inner = worker._pilot_capture.model.language_model.model
        topology(self.inner)
        self.req = request
        self.mounts = mounts
        self.layout = layout
        self.ids = request["ids"]
        self.kind = request["kind"]
        self.stack = ExitStack()
        self.steps = []
        self.finished_steps = 0
        self.local = {}
        self.layers = {}
        self.active = None
        self.worker_uid = None

    def install(self):
        # vLLM's eager Gemma4Model.__call__ invokes forward directly. The attention
        # modules still run their normal PyTorch hooks on every scheduled step.
        hosts = [block.self_attn for block in self.inner.layers]
        self.stack.callback(hosts[0].register_forward_pre_hook(self.begin, prepend=True, with_kwargs=True).remove)
        self.stack.callback(hosts[-1].register_forward_hook(self.end).remove)
        if self.kind == "capture":
            for depth, block in enumerate(self.inner.layers, 1):
                host = block.self_attn
                self.stack.callback(host.register_forward_pre_hook(self.donor_positions(depth), with_kwargs=True).remove)
                self.stack.callback(host.attn.register_forward_hook(self.capture(depth)).remove)
            rotaries = {id(b.self_attn.rotary_emb): b.self_attn.rotary_emb for b in self.inner.layers}
            for rotary in rotaries.values():
                self.stack.callback(rotary.register_forward_pre_hook(self.rotated).remove)
        elif self.kind == "ring":
            for rotary in {id(h.rotary_emb): h.rotary_emb for h in hosts}.values():
                self.stack.callback(rotary.register_forward_pre_hook(self.rotated).remove)
            for depth, host in enumerate(hosts, 1):
                self.stack.callback(host.register_forward_pre_hook(self.positions(depth), with_kwargs=True).remove)
                self.stack.callback(host.attn.register_forward_hook(self.attention(depth, host)).remove)
                self.stack.callback(host.o_proj.register_forward_pre_hook(self.projection(depth)).remove)

    def close(self):
        self.stack.close()
        self.local.clear()
        self.layers.clear()
        self.active = None

    def begin(self, module, args, kwargs):
        require(self.finished_steps == len(self.steps), "previous attention traversal did not finish")
        runner, data = self.runner, self.req
        uids = list(runner.input_batch.req_ids)
        uid = data["uid"]
        require(len(uids) == 1 and (uids[0] == uid or uids[0].startswith(uid + "-")), "scheduled UID mismatch")
        require(self.worker_uid in (None, uids[0]), "backend changed UID")
        self.worker_uid = uids[0]
        req = runner.requests[uids[0]]
        require(list(req.prompt_token_ids) == self.ids and req.sampling_params.max_tokens == data["limit"]
                and (req.sampling_params.extra_args or {}).get("public_nonce") == data["nonce"], "scheduled input mismatch")
        if self.kind == "capture":
            require(not req.mm_features and req.prompt_embeds is None, "unexpected multimodal or embedding donor input")
        start = int(runner.input_batch.num_computed_tokens_cpu[0])
        first, n = map(int, runner.query_start_loc.np[:2])
        require(first == 0 and ((not self.steps and start == 0 and n == len(self.ids)) or
                (self.steps and start == self.steps[-1]["end"] and n == 1)), "cached, partial or reordered execution")
        require(len(self.steps) < data["limit"] and self.active is None, "extra forwards")
        for m in self.mounts:
            m.check_live()
        actual_tokens = runner.input_ids.gpu[:n].detach().cpu().tolist()
        require(actual_tokens == list(map(int, runner.input_batch.token_ids_cpu[0, start:start+n]))
                and (start != 0 or actual_tokens == self.ids), "GPU input IDs differ from the scheduled row")
        self.steps.append(dict(start=start, end=start+n, depths=[], physical_token_ids=actual_tokens,
                               phase="prefill" if not start else "continuation"))
        self.step_layout = replace(self.layout, local_tokens=start+n) if self.layout is not None else None

    def end(self, module, args, result):
        require(len(self.steps) == self.finished_steps + 1, "last attention without a scheduled step")
        if self.kind in ("capture", "ring"):
            require(self.active is None and self.steps[-1]["depths"] == list(ALL), "incomplete physical depth execution")
        for m in self.mounts:
            m.check_live()
        self.finished_steps += 1

    def donor_positions(self, depth):
        def check(module, args, kwargs):
            require(len(self.steps) == self.finished_steps + 1, "donor attention outside a scheduled step")
            pos = kwargs["positions"] if "positions" in kwargs else args[0]
            require(self.active is None and torch.equal(pos,torch.arange(len(self.ids),device=pos.device)),
                    "B source did not use its own native coordinates")
            self.active = dict(depth=depth,pos=pos,rotary=module.rotary_emb,rotated=False)
            if depth == 1:
                self.steps[-1]["logical_positions"] = pos.detach().cpu().tolist()
        return check

    def capture(self, depth):
        def observe(module, args, out):
            require(len(args) == 3 and depth == len(self.layers) + 1 and self.active
                    and self.active["depth"] == depth and self.active["rotated"], "B capture order or source RoPE")
            _, k, v = args
            binding = self.req["binding"]
            span = slice(binding.start, binding.end)
            heads, width = (2, 512) if depth % 6 == 0 else (8, 256)
            require(k.shape == v.shape == (len(self.ids), heads * width)
                    and k.dtype == v.dtype == torch.bfloat16, "B capture geometry")
            self.layers[depth] = tuple(t[span].reshape(-1, heads, width).detach().cpu().contiguous()
                                       for t in (k, v))
            self.steps[-1]["depths"].append(depth)
            self.active = None
        return observe

    def positions(self, depth):
        def place(module, args, kwargs):
            require(len(self.steps) == self.finished_steps + 1, "receiver attention outside a scheduled step")
            require(self.active is None and depth == len(self.steps[-1]["depths"])+1, "A depth order")
            pos = kwargs["positions"] if "positions" in kwargs else args[0]
            step = self.steps[-1]
            require(torch.equal(pos, torch.arange(step["start"], step["end"], device=pos.device)),
                    "scheduled positions differ from actual model positions")
            logical = receiver_query_positions(pos, self.step_layout)
            if depth == 1:
                step["logical_positions"] = logical.detach().cpu().tolist()
            self.active = dict(depth=depth, pos=logical, rotated=False, result=None, rotary=module.rotary_emb)
            if "positions" in kwargs:
                return args, {**kwargs, "positions": logical}
            return (logical, *args[1:]), kwargs
        return place

    def rotated(self, module, args):
        a = self.active
        require(a and module is a["rotary"] and not a["rotated"] and torch.equal(args[0], a["pos"]),
                "RoPE did not consume the registered coordinates")
        a["rotated"] = True

    def attention(self, depth, host):
        def replace_output(module, args, out):
            a = self.active
            require(a and a["depth"] == depth and a["rotated"] and a["result"] is None, "missing original RoPE")
            q, k, v = args
            n = len(a["pos"])
            require(out.shape == q.shape == (n, host.num_heads * host.head_dim), "attention return shape")
            k, v = (x.reshape(n, host.num_kv_heads, host.head_dim).detach() for x in (k, v))
            old = self.local.get(depth)
            if old is not None:
                k, v = torch.cat((old.key, k)), torch.cat((old.value, v))
            local = EventKV(k.contiguous().clone() if old is None else k,
                            v.contiguous().clone() if old is None else v,
                            self.step_layout.local_positions(q.device))
            self.local[depth] = local
            captured = {m.binding.ref: m.borrow()[depth] for m in self.mounts}
            joint = attend_queries(depth, q.reshape(n, host.num_heads, host.head_dim), local, captured,
                                   self.step_layout, query_positions=a["pos"], rotary=host.rotary_emb,
                                   scale=host.scaling, window=1024 if host.is_sliding else None)
            merged = joint.flatten(1)
            if self.steps[-1]["start"] == 0:
                p = self.step_layout.prefix
                merged = torch.cat((out[:p], merged[p:]))
            a["result"] = merged
            return merged
        return replace_output

    def projection(self, depth):
        def check(module, args):
            a = self.active
            require(a and a["depth"] == depth and a["result"] is not None and args[0] is a["result"],
                    "output projection missed mounted attention")
            self.steps[-1]["depths"].append(depth)
            self.active = None
        return check

    def take(self):
        require(self.worker_uid and self.steps and self.finished_steps == len(self.steps),
                "no complete scheduled request")
        for mount in self.mounts:
            mount.check_live()
        result = dict(worker_uid=self.worker_uid, uid=self.req["uid"], nonce=self.req["nonce"],
                      steps=self.steps, prompt_token_ids=self.ids,
                      consumed_handles=self.req.get("handles", []))
        if self.kind == "capture":
            require(len(self.steps) == 1, "B donor forward count")
            packet = encode_packet(self.req["binding"], [(d, f, t) for d in ALL
                                   for f, t in zip(("K","V"), self.layers[d], strict=True)])
            result.update(payload=packet.payload.obj, sha256=packet.sha256, text_registration=self.req["text_registration"])
        return result
