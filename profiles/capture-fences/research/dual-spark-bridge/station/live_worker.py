"""Live TP1 worker extension. Native registration, staging and CUDA readback stay in DuplexWorker."""
from contextlib import ExitStack
from dataclasses import asdict
from time import monotonic_ns

import torch

import relocate
import ring_attention
from model.payload import require
from model.runtime import check_module, topology
from model.worker import DuplexWorker
from native_attention import EventKV
from ring_attention import Layout, attend_queries, receiver_query_positions

RING_SHA = "637ff4bb556b117d794f9bd24691d63c7479e90633167828e3314c34cb9ec89e"
RELOCATE_SHA = "814346237186815ecdbd648158ad9ac9fb697ac042eb9e42f78eaad043372704"


class MountedGeneration:
    """Keep each layer's real post-RoPE local K and normalized V for this one decoder request."""
    def __init__(self, worker, data, mount):
        check_module(ring_attention, RING_SHA)
        check_module(relocate, RELOCATE_SHA)
        require(ring_attention.ABI_VERSION == "galatea.native-ring/1", "different ring ABI")
        self.runner = worker.model_runner
        self.mount = mount
        self.handle = data["handle"]
        self.uid, self.nonce = data["client_uid"], data["nonce"]
        self.limit, self.ids = data["max_tokens"], data["prompt_ids"]
        self.prefix = data["prefix"]
        self.inner = worker._pilot_capture.model.language_model.model
        self.worker_uid = None
        self.depth = self.computed = self.steps = 0
        self.decode_inputs = []
        self.layers = {}
        self.projection = None
        self.rotated = self.invalidated = False
        self.stack = ExitStack()
        self.history = {}
        b = mount.binding
        require(b.layout == "event30" and asdict(b.ref) == data["ref"] and mount.digest == data["payload_sha256"]
                and b.donor_nonce != self.nonce, "different registered event30 mount")
        require(self.prefix == 3 and self.ids[:3] == [2, 105, 2364] and self.prefix < len(self.ids)
                and 1 < self.limit and len(self.ids) + self.limit + b.end - b.start
                <= self.runner.vllm_config.model_config.max_model_len, "dialogue outside the rotary budget")
        self.sources = [(b.ref, b.start, b.end)]
        self.donors = mount.borrow()
        topology(self.inner)
        self.hosts = [layer.self_attn for layer in self.inner.layers]
        try:
            # vLLM's eager language model bypasses nn.Module.__call__. Bind the
            # scheduled step at the first and last native Gemma attention calls.
            self.stack.callback(self.hosts[0].register_forward_pre_hook(self.begin, prepend=True, with_kwargs=True).remove)
            for rotary in {id(h.rotary_emb): h.rotary_emb for h in self.hosts}.values():
                self.stack.callback(rotary.register_forward_pre_hook(self.rotary).remove)
            for depth, host in enumerate(self.hosts, 1):
                self.stack.callback(host.register_forward_pre_hook(self.positions_for, with_kwargs=True).remove)
                self.stack.callback(host.attn.register_forward_hook(self.attention(depth, host)).remove)
                self.stack.callback(host.o_proj.register_forward_pre_hook(self.consume(depth)).remove)
            self.stack.callback(self.hosts[-1].register_forward_hook(self.end).remove)
        except BaseException:
            self.close()
            raise

    def close(self):
        self.stack.close()
        self.history.clear()
        self.donors = {}
        self.projection = None
        return dict(local_layers=len(self.history), borrowed_layers=len(self.donors))

    def invalidate(self):
        self.invalidated = True
        self.close()

    def live(self):
        try:
            self.mount.check_live()
        except (KeyError, ValueError, RuntimeError):
            # Normal expiry/retraction must not kill the resident vLLM process. Clear every
            # hook and dependency. finish() will refuse any output racing the host abort.
            self.invalidate()
        return not self.invalidated

    def begin(self, module, args, kwargs):
        if not self.live():
            return
        uids = list(self.runner.input_batch.req_ids)
        require(len(uids) == 1 and (uids[0] == self.uid or uids[0].startswith(self.uid + "-"))
                and self.worker_uid in (None, uids[0]), "different scheduled request")
        self.worker_uid = uids[0]
        req = self.runner.requests[self.worker_uid]
        require(list(req.prompt_token_ids) == self.ids and req.sampling_params.max_tokens == self.limit
                and (req.sampling_params.extra_args or {}).get("live_nonce") == self.nonce,
                "scheduled prompt, nonce or token limit changed")
        pos = kwargs["positions"] if "positions" in kwargs else args[0]
        size = 1 if self.steps else len(self.ids)
        require(self.depth == 0 and self.steps < self.limit
                and list(map(int, self.runner.query_start_loc.np[:2])) == [0, size]
                and int(self.runner.input_batch.num_computed_tokens_cpu[0]) == self.computed
                and pos.dtype == torch.int64
                and torch.equal(pos, torch.arange(self.computed, self.computed + size, device=pos.device)),
                "unexpected scheduler positions, partial prefill or resumed cache")
        seen = self.runner.input_ids.gpu[:size].tolist()
        if self.steps:
            self.decode_inputs.append(int(seen[0]))
        else:
            require(seen == self.ids, "actual physical prompt differs from admitted words")
        self.layout = Layout.ordered(self.computed + size, self.sources, prefix=self.prefix)
        self.positions = self.layout.local_positions(pos.device)
        self.queries = receiver_query_positions(pos, self.layout)
        self.physical = pos
        require(torch.equal(self.queries, self.positions[-size:]), "different query and local KV coordinates")

    def positions_for(self, host, args, kwargs=None):
        # PyTorch may already have queued this callback when begin() removes
        # its handle and with_kwargs flag. That final call receives only args.
        if self.invalidated:
            return None
        require(kwargs is not None, "live attention hook lost keyword registration")
        pos = kwargs["positions"] if "positions" in kwargs else args[0]
        require(host is self.hosts[self.depth] and not self.rotated and torch.equal(pos, self.physical),
                "wrong attention layer or physical positions")
        if "positions" in kwargs:
            return args, dict(kwargs, positions=self.queries)
        return (self.queries, *args[1:]), kwargs

    def rotary(self, module, args):
        require(not self.rotated and module is self.hosts[self.depth].rotary_emb and len(args) == 3
                and torch.equal(args[0], self.queries), "native RoPE used different query positions")
        self.rotated = True

    def attention(self, depth, host):
        def replace(module, args, out):
            if not self.live():
                return None
            require(depth == self.depth + 1 and self.rotated and self.projection is None and len(args) == 3,
                    "different attention order")
            q, k, v = args
            n = len(self.queries)
            require(q.shape == out.shape == (n, host.num_heads * host.head_dim)
                    and k.shape == v.shape == (n, host.num_kv_heads * host.head_dim)
                    and out.dtype == q.dtype == k.dtype == v.dtype == torch.bfloat16, "different TP1 geometry")
            query = q.reshape(n, host.num_heads, host.head_dim)
            key = k.reshape(n, host.num_kv_heads, host.head_dim)
            value = v.reshape_as(key)
            if self.steps:
                before = self.history[depth]
                key = torch.cat((before.key, key))
                value = torch.cat((before.value, value))
            else:
                key, value = key.detach().clone(), value.detach().clone()
            local = EventKV(key, value, self.positions)
            self.history[depth] = local
            source = self.donors[depth]
            if source.key.is_cuda:
                stream = torch.cuda.current_stream(source.key.device)
                for tensor in (source.key, source.value, source.positions):
                    tensor.record_stream(stream)
            joined = attend_queries(depth, query, local, {self.mount.binding.ref: source}, self.layout,
                                    query_positions=self.queries, rotary=host.rotary_emb, scale=host.scaling,
                                    window=1024 if host.is_sliding else None).reshape_as(out)
            # The signed ring_prefill retains vLLM's exact O inputs for the three rows preceding every donor.
            self.projection = joined if self.steps else torch.cat((out[:self.prefix], joined[self.prefix:]))
            return self.projection
        return replace

    def consume(self, depth):
        def observed(module, args):
            require(self.projection is not None and len(args) == 1 and args[0] is self.projection,
                    "original output projection bypassed mounted attention")
            self.projection = None
            self.rotated = False
            self.depth = depth
            self.layers[depth] = self.layers.get(depth, 0) + 1
        return observed

    def end(self, module, args, result):
        require(self.depth == 30 and self.projection is None, "incomplete forward")
        if self.live():
            self.computed += len(self.queries)
            self.steps += 1
            self.depth = 0

    def receipt(self):
        require(self.live() and self.steps > 0 and self.depth == 0 and len(self.layers) == 30
                and all(v == self.steps for v in self.layers.values()), "missing live projection evidence")
        return dict(client_uid=self.uid, worker_uid=self.worker_uid, nonce=self.nonce, ref=asdict(self.mount.binding.ref),
                    payload_sha256=self.mount.digest, forwards=self.steps, decode_inputs=self.decode_inputs,
                    projection_reads=self.layers)


class LiveWorker(DuplexWorker):
    """Named collective RPC on the resident initialized for the posterior window."""
    def native_live(self, action, data):
        state = self._duplex
        with state.control:
            current = getattr(self, "_live_generation", None)
            if action == "retired":
                uid, nonce = data["client_uid"], data["nonce"]
                require((uid, nonce) == getattr(self, "_live_id", None) and current is None,
                        "different retirement identity or request hooks have not been released")
                batch = self.model_runner.input_batch
                requests = self.model_runner.requests
                scheduled = set(batch.req_ids).union(batch.req_id_to_index, requests)
                live_ids = {u for u in scheduled if u is not None and (u == uid or u.startswith(uid + "-"))}
                blocks = sum(len(group) for u in live_ids if u in requests for group in requests[u].block_ids)
                disposed = self._live_disposal
                require(disposed is not None and not any(disposed.values()), "worker still holds local layer caches")
                if not live_ids:
                    # A host abort and a closed client generator alone do not prove GPU work has drained.
                    torch.cuda.synchronize(self.model_runner.device)
                    self._live_released = True
                return dict(client_uid=uid, nonce=nonce, remaining=len(live_ids), request_block_ids=blocks, **disposed,
                            cuda_drained=not live_ids, observed_ns=monotonic_ns())
            if action == "arm":
                require(state.pending is None and current is None and self._pilot_capture.active is None
                        and getattr(self, "_live_released", True),
                        "worker already has an armed request")
                nonce = data["nonce"]
                require(nonce not in state.nonces and data["client_uid"] and nonce, "duplicate live request")
                state.nonces.add(nonce)
                self._live_id = data["client_uid"], nonce
                self._live_released = False
                self._live_disposal = None
                self._live_generation = MountedGeneration(self, data, state.mounts[data["handle"]])
                return True
            if action == "discard" and current is None:
                return True
            require(current is not None and (data["client_uid"], data["nonce"]) == (current.uid, current.nonce)
                    and action in ("finish", "discard"), "different active request")
            try:
                return current.receipt() if action == "finish" else True
            finally:
                self._live_disposal = current.close()
                self._live_generation = None

    def native_duplex(self, action, data):
        current = getattr(self, "_live_generation", None)
        if action in ("arm_capture", "arm_receive") and not getattr(self, "_live_released", True):
            raise ValueError("dialogue request still owns this engine")
        if current is not None:
            if action == "detach":
                current.invalidate()
                self._live_generation = None
            elif ((action == "discard" and data["handle"] == current.handle)
                  or (action == "retract" and data["ref"] == asdict(current.mount.binding.ref)
                      and data.get("layout") in (None, "event30"))):
                current.invalidate()
        return DuplexWorker.native_duplex(self, action, data)
