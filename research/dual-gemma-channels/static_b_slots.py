"""Fixed-address serving inputs for one batch-of-one B receiver on one dispatch stream.

Core still owns permission and the successful-consumption ledger in SlotExchange. The caller stages
one granted read before each execution. The subject of capture is evaluate(), not publish or commit.
"""
from threading import Lock

import torch

from channels import Event, receiver_dispatch_lock
from pilot_worker import tensor_sha


class ModelBinding:
    """Hold the live tensors and verify their layout before replaying their captured addresses."""

    def __init__(self, adapter, receiver):
        self.models = (adapter, getattr(receiver, "network", receiver))
        self.modules = tuple(self._modules())
        self.tensors = tuple(self._tensors())
        self.layout = tuple(self._layout(tensor) for _, tensor in self.tensors)

    def _modules(self):
        for model in self.models:
            for name, module in model.named_modules():
                yield name, module, module.training

    def _tensors(self):
        for model in self.models:
            yield from model.named_parameters()
            yield from model.named_buffers()

    @staticmethod
    def _layout(tensor):
        return (tensor.data_ptr(), tensor.dtype, tensor.device, tuple(tensor.shape), tensor.stride())

    def verify(self):
        modules = tuple(self._modules())
        tensors = tuple(self._tensors())
        if len(modules) == len(self.modules) and len(tensors) == len(self.tensors):
            same_modules = all(a == b and x is y and t == u for (a,x,t), (b,y,u) in zip(modules,self.modules))
            same_tensors = all(a == b and x is y and self._layout(x) == layout
                               for (a,x), (b,y), layout in zip(tensors,self.tensors,self.layout))
            if same_modules and same_tensors:
                return
        raise RuntimeError("captured model storage or execution mode changed; capture a new bucket")


class StaticBSlots:
    def __init__(self, width, device, *, capacity=64, temporal=False):
        if type(capacity) is not int or not 1 <= capacity <= 64 or width <= 0:
            raise ValueError("invalid external-slot geometry")
        self.capacity = capacity
        self.data = torch.zeros((2, capacity, width), dtype=torch.bfloat16, device=device)
        self.valid = torch.zeros((2, capacity), dtype=torch.bool, device=device)
        self.versions = torch.zeros(2, dtype=torch.int64, device=device)
        self.lags = torch.zeros((2, capacity), dtype=torch.int64, device=device) if temporal else None
        self.selector = torch.zeros(1, dtype=torch.int64, device=device)
        self.ceiling = torch.zeros(5, dtype=torch.float32, device=device)
        self.boundary = torch.zeros((), dtype=torch.int64, device=device)
        self.submit = Lock()
        self.graph = None
        self.bank = 0
        self.stream = torch.cuda.current_stream(self.data.device) if self.data.is_cuda else None

    def _check_stream(self):
        if self.stream is not None and torch.cuda.current_stream(self.data.device) != self.stream:
            raise RuntimeError("stage and consume slots on their registered dispatch stream")

    def _stage(self, wire, version, boundary, caps, lags=None):
        self._check_stream()
        n = wire.shape[1]
        if wire.shape != (1, n, self.data.shape[-1]) or not 1 <= n <= self.capacity:
            raise ValueError("payload exceeds the registered slot bank")
        if not 0 < version <= torch.iinfo(torch.int64).max:
            raise ValueError("version does not fit the registered device field")
        if lags is not None and (self.lags is None or len(lags) != n):
            raise ValueError("temporal source requires its registered age bank")
        bank = self.bank ^ 1
        self.bank = bank
        self.data[bank].zero_()
        self.data[bank, :n].copy_(wire[0])
        self.valid[bank].zero_()
        self.valid[bank, :n].fill_(True)
        if self.lags is not None:
            self.lags[bank].zero_()
            if lags is not None:
                self.lags[bank, :n].copy_(torch.as_tensor(lags, dtype=torch.int64, device=self.data.device))
        self.versions[bank].fill_(version)
        self.boundary.fill_(boundary)
        self.ceiling.copy_(torch.as_tensor(caps, dtype=self.ceiling.dtype))
        self.selector.fill_(bank)

    def evaluate(self, adapter, receiver, ids):
        """Only fixed-shape tensor operations choose the bank, positions, masks and layer ceilings."""
        wire = self.data.index_select(0, self.selector)
        valid = self.valid.index_select(0, self.selector)
        version = self.versions.index_select(0, self.selector)
        positions = (self.boundary - 1).clamp_min(0).expand_as(valid)
        if self.lags is not None:
            positions = positions - self.lags.index_select(0, self.selector)
        event = Event(wire, {int(k): wire for k in adapter.sites}, positions, valid)
        query_allowed = torch.arange(ids.shape[1], device=ids.device)[None] >= self.boundary
        logits = adapter.forward_static(receiver, ids, event, query_allowed, self.ceiling)
        return logits, version

    def _empty_for_capture(self):
        # A bucket may be warmed after an earlier grant has expired or been withdrawn.
        self.data.zero_()
        self.valid.zero_()
        self.versions.zero_()
        if self.lags is not None:
            self.lags.zero_()
        self.selector.zero_()
        self.ceiling.zero_()
        self.boundary.zero_()
        self.bank = 0

    def capture(self, adapter, receiver, sample_ids):
        """Capture once after a warmup on a private stream for this text bucket and receiver.

        Use caller-owned CUDA-graph-capable model operations. An incompatible model raises during
        capture; the current grant, source and read position are revalidated on every real run.
        """
        if not self.data.is_cuda or sample_ids.device != self.data.device or sample_ids.ndim != 2 or sample_ids.shape[0] != 1:
            raise ValueError("capture requires a CUDA text bucket")
        with self.submit, receiver_dispatch_lock(receiver), torch.no_grad():
            self._check_stream()
            if self.graph is not None:
                raise RuntimeError("this bucket already has a captured graph")
            if sample_ids.dtype not in (torch.int32, torch.int64):
                raise ValueError("capture requires integer token ids")
            self._empty_for_capture()
            static_ids = torch.zeros_like(sample_ids)
            prepared = receiver.for_static_bucket(static_ids) if hasattr(receiver, "for_static_bucket") else receiver
            capture_stream = torch.cuda.Stream(device=self.data.device)
            capture_stream.wait_stream(self.stream)
            with torch.cuda.stream(capture_stream):
                self.evaluate(adapter, prepared, static_ids)
            self.stream.wait_stream(capture_stream)
            binding = ModelBinding(adapter, receiver)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=capture_stream):
                outputs = self.evaluate(adapter, prepared, static_ids)
            self.stream.wait_stream(capture_stream)
            binding.verify()
            self.graph = (graph, static_ids, outputs, adapter, receiver, prepared, binding)

    def _evaluate_or_replay(self, adapter, receiver, ids):
        if self.graph is None:
            return self.evaluate(adapter, receiver, ids)
        graph, static_ids, outputs, expected_adapter, expected_receiver, _prepared, binding = self.graph
        if adapter is not expected_adapter or receiver is not expected_receiver:
            raise ValueError("capture belongs to a different receiver")
        if ids.dtype != static_ids.dtype or ids.shape != static_ids.shape:
            raise ValueError("text differs from the captured bucket")
        binding.verify()
        if hasattr(_prepared, "validate_tokens"):
            _prepared.validate_tokens(ids)
        static_ids.copy_(ids)
        graph.replay()
        return outputs

    def run(self, exchange, grant_for, clock, uid, adapter, receiver, ids, boundary):
        """Read once, check the consumed version after completion and reconcile with Core."""
        if ids.ndim != 2 or ids.shape[0] != 1 or not 0 <= boundary < ids.shape[1] or ids.device != self.data.device:
            raise ValueError("one registered text request on the receiver device is required")
        with self.submit, receiver_dispatch_lock(receiver), torch.no_grad():
            self._check_stream()
            grant = grant_for()
            read, wire, reason = exchange.acquire(grant, clock())
            if read is not None:
                try:
                    self._stage(wire, read.handle.version, boundary, grant.caps, getattr(read.handle, "lags", None))
                    logits, version = self._evaluate_or_replay(adapter, receiver, ids)
                    seen = int(version.item())
                    # Captured output storage can be reused on the next replay. Own the committed row.
                    row = logits[0, -1].clone()
                    observed = tensor_sha(self.data[self.bank, :wire.shape[1]])
                    physical = {"stock": False, "wire_sha256": observed, "caps": list(grant.caps),
                                "sites": [int(k)+1 for k, cap in zip(adapter.sites, grant.caps, strict=True) if cap],
                                "first_affected": boundary, "read_position": ids.shape[1]-1}
                    if self.lags is not None:
                        physical["slot_lags"] = self.lags[self.bank, :wire.shape[1]].tolist()
                    current = grant_for()
                    finished_at = clock()
                except BaseException:
                    exchange.abort(read)
                    raise
                finally:
                    if self.lags is not None:
                        # A temporal grant is per read. Wipe transient device copies on its dispatch stream.
                        self.data[self.bank].zero_()
                        self.valid[self.bank].zero_()
                        self.lags[self.bank].zero_()
                        self.versions[self.bank].zero_()
                        if self.graph is not None:
                            for output in self.graph[2]:
                                output.zero_()
                        if getattr(receiver, "hidden", None) is not None:
                            receiver.hidden = None
                result = exchange.finish(read, current, finished_at, uid, physical,
                                         completed=seen == read.handle.version)
                if result["commit"]:
                    return row, result
                reason = result["reason"]
            row = receiver(input_ids=ids, use_cache=False).logits[0,-1]
            return row, {"commit": True, "source": None, "reason": reason}
