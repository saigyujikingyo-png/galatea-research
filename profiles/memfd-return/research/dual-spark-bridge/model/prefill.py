"""Worker-local request identity and allocator lifetime at the original Gemma call sites."""
from collections.abc import Mapping
import os
import struct
from time import monotonic_ns

import torch

from .payload import require, sha


def token_digest(ids):
    return sha(struct.pack(f"<{len(ids)}I", *ids))


def worker_matches(client, worker):
    return isinstance(worker, str) and (worker == client or
            worker.startswith(client + "-") and len(worker) > len(client) + 1)


def current_stream(device):
    return torch.cuda.current_stream(device) if device.type == "cuda" else None


def stream_id(stream):
    return int(stream.cuda_stream) if stream is not None else None


class PhysicalPrefill:
    def __init__(self, runner, probe, ids, nonce, client, active, mount):
        self.runner, self.probe, self.ids = runner, probe, ids
        self.nonce, self.client, self.active = nonce, client, active
        self.admission = self.first_qkv = self.device = None
        self.donors = GuardedDonors(mount, self) if mount is not None else None

    def scheduled(self):
        require(self.active(), "prefill owner changed")
        batch = self.runner.input_batch
        scheduled = list(batch.req_ids)
        require(len(scheduled) == 1 and (self.client is None or worker_matches(self.client, scheduled[0])), "nonexclusive or foreign scheduled UID")
        uid = scheduled[0]
        params = self.runner.requests[uid].sampling_params
        tags = params.extra_args or {}
        require((self.probe is None or params.n == 1) and params.max_tokens == 1 and
                tags.get("gemma_pilot") == self.nonce and tags.get("native_kv_nonce") == self.nonce,
                "different single-token request or nonce")
        return uid

    def before_attention(self, module, args, kwargs):
        require(self.admission is None, "repeated first physical attention")
        uid = self.scheduled()
        runner, n = self.runner, len(self.ids)
        pos = kwargs.get("positions")
        if pos is None and args:
            pos = args[0]
        require(isinstance(pos, torch.Tensor) and pos.dtype == torch.int64 and pos.shape == (n,)
                and torch.equal(pos, torch.arange(n, device=pos.device)), "noncontiguous actual positions")
        self.device = pos.device
        req = runner.requests[uid]
        bounds = list(map(int, runner.query_start_loc.np[:2]))
        computed = int(runner.input_batch.num_computed_tokens_cpu[0])
        require(list(req.prompt_token_ids) == self.ids and bounds == [0, n] and computed == 0,
                "different, partial or reused physical prefill")
        if self.probe is None:
            # The original standalone five-argument math entry has no station/pilot receipt.
            self.admission = dict(worker_uid=uid, checked_ns=monotonic_ns())
        else:
            require(self.device == torch.device(runner.device) and self.device.type in ("cuda", "cpu"),
                    "first-attention device differs from runner")
            scheduled_tokens = runner.input_ids.gpu[:n]
            embedded = self.probe.active["fields"]["embed_ids"]
            require(scheduled_tokens.device == self.device and scheduled_tokens.shape == embedded.shape == (n,)
                    and scheduled_tokens.dtype in (torch.int32, torch.int64) and embedded.dtype in (torch.int32, torch.int64)
                    and scheduled_tokens.tolist() == self.ids == embedded.tolist(), "actual prefill token IDs differ")
            self.admission = dict(site="layer1.self_attn.pre", client_uid=self.client, worker_uid=uid,
                gemma_pilot=req.sampling_params.extra_args["gemma_pilot"],
                native_kv_nonce=req.sampling_params.extra_args["native_kv_nonce"], n=req.sampling_params.n,
                max_tokens=req.sampling_params.max_tokens, scheduled_requests=len(runner.input_batch.req_ids),
                bounds=bounds, computed=computed, tokens=n, ids_sha256=token_digest(embedded.tolist()),
                positions_sha256=token_digest(pos.tolist()), device=str(self.device), worker_pid=os.getpid(),
                device_uuid=str(torch.cuda.get_device_properties(self.device).uuid) if self.device.type == "cuda" else None,
                clock="monotonic_ns", checked_ns=monotonic_ns())
        if self.donors is not None:
            self.donors.register_before_qkv()

    def before_qkv(self, module, args):
        require(self.first_qkv is None and self.admission and self.scheduled() == self.admission["worker_uid"],
                "first QKV missing admission or repeated")
        require(args and isinstance(args[0], torch.Tensor) and args[0].device == self.device, "physical QKV device")
        stream = stream_id(current_stream(self.device))
        if self.donors is not None:
            self.donors.mount.check_live()
            require(self.donors.prior is not None and self.donors.prior["stream"] == stream,
                    "missing registration on first QKV stream")
        self.first_qkv = dict(site="layer1.qkv_proj.pre", ns=monotonic_ns(), device=str(args[0].device), stream=stream)

    def in_use(self):
        require(self.admission and self.first_qkv and self.scheduled() == self.admission["worker_uid"],
                "use without this request's first attention and QKV")
        require(self.admission["checked_ns"] <= self.first_qkv["ns"], "first-QKV clock order")

    def receipt(self, actual_uid, terminal=None):
        require(self.probe is not None and self.client is not None and self.active(),
                "station receipt requires its armed worker")
        require(self.admission and self.first_qkv and actual_uid == self.admission["worker_uid"] and
                self.admission["checked_ns"] <= self.first_qkv["ns"], "incomplete prefill receipt or different UID")
        if terminal is not None:
            require(type(terminal) is dict and set(terminal) == {"client_uid","token_id"} and
                    terminal["client_uid"] == self.client and type(terminal["token_id"]) is int and
                    terminal["token_id"] == self.probe.active["fields"]["sampler_argmax"],
                    "terminal response differs from the worker's emission")
        if self.runner.input_batch.req_ids:
            self.in_use()
        else:
            require(terminal is not None and actual_uid not in self.runner.requests,
                    "empty batch without a finished matching request")
        consumer = self.donors.receipt() if self.donors is not None else None
        return dict(version=1, admission=self.admission, first_qkv=self.first_qkv, consumer=consumer)


class GuardedDonors(Mapping):
    """native_attention calls .get(depth). Enumerating the allowed layer numbers exposes no tensor."""
    def __init__(self, mount, request):
        self.mount, self.request = mount, request
        self.depths = mount.binding.depths
        self.prior = self.site = None
        self.reads = []

    def __iter__(self):
        return iter(self.depths)

    def __len__(self):
        return len(self.depths)

    def _register(self, value, device, stream):
        fields = (("raw", value[0]), ("positions", value[1])) if self.mount.binding.layout == "raw5" else (
            ("K", value.key), ("V", value.value), ("positions", value.positions))
        recorded = []
        for name, tensor in fields:
            require(tensor.device == device, "external tensor on another device")
            if stream is not None:
                tensor.record_stream(stream)
                recorded.append(name)
        return dict(fields=[name for name, _ in fields], recorded=recorded)

    def register_before_qkv(self):
        request, mount = self.request, self.mount
        require(self.prior is None and request.admission and request.first_qkv is None, "registration outside first attention")
        with mount.lock:
            mount.check_live()
            require(request.scheduled() == request.admission["worker_uid"], "registration request changed")
            stream = current_stream(request.device)
            rows = [dict(layer=d, **self._register(mount.donors[d], request.device, stream)) for d in self.depths]
            mount.check_live()
            self.prior = dict(site="layer1.self_attn.pre", layout=mount.binding.layout, payload_sha256=mount.digest,
                              device=str(request.device), stream=stream_id(stream), layers=rows, ns=monotonic_ns())

    def at_site(self, depth):
        def actual(module, args, output):
            require(self.site is None and len(args) == 3 and all(isinstance(t, torch.Tensor) for t in args)
                    and args[0].device == args[1].device == args[2].device, "physical donor use site")
            self.site = (depth, args[0].device)
        return actual

    def get(self, depth, default=None):
        # A withdrawn registration can raise KeyError inside check_live. Let that failure propagate.
        return self[depth] if depth in self.depths else default

    def __getitem__(self, depth):
        if depth not in self.depths:
            raise KeyError(depth)
        request, mount = self.request, self.mount
        with mount.lock:
            request.in_use()
            mount.check_live()
            require(self.prior is not None and self.site == (depth, request.device) and
                    len(self.reads) < len(self.depths) and self.depths[len(self.reads)] == depth, "unregistered donor use")
            stream = current_stream(request.device)
            value = mount.donors[depth]
            record = self._register(value, request.device, stream)
            request.in_use()
            mount.check_live()
            self.reads.append(dict(layer=depth, device=str(request.device), stream=stream_id(stream),
                                   ns=monotonic_ns(), **record))
            self.site = None
            return value

    def receipt(self):
        self.mount.check_live()
        require(self.prior is not None and self.site is None and [r["layer"] for r in self.reads] == list(self.depths),
                "missing actual donor use")
        return dict(before_qkv=self.prior, reads=self.reads)
