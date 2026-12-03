"""Single-token, native pre-sampler readout for the prospective ordinary-dialogue panel."""
from pathlib import Path
import os
import sys

import torch

from public_runner.donors import worker_booking
from public_runner.hooks import RequestHooks
from public_runner.worker import PublicWorker
from ring_inputs import canonical, digest
from ring_prefill import ring_prefill

from .admission import open_scope
from .inputs import ARMS, require, uid


class K20Read(RequestHooks):
    def __init__(self, worker, request, mounts, layout, cursor):
        super().__init__(worker, request, mounts, layout)
        self.model = worker._pilot_capture.model
        self.cursor = cursor
        self.last_hidden = None
        self.native = None

    def install(self):
        super().install()
        self.stack.callback(self.model.register_forward_hook(self.observe_last).remove)
        processor = self.model.language_model.logits_processor
        self.stack.callback(processor.register_forward_hook(self.observe_logits, with_kwargs=True).remove)

    def install_ring(self):
        # A populated single-token prefill uses the frozen science implementation. With no
        # donors the native attention and positions pass through, observed at the same sites.
        hosts = [layer.self_attn for layer in self.inner.layers]
        if self.mounts:
            captures = {m.binding.ref: m.borrow() for m in self.mounts}
            self.stack.enter_context(ring_prefill(self.inner, self.runner, ids=self.ids, nonce=self.req["nonce"],
                                                  layout=self.layout, captures=captures))
        for rotary in {id(h.rotary_emb): h.rotary_emb for h in hosts}.values():
            self.stack.callback(rotary.register_forward_pre_hook(self.rotated).remove)
        for depth, host in enumerate(hosts, 1):
            self.stack.callback(host.register_forward_pre_hook(self.observe_positions(depth), with_kwargs=True).remove)
            self.stack.callback(host.attn.register_forward_hook(self.observe_attention).remove)
            self.stack.callback(host.o_proj.register_forward_pre_hook(self.projection(depth)).remove)

    def observe_positions(self, depth):
        def observe(host, args, kwargs):
            pos = kwargs["positions"] if "positions" in kwargs else args[0]
            require(self.active is None and depth == len(self.steps[-1]["depths"]) + 1
                    and pos.dtype == torch.int64 and torch.equal(pos, self.layout.local_positions(pos.device)),
                    "K20 actual positions or layer order")
            if depth == 1:
                self.steps[-1]["logical_positions"] = pos.detach().cpu().tolist()
            self.active = dict(depth=depth, pos=pos, rotary=host.rotary_emb, rotated=False, result=None)
        return observe

    def observe_attention(self, module, args, output):
        require(self.active is not None and self.active["rotated"] and self.active["result"] is None,
                "K20 did not observe the native attention site")
        self.active["result"] = output

    def begin(self, module, args, kwargs):
        super().begin(module, args, kwargs)
        request = self.runner.requests[self.worker_uid]
        sampling = request.sampling_params
        require(sampling.n == 1 and sampling.temperature == 0 and not sampling.ignore_eos
                and not sampling.stop_token_ids and not request.mm_features and request.prompt_embeds is None,
                "unexpected K20 receiver sampling or non-text input")

    def observe_last(self, module, args, output):
        require(self.last_hidden is None and self.worker_uid and len(self.steps) == 1
                and self.steps[0]["physical_token_ids"] == self.ids
                and isinstance(output, torch.Tensor) and output.shape == (len(self.ids), 2816),
                "expected the complete scheduled K20 prefill")
        self.last_hidden = output[-1:].detach().clone()

    def observe_logits(self, module, args, kwargs, output):
        hidden = kwargs.get("hidden_states") if "hidden_states" in kwargs else args[1]
        head = kwargs["lm_head"] if "lm_head" in kwargs else args[0]
        require(head is self.model.language_model.lm_head
                and self.native is None and self.last_hidden is not None and isinstance(hidden, torch.Tensor)
                and hidden.dtype == self.last_hidden.dtype and torch.equal(hidden, self.last_hidden),
                "native logits did not receive the scheduled final hidden row")
        require(isinstance(output, torch.Tensor) and output.shape == (1, 262144)
                and output.dtype in (torch.bfloat16, torch.float16, torch.float32),
                "expected one complete native vocabulary")
        # Gemma can modify the processor return in-place after this hook. Save its bytes now.
        self.native = output.detach().to(device="cpu", copy=True).contiguous()

    def take(self):
        result = super().take()
        tensor = self.native
        require(tensor is not None and self.cursor.pending == self.req["uid"], "missing K20 native output")
        raw = tensor.view(torch.uint8).numpy().tobytes()
        descriptor = dict(dtype=str(tensor.dtype), shape=list(tensor.shape), elements=tensor.numel(),
                          nbytes=len(raw), byteorder=sys.byteorder, sha256=digest(raw))
        # Normal context exit validates that the frozen ring reached all thirty original O projections.
        self.stack.close()
        mode = "native" if self.kind == "plain" else "mounted_prefill" if self.mounts else "empty_native"
        hidden = self.last_hidden.detach().to("cpu").contiguous().view(torch.uint8).numpy().tobytes()
        result.update(native_logits=raw, vocabulary={"native_logits": descriptor}, readout=dict(
            attention_path=mode, model_output="Gemma4ForConditionalGeneration.forward",
            raw_column="language_model.logits_processor", final_hidden_sha256=digest(hidden),
            final_hidden_shape=list(self.last_hidden.shape), final_hidden_dtype=str(self.last_hidden.dtype)))
        self.cursor.returned += 1
        self.cursor.pending = None
        return result

    def close(self):
        try:
            # An abort before the last O is expected. Unwind the science context with the exception.
            exc = RuntimeError("K20 request closed before take")
            self.stack.__exit__(type(exc), exc, None)
        finally:
            super().close()
            self.last_hidden = self.native = None


class K20Queries:
    def __init__(self, ticket, panel):
        self.ticket = ticket
        self.panel = panel
        self.rows = [(arm, question) for arm in ARMS for question in panel.inputs]
        self.returned = 0
        self.pending = None

    @property
    def complete(self):
        return self.pending is None and self.returned == len(self.rows)

    def arm(self, worker, data, mounts, layout):
        require(self.pending is None and self.returned < len(self.rows), "K20 read already claimed or exhausted")
        arm, question = self.rows[self.returned]
        identity = uid(self.ticket, arm, question["qid"])
        count = {"ring_0": 0, "ring_1": 1, "ring_16": 16}.get(arm)
        expected_layout = None if count is None else self.panel.layout(question, count)
        expected_refs = [] if expected_layout is None else [span.ref for span in expected_layout.events]
        handles = data.get("handles", [])
        base = worker._duplex
        require(set(base.mounts) == set(handles) and len(handles) == len(expected_refs)
                and set(base.registrations) == {("event30", ref) for ref in expected_refs}
                and all(m.state == "active" for m in mounts), "actual K20 worker occupancy differs")
        require(data["uid"] == identity and data["nonce"] == digest(canonical([data["session"], identity]))[:32]
                and data["limit"] == 1 and data.get("full_vocabulary") is True and data["ids"] == question["input_ids"]
                and all(type(token) is int for token in data["ids"]) and (count is not None or not data.get("spans"))
                and data["kind"] == ("plain" if count is None else "ring") and layout == expected_layout
                and [mount.binding.ref for mount in mounts] == expected_refs,
                "K20 request differs from its ordered prompt, occupancy or read point")
        self.pending = identity
        return K20Read(worker, data, mounts, layout, self)


class K20Worker(PublicWorker):
    def _public_cursors(self, session):
        require(not self._public_spent, "K20 has one independently booked worker scope")
        role, issue, job = worker_booking()
        path = job / "k20-allocation.json"
        require(path.is_file() and not path.is_symlink(), "missing local K20 allocation")
        raw = path.read_bytes()
        donors = open_scope(issue, raw, role, session)

        from .target import MODEL, prepare_board
        bundle = Path(os.environ["DUPLEX_ISSUE"]).parent
        config = self.model_runner.vllm_config.model_config
        require(config.model == config.tokenizer == str(MODEL), "K20 must use the executing mounted model and tokenizer")
        panel, book, _ = prepare_board(bundle, issue, tokenizer=Path(config.model))
        require(raw == book, "worker job allocation differs from signed bundle")
        queries = K20Queries(issue["ticket"], panel) if role == "A" else None
        return donors, queries
