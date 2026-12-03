"""Single-worker RPC extension for the eight first-block diagnostic requests."""

from contextlib import ExitStack
import hashlib
import io
import json
from pathlib import Path

import torch
from trace_first_block import BlockTrace
from trace_plan import plan


def _sha(t):
    return hashlib.sha256(
        t.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes()
    ).hexdigest()


class TraceWorker:
    def native_trace(self, action, data):
        import pilot_worker
        from vllm.model_executor.models import gemma4

        pilot = pilot_worker.PilotWorker.gemma_pilot
        if action == "attach":
            if hasattr(self, "_first_block_trace"):
                raise ValueError("trace already attached")
            if (
                hashlib.sha256(Path(pilot_worker.__file__).read_bytes()).hexdigest()
                != "908cc256c8d32277ba3b43f8b71df724db4e9b3ef5ef8d52889e4ec44bd14741"
                or hashlib.sha256(Path(gemma4.__file__).read_bytes()).hexdigest()
                != "e3922b9373db89b1aec00b06f4128448056f324e36c9ce7b81927bda04da3a33"
            ):
                raise ValueError(
                    "engine observer or Gemma4 implementation differs from the signed source"
                )
            rows = plan(json.loads(Path(__file__).with_name("wave-inputs.json").read_bytes()))
            identity = pilot(self, "attach", {})
            self._first_block_trace = {"rows": rows, "next": 0, "nonces": set(), "active": None}
            return identity

        state = self._first_block_trace
        if action == "detach":
            if state["active"] is not None:
                state["active"]["stack"].close()
                self._pilot_capture.active = None
            del self._first_block_trace
            return pilot(self, "detach", {})
        if action == "take":
            return self._take_first_block(state)
        if action != "arm" or state["active"] is not None or state["next"] >= len(state["rows"]):
            raise ValueError("invalid or reused trace step")
        row = state["rows"][state["next"]]
        nonce = data["nonce"]
        if (
            not isinstance(nonce, str)
            or not nonce
            or nonce in state["nonces"]
            or any(data[k] != row[k] for k in ("index", "arm", "source_id", "row_id", "event"))
        ):
            raise ValueError("wrong frozen trace request")
        state["nonces"].add(nonce)
        state["next"] += 1
        stack = ExitStack()
        trace = BlockTrace(n=len(row["ids"]), start=row["start"], end=row["end"], arm=row["arm"])
        active = {"stack": stack, "trace": trace, "row": row, "nonce": nonce, "uid": data["uid"]}
        state["active"] = active
        try:
            pilot(self, "arm", {"nonce": nonce, "kind": "donor"})
            probe = self._pilot_capture
            inner = probe.model.language_model.model

            def actual_input(module, args, kwargs):
                runner = self.model_runner
                uids = list(runner.input_batch.req_ids)
                if len(uids) != 1 or not (
                    uids[0] == active["uid"] or uids[0].startswith(active["uid"] + "-")
                ):
                    raise ValueError("wrong scheduled request")
                req = runner.requests[uids[0]]
                pos = kwargs["positions"] if "positions" in kwargs else args[1]
                if (
                    req.sampling_params.max_tokens != 1
                    or (req.sampling_params.extra_args or {}).get("gemma_pilot") != nonce
                    or list(req.prompt_token_ids) != row["ids"]
                    or list(map(int, runner.query_start_loc.np[:2])) != [0, len(row["ids"])]
                    or int(runner.input_batch.num_computed_tokens_cpu[0]) != 0
                    or not torch.equal(pos, torch.arange(len(row["ids"]), device=pos.device))
                ):
                    raise ValueError("input, nonce, positions or prefix reuse differs")

            stack.callback(inner.register_forward_pre_hook(actual_input, with_kwargs=True).remove)
            if len(inner.layers) != 30:
                raise ValueError("wrong Gemma4 layer count")
            stack.enter_context(trace.install(inner.layers, gemma4))
            original = probe.model.compute_logits

            def sampler(hidden):
                final = original(hidden)
                if "sampler" in active or final.shape != (1, 262144):
                    raise ValueError("unexpected sampler call")
                active["sampler"] = final.detach().to("cpu", copy=True).contiguous()
                return final

            stack.callback(setattr, probe.model, "compute_logits", original)
            probe.model.compute_logits = sampler
            return True
        except BaseException:
            stack.close()
            self._pilot_capture.active = None
            state["active"] = None
            raise

    def _take_first_block(self, state):
        a = state["active"]
        if a is None:
            raise ValueError("no active trace")
        probe = self._pilot_capture
        try:
            p = probe.active["fields"]
            row = a["row"]
            if (
                p["batch"]["bounds"] != [0, len(row["ids"])]
                or p["batch"]["computed"] != 0
                or p["embed_ids"].tolist() != row["ids"]
                or p["sampler_argmax"] != int(a["sampler"].argmax())
                or p["pixels"]["sha256"]
                != "d25592c017453390dbf97d4ffbe353796ed1c292e373a3c5e8e02cddd1420b5a"
            ):
                raise ValueError("physical observer did not see the registered input")
            result = {k: row[k] for k in ("index", "arm", "row_id", "source_id", "event")}
            result.update(
                uid=p["batch"]["uid"],
                nonce=a["nonce"],
                argmax=p["sampler_argmax"],
                last_position=len(row["ids"]) - 1,
                ids_sha256=_sha(p["embed_ids"].to(torch.int64)),
                embeddings_sha256=p["embeddings_sha256"],
                native_logits=p["native_logits"],
                sampler_logits=a["sampler"],
                trace=a["trace"].finish(),
            )
            out = io.BytesIO()
            torch.save(result, out)
            return out.getvalue()
        finally:
            a["stack"].close()
            probe.active = None
            state["active"] = None
