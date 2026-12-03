"""One V1 request at a time: retain the original pilot prefill, then allow ordinary KV decode."""
import hashlib
import os
from pathlib import Path
from uuid import UUID

import torch

import pilot_worker
from pilot_inputs import require
from pilot_worker import PilotWorker, cpu, same


class ContentWorker:
    def content_probe(self, action, data):
        if action == "attach":
            identity = PilotWorker.gemma_pilot(self, action, data)
            probe = self._pilot_capture
            model = probe.model
            compute = model.compute_logits  # Already wrapped by the signed prefill observer.
            self._content_request = None

            # PilotObserver binds the full prefill embeddings/positions to its forward.
            # For decode the MM runner may pass either IDs or embeddings into forward.
            embed = model.embed_input_ids
            pending_embed = pending_hidden = None

            def embeddings(input_ids, *args, **kwargs):
                nonlocal pending_embed
                out = embed(input_ids, *args, **kwargs)
                if self._content_request is not None and probe.active is None:
                    require(pending_embed is None and input_ids.numel() == 1
                            and input_ids.dtype in (torch.int32, torch.int64), "unexpected decode embedding batch")
                    pending_embed = (int(input_ids.item()), out.detach().clone())
                return out

            def decoded(module, args, kwargs, out):
                nonlocal pending_embed, pending_hidden
                state = self._content_request
                if state is None or probe.active is not None:
                    return
                runner = probe.runner
                ids = kwargs["input_ids"] if "input_ids" in kwargs else (args[0] if args else None)
                pos = kwargs["positions"] if "positions" in kwargs else args[1]
                emb = kwargs["inputs_embeds"] if "inputs_embeds" in kwargs else (args[3] if len(args) > 3 else None)
                require(pending_hidden is None and pos.numel() == 1 and pos.dtype in (torch.int32, torch.int64)
                        and out.ndim == 2 and out.shape[0] == 1, "unexpected decode forward")
                position = int(pos.item())
                require(list(runner.input_batch.req_ids) == [state["fields"]["batch"]["uid"]]
                        and list(map(int, runner.query_start_loc.np[:2])) == [0, 1]
                        and int(runner.input_batch.num_computed_tokens_cpu[0]) == position
                        and position == state["step_positions"][-1] + 1, "different decode batch or position")
                if emb is not None:
                    require(pending_embed is not None and same(pending_embed[1], emb),
                            "decode embeddings differ from executing forward")
                if ids is not None:
                    require(ids.numel() == 1 and ids.dtype in (torch.int32, torch.int64), "invalid decode input IDs")
                    token = int(ids.item())
                    require(pending_embed is None or pending_embed[0] == token, "different embedded decode token")
                else:
                    require(emb is not None and pending_embed is not None, "no observed decode input")
                    token = pending_embed[0]
                require(token == state["greedy_ids"][-1] and token not in state["stop_token_ids"],
                        "different previous decode token or decode after stop")
                pending_embed = None
                pending_hidden = out.detach().clone()
                state["step_input_ids"].append(token)
                state["step_positions"].append(position)

            model.embed_input_ids = embeddings
            probe.stack.callback(setattr, model, "embed_input_ids", embed)
            probe.stack.callback(model.register_forward_hook(decoded, with_kwargs=True).remove)

            def logits(hidden_states):
                nonlocal pending_hidden
                final = compute(hidden_states)
                state = self._content_request
                if state is not None:
                    runner = probe.runner
                    uids = list(runner.input_batch.req_ids)
                    require(len(uids) == 1 and uids[0] == state["fields"]["batch"]["uid"]
                            and runner.requests[uids[0]].sampling_params.extra_args["gemma_pilot"] == state["nonce"]
                            and final.shape == (1, 262144), "different request or sampled vocabulary")
                    if probe.active is not None:
                        fields = state["fields"]
                        state["step_input_ids"].append(int(fields["embed_ids"][-1]))
                        state["step_positions"].append(int(fields["position_ids"][-1]))
                    else:
                        require(pending_hidden is not None and same(pending_hidden, hidden_states),
                                "decode logits did not consume the observed forward")
                        pending_hidden = None
                    state["greedy_ids"].append(int(final[0].argmax()))
                    if probe.active is not None:
                        if state["choice"]:
                            state["fields"]["final_logits"] = cpu(final)
                        # The original hooks require an exclusive full prefill. Decode uses
                        # the same request and KV cache, but must not overwrite that witness.
                        probe.active = None
                return final

            model.compute_logits = logits
            probe.stack.callback(setattr, model, "compute_logits", compute)
            prop = torch.cuda.get_device_properties(torch.cuda.current_device())
            board_uuid = str(UUID(str(prop.uuid).lower().removeprefix("gpu-")))
            return {**identity, "process_id": os.getpid(), "uuid_sha256": hashlib.sha256(board_uuid.encode()).hexdigest(),
                    "extension_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    "pilot_worker_sha256": hashlib.sha256(Path(pilot_worker.__file__).read_bytes()).hexdigest()}
        if action == "arm":
            require(self._content_request is None, "previous request is unsettled")
            PilotWorker.gemma_pilot(self, action, data)
            state = self._pilot_capture.active
            state.update(choice=data["choice"], stop_token_ids=data["stop_token_ids"],
                         greedy_ids=[], step_input_ids=[], step_positions=[])
            self._content_request = state
            return True
        if action == "take":
            require(self._content_request is not None, "no content request")
            self._pilot_capture.active = self._content_request
            self._content_request = None
        return PilotWorker.gemma_pilot(self, action, data)
