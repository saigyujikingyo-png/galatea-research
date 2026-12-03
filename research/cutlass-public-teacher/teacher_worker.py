"""Observe the exclusive eager V1 batch and completed native expert apply calls."""
from contextlib import ExitStack
from importlib import import_module
from pathlib import Path
from teacher_contract import BACKEND, CLASS, GPU, SOURCE, panel_digest as digest, load_panel, need


class TeacherWorker:
    def teacher_rpc(self, action, data):
        from frozen_recipe import loaded_experts, worker_process
        if action == "attach":
            import torch
            from vllm.model_executor.models.gemma4_mm import Gemma4ForConditionalGeneration
            need(not hasattr(self, "_teacher_rows"), "worker already spent")
            self._teacher_rows = load_panel(Path("/science"))
            model = self.model_runner.get_model()
            need(isinstance(model, Gemma4ForConditionalGeneration) and not getattr(self, "use_v2_model_runner", False),
                 "model or runner")
            gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
            need(str(gpu.uuid).lower().removeprefix("gpu-") == GPU[4:] and (gpu.major,gpu.minor) == (12,1), "worker GPU")
            module, name = CLASS.rsplit(".", 1)
            lib = import_module(module)
            source = digest(Path(lib.__file__).read_bytes())
            need(source == SOURCE, "installed CUTLASS source")
            layers = model.language_model.model.layers
            self._teacher_experts = loaded_experts(layers, getattr(lib,name), BACKEND)
            self._teacher_first = layers[0].self_attn
            self._teacher_active = None
            self._teacher_used = set()
            self._teacher_nonces = set()
            return dict(classes=[type(x).__module__+"."+type(x).__qualname__ for x in self._teacher_experts],
                        backends=[x.experts.routed_experts.quant_method.nvfp4_backend.value for x in layers],
                        process=worker_process(), source=source, gpu=str(gpu.uuid))
        if action == "arm":
            index = len(self._teacher_used)
            need(self._teacher_active is None and data["index"] == index < 10 and data["uid"] not in self._teacher_used
                 and data["nonce"] not in self._teacher_nonces, "foreign, reused or excess request")
            ids = self._teacher_rows[index]["prompt_token_ids"]
            self._teacher_used.add(data["uid"])
            self._teacher_nonces.add(data["nonce"])
            state = dict(uid=data["uid"], nonce=data["nonce"], process=worker_process(), steps=[], worker_uid=None)
            stack = ExitStack()
            self._teacher_active = (stack,state)
            try:
                self._teacher_install(stack,state,ids)
            except BaseException:
                stack.close()
                raise
            return True
        stack, state = self._teacher_active
        need(action in ("take","abort") and data["nonce"] == state["nonce"] and data["uid"] == state["uid"],
             "unmatched take")
        stack.close()
        self._teacher_active = None
        return state

    def _teacher_install(self, stack, state, ids):
        runner = self.model_runner
        def begin(module, args, kwargs):
            uids = list(runner.input_batch.req_ids)
            uid = state["uid"]
            need(len(uids) == 1 and (uids[0] == uid or uids[0].startswith(uid + "-"))
                 and state["worker_uid"] in (None,uids[0]), "foreign scheduled UID")
            state["worker_uid"] = uids[0]
            request = runner.requests[uids[0]]
            p = request.sampling_params
            need(p.temperature == 0 and p.max_tokens == 24 and not p.ignore_eos and
                 p.extra_args["public_nonce"] == state["nonce"] and list(request.prompt_token_ids) == ids,
                 "scheduled sampling or prompt")
            start = int(runner.input_batch.num_computed_tokens_cpu[0])
            offset, n = map(int,runner.query_start_loc.np[:2])
            steps = state["steps"]
            need(len(steps) < 24 and offset == 0 and ((not steps and start == 0 and n == len(ids)) or
                 (steps and n == 1 and start == steps[-1]["start"]+len(steps[-1]["ids"]))), "step or prefix reuse")
            pos = kwargs["positions"] if "positions" in kwargs else args[0]
            tokens = runner.input_ids.gpu[:n].detach().cpu().tolist()
            positions = pos.detach().cpu().reshape(-1).tolist()
            need(tokens == list(map(int,runner.input_batch.token_ids_cpu[0,start:start+n])) and
                 (start != 0 or ids == tokens) and positions == list(range(start,start+n)), "executed token/position")
            steps.append(dict(ids=tokens, start=start, positions=positions, layers=[[] for _ in range(30)]))

        stack.callback(self._teacher_first.register_forward_pre_hook(begin, prepend=True, with_kwargs=True).remove)

        def observe(original, depth):
            def apply(**kw):
                step = state["steps"][-1]
                n = kw["topk_ids"].shape[0]
                need(0 < n <= len(step["ids"]) and kw["topk_ids"].shape == kw["topk_weights"].shape == (n,8)
                     and kw["hidden_states"].shape == kw["output"].shape == (n,2816)
                     and str(kw["hidden_states"].dtype) == str(kw["output"].dtype) == "torch.bfloat16",
                     "unexpected native expert operands")
                result = original(**kw)
                step["layers"][depth].append(n)
                return result
            return apply

        for depth, expert in enumerate(self._teacher_experts):
            need("apply" not in vars(expert), "occupied expert")
            expert.apply = observe(expert.apply,depth)
            stack.callback(delattr,expert,"apply")
