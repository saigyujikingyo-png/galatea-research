# SPDX-License-Identifier: Apache-2.0
"""Compose the frozen R5 scheduler with two official vLLM 0.32 sources; never edit input."""
from __future__ import annotations
import argparse
import ast
import difflib
import hashlib
import json
from pathlib import Path

FILES = {
    "vllm/v1/core/sched/scheduler.py": "faf1181ae3c2c1294c03ccbe08d63ac65d766b01b16f3cdff893c84e01b52525",
    "vllm/v1/worker/gpu/model_runner.py": "5240fe8d62d403e466a4aa07a28fb7af5c0f1e9b9c3bb08c4003185bde461f87",
    "vllm/v1/worker/gpu/spec_decode/speculator.py": "b25efadde6376b2168a2d5284f788d239079b0ef1480e68fafc25d557d44389a",
}

R5_CORE = "vllm/v1/engine/core.py"
R5_CORE_SHA = "0fd2384f11857d9181991a47f1541f4f7f9a7729878c8dfe42b3a4a82d4a031f"


def replace_once(text: str, before: str, after: str) -> str:
    if text.count(before) != 1:
        raise ValueError("fixed-source anchor missing or ambiguous")
    return text.replace(before, after)

def patch_speculator(text: str) -> str:
    text = replace_once(text, "from abc import ABC, abstractmethod\n",
        "from abc import ABC, abstractmethod\nfrom vllm.v1.worker.gpu.spec_decode.response_preparation import ResponsePreparation\n")
    text = replace_once(text, "        self.draft_logits: torch.Tensor | None = None\n",
        """        # Explicit opt-in; the default allocates no proposal buffers.
        self.response_preparation = None
        additional = vllm_config.additional_config
        preparation_key = additional.get("response_preparation_target_key") if isinstance(additional, dict) else None
        supported = (
            self.speculative_config.method == "mtp"
            and self.speculative_config.draft_sample_method == "greedy"
            and self.speculative_config.rejection_sample_method == "standard"
            and not self.enable_adaptive_verification
            and getattr(vllm_config, "watermark_config", None) is None
        )
        if isinstance(preparation_key, str) and preparation_key and supported:
            self.response_preparation = ResponsePreparation(
                self.max_num_reqs, self.num_speculative_steps, self.vocab_size,
                preparation_key, self.device,
                evidence=additional.get("response_preparation_source_evidence") is True,
            )

        self.draft_logits: torch.Tensor | None = None
""")
    text = replace_once(text,
        "        if draft_logits is None and self.use_local_argmax_reduction:\n            return self.get_draft_top_tokens(hidden_states, spec_step_idx)\n",
        """        if draft_logits is None and self.use_local_argmax_reduction:
            sampled = self.get_draft_top_tokens(hidden_states, spec_step_idx)
            if self.response_preparation is not None:
                sampled = self.response_preparation.choose(sampled, idx_mapping, draft_step)
            return sampled
""")
    text = replace_once(text, "        self._maybe_predict_acceptance(logits, idx_mapping, draft_step)\n        return sampled\n",
        """        self._maybe_predict_acceptance(logits, idx_mapping, draft_step)
        if self.response_preparation is not None:
            sampled = self.response_preparation.choose(sampled, idx_mapping, draft_step)
        return sampled
""")
    return text

def patch_runner(text: str) -> str:
    text = replace_once(text, "from vllm.v1.worker.gpu import pcp_manager as pcp\n",
        "from vllm.v1.worker.gpu import pcp_manager as pcp\n"
        "from vllm.v1.worker.gpu.spec_decode.response_preparation import PendingVerification\n")
    text = replace_once(text, "        if req_idx is None:\n            return False\n",
        """        if req_idx is None:
            return False
        if isinstance(self.speculator, DraftModelSpeculator) and self.speculator.response_preparation is not None:
            self.speculator.response_preparation.clear(req_idx)
""")
    text = replace_once(text, "            req_index = self.req_states.req_id_to_index[req_id]\n            if self.adaptive_verification is not None:\n",
        """            req_index = self.req_states.req_id_to_index[req_id]
            if isinstance(self.speculator, DraftModelSpeculator) and self.speculator.response_preparation is not None:
                self.speculator.response_preparation.add(
                    req_index, sampling_params.extra_args if sampling_params else None,
                )
            if self.adaptive_verification is not None:
""")
    text = replace_once(text,
        "                self.speculator.observe_verification(\n                    input_batch.idx_mapping, num_sampled, num_rejected\n                )\n",
        """                self.speculator.observe_verification(
                    input_batch.idx_mapping, num_sampled, num_rejected
                )
                if self.speculator.response_preparation is not None:
                    self.speculator.response_preparation.prepare(
                        self.req_states.all_token_ids.gpu, self.req_states.total_len.gpu,
                        self.req_states.prompt_len.gpu, input_batch.idx_mapping, num_sampled,
                    )
""")
    text = replace_once(text, "            with use_workspace_lane(self._draft_workspace_lane):\n                self.speculator.propose(\n",
        """            if isinstance(self.speculator, DraftModelSpeculator) and self.speculator.response_preparation is not None:
                self.speculator.response_preparation.reset_blocks()
            with use_workspace_lane(self._draft_workspace_lane):
                self.speculator.propose(
""")
    text = replace_once(text, "        # Start async output copy here so that it can overlap with speculator proposal.\n",
        """        preparation_sources = (self.speculator.response_preparation.sources
            if isinstance(self.speculator, DraftModelSpeculator) and self.speculator.response_preparation is not None else None)
        if preparation_sources is not None and self.model_state.num_new_sampled_tokens_per_step == 1:
            # The ordinary ModelRunnerOutput is pickle-carried to this step's scheduler.
            # The empty marker distinguishes a witnessed no-draft row from a missing worker.
            model_runner_output.response_preparation_verification = {}
            if input_batch.num_draft_tokens and self.rejection_sampler is not None:
                source_tags = preparation_sources.verification(input_batch, self.req_states.prefill_len.gpu)
                pending_aux_output = PendingVerification(pending_aux_output, model_runner_output, source_tags, input_batch, grammar_output)

        # Start async output copy here so that it can overlap with speculator proposal.
""")
    text = replace_once(text, "            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens\n",
        """            if preparation_sources is not None:
                preparation_sources.commit(input_batch.idx_mapping, draft_tokens)
            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens
""")
    return text

def patch_scheduler(text: str) -> str:
    text = replace_once(text, "import itertools\n", "import itertools\nfrom copy import copy\n")
    before = """                for req in scheduled_new_reqs
            ]
        else:
            new_reqs_data = [
"""
    after = """                for req in scheduled_new_reqs
            ]
            # Consume request-owned hints once. Workers receive an independent first
            # snapshot; preemption/re-add serializes the original stripped Request.
            preparation_fields = (
                "response_preparation_version", "response_preparation_tokens",
                "response_preparation_target_key",
            )
            for data in new_reqs_data:
                params = data.sampling_params
                extra = params.extra_args if params is not None else None
                if isinstance(extra, dict) and any(k in extra for k in preparation_fields):
                    data.sampling_params = copy(params)
                    data.sampling_params.extra_args = dict(extra)
                    tokens = extra.get("response_preparation_tokens")
                    if isinstance(tokens, list):
                        data.sampling_params.extra_args["response_preparation_tokens"] = list(tokens)
                    params.extra_args = {k: v for k, v in extra.items() if k not in preparation_fields}
        else:
            new_reqs_data = [
"""
    text = replace_once(text, before, after)
    text = replace_once(text, "import itertools\n",
        "import itertools\nimport json\nfrom vllm.v1.worker.gpu.spec_decode.response_preparation import RequestVerification\n")
    text = replace_once(text, "        self.vllm_config = vllm_config\n",
        """        self.vllm_config = vllm_config
        additional = vllm_config.additional_config
        self.response_preparation_evidence = isinstance(additional, dict) and additional.get("response_preparation_source_evidence") is True
        self.response_preparation_draining = {} if self.response_preparation_evidence else None
""")
    text = replace_once(text, "            self.requests[request.request_id] = request\n",
        """            self.requests[request.request_id] = request
            if self.response_preparation_evidence:
                request.response_preparation_evidence = RequestVerification()
                prior = self.response_preparation_draining.get(request.request_id)
                if prior is not None:
                    prior.uncertain = request.response_preparation_evidence.uncertain = True
""")
    scheduled = "            request.num_in_flight_tokens += num_scheduled_token\n"
    text = replace_once(text, scheduled, scheduled + """            if self.response_preparation_evidence:
                request.response_preparation_evidence.issued(scheduler_output, num_scheduled_token)
""")
    text = replace_once(text, "            if failed_kv_load_req_ids and req_id in failed_kv_load_req_ids:\n",
        """            evidence = getattr(request, "response_preparation_evidence", None) if self.response_preparation_evidence else None
            draining = self.response_preparation_draining.get(req_id) if self.response_preparation_evidence else None
            if draining is not None:
                discarded = (request is None or (evidence is draining and request.is_finished()))
                receipt = draining.discard_return(scheduler_output, model_runner_output, req_id, num_tokens_scheduled,
                    self.num_sampled_tokens_per_step, discarded and not output_is_stale and req_id not in failed_kv_load_req_ids)
                if receipt is not None and self.response_preparation_draining.get(req_id) is draining:
                    del self.response_preparation_draining[req_id]
                    logger.info("response_preparation_verification %s", json.dumps(receipt, separators=(",", ":")))
                    if evidence is draining:
                        request.response_preparation_evidence = None
            if evidence is not None and evidence is not draining:
                evidence.returned(scheduler_output, num_tokens_scheduled)
            if evidence is not None and (output_is_stale or (failed_kv_load_req_ids and req_id in failed_kv_load_req_ids)):
                evidence.uncertain = True
            if failed_kv_load_req_ids and req_id in failed_kv_load_req_ids:
""")
    text = replace_once(text, "            if scheduled_spec_token_ids and (\n",
        """            if evidence is not None:
                evidence.observe(getattr(model_runner_output, "response_preparation_verification", None),
                    req_id, len(scheduled_spec_token_ids or ()), len(generated_token_ids),
                    self.num_sampled_tokens_per_step, output_is_stale)
            if scheduled_spec_token_ids and (
""")
    text = replace_once(text, "        assert request.is_finished()\n\n        if self.aux_output_connector is not None:\n",
        """        assert request.is_finished()

        evidence = getattr(request, "response_preparation_evidence", None) if self.response_preparation_evidence else None
        if evidence is not None:
            reason = request.get_finished_reason()
            receipt = evidence.stop(request.request_id, getattr(reason, "name", None), request.num_in_flight_tokens,
                                    getattr(request, "response_preparation_identity", None))
            if receipt is None:
                evidence.defer(self.response_preparation_draining,
                    lambda row: logger.info("response_preparation_verification %s", json.dumps(row, separators=(",", ":"))))
            else:
                logger.info("response_preparation_verification %s", json.dumps(receipt, separators=(",", ":")))
                request.response_preparation_evidence = None
        if self.aux_output_connector is not None:
""")
    shutdown = '        logger.debug_once("[shutdown] Scheduler: start")\n'
    text = replace_once(text, shutdown, shutdown + """        if self.response_preparation_draining:
            for outstanding in tuple(self.response_preparation_draining.values()):
                outstanding.abandon()
""")
    return text


def patch_core(text: str) -> str:
    # EngineCoreRequest carries both exact IDs before the ordinary Request drops
    # the external one. Keep their association on this same in-process object.
    anchor = "        req = Request.from_engine_core_request(request, self.request_block_hasher)\n"
    return replace_once(text, anchor, anchor + """        additional = self.vllm_config.additional_config
        if isinstance(additional, dict) and additional.get("response_preparation_source_evidence") is True:
            req.response_preparation_identity = (request.request_id, request.external_req_id)
""")


def materialize(source: Path, destination: Path, r5_scheduler: Path, r5_core: Path | None = None) -> dict:
    planned = {}
    bound = {"vllm/v1/core/sched/scheduler.py": r5_scheduler}
    pins = dict(FILES)
    if r5_core is not None:
        bound[R5_CORE] = r5_core
        pins[R5_CORE] = R5_CORE_SHA
    for relative, expected in pins.items():
        original_path = bound.get(relative, source / relative)
        if not original_path.is_file() and relative not in bound:
            original_path = source / relative.replace("/", "__")
        original = original_path.read_bytes()
        if hashlib.sha256(original).hexdigest() != expected:
            raise ValueError("source SHA mismatch: " + relative)
        before = original.decode("utf-8")
        if relative == R5_CORE:
            after = patch_core(before)
        elif relative.endswith("model_runner.py"):
            after = patch_runner(before)
        elif relative.endswith("scheduler.py"):
            after = patch_scheduler(before)
        else:
            after = patch_speculator(before)
        ast.parse(after)
        planned[relative] = (before, after)
    if destination.exists():
        raise FileExistsError("fresh output directory required")
    destination.mkdir(parents=True)
    result = {}
    patch = []
    for relative, (before, after) in planned.items():
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(after, encoding="utf-8", newline="\n")
        result[relative] = hashlib.sha256(target.read_bytes()).hexdigest()
        patch.extend(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                     fromfile="a/" + relative, tofile="b/" + relative))
    helper = Path(__file__).with_name("response_preparation.py").read_bytes()
    helper_path = destination / "vllm/v1/worker/gpu/spec_decode/response_preparation.py"
    helper_path.write_bytes(helper)
    result["vllm/v1/worker/gpu/spec_decode/response_preparation.py"] = hashlib.sha256(helper).hexdigest()
    (destination / "response-preparation.patch").write_text("".join(patch), encoding="utf-8", newline="\n")
    (destination / "overlay-pins.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (destination / "source-pins.json").write_text(json.dumps(pins, indent=2) + "\n", encoding="utf-8")
    return result

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--r5-scheduler", type=Path, required=True)
    parser.add_argument("--r5-core", type=Path, help="pin the existing R5 core mount for a witnessed external-to-engine request ID")
    args = parser.parse_args()
    print(json.dumps(materialize(args.source, args.output, args.r5_scheduler, args.r5_core), indent=2))
