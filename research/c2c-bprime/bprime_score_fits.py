"""Reconcile the evaluated weights and true optimizer work in the two independent arms."""
import hashlib
import json
import math
from pathlib import Path

from bprime_score_rows import ARM, STAGE, integer, is_sha
from provenance import canonical, digest, token_sha

PROXY_SOURCES = ["c2c-proxy/" + n for n in
                 ("bridge.py", "inputs.py", "execution.py", "b_run.py", "c_run.py", "c_sources.py", "prerequisites.py", "c-assets.json")]
PROXY_SOURCES += ["callosal-beta-native/beta_row_math.py", "callosal-beta-train/beta_runtime.py",
                  "callosal-beta-train/beta_model.py", "l32-history-phase2/phase_gemma.py"]
PREFIX_SOURCES = ["bprime_run.py", "prefix_model.py", "prefix_training.py"]
B1_WEIGHTS = {f"bridge.{d}.{p}" for d in (9, 14, 19) for p in ("alpha", "q.weight", "k.weight", "v.weight", "o.weight")}
PREFIX_WEIGHTS = {"bridge." + n for n in ("queries", "alpha", "q.weight", "k.weight", "v.weight", "o.weight")}
SHARED_TRAINING = ("receiver_width", "sender_width", "steps", "epochs", "each_epoch_N", "final_batch_each_epoch",
                   "signed_nominal_steps", "microbatch", "train_indices_sha256", "held_indices_sha256", "a1_fit_receipt_sha256",
                   "a1_split_file_sha256", "filtered_to_parquet_sha256", "parquet_sha256", "a1_selection_sha256",
                   "a1_fit_sha256", "a1_selected_seed", "a0_sha256", "alpha_sha256")


def frozen_sources(package, producer, prefix):
    sources = {n: package["files"]["research/" + n]["sha256"] for n in PROXY_SOURCES}
    if prefix:
        sources.update({"c2c-bprime/" + n: digest(producer / n) for n in PREFIX_SOURCES})
    return sources


def timer(directory, action, counter, n):
    path = directory / "timing.json"
    if not path.is_file():
        return {"status": "NOT_RECORDED"}
    t = json.loads(path.read_bytes())
    seconds = (t["end_ns"] - t["start_ns"]) / 1e9
    if (t["action"] != action or t["completed"].get(counter) != n or seconds < 0
            or not math.isclose(seconds, t["wall_seconds"], rel_tol=1e-12, abs_tol=1e-9)
            or t["peak_allocated_bytes"] is not None and
            (not integer(t["peak_allocated_bytes"]) or t["peak_allocated_bytes"] < 0)):
        raise ValueError("timing metadata disagrees with completed work")
    return {"status": "MEASURED", "wall_seconds": seconds, "device": t["device"],
            "peak_allocated_bytes": t["peak_allocated_bytes"], "sha256": digest(path)}


def trace(directory, ident, param_names, state, prefix):
    groups, step_seconds, token_counts = [], 0.0, {}
    grad_open, projection_after_open = None, False
    physical_writes = {"examined_examples": 0, "nonzero_first_update": 0, "nonzero_later_updates": 0}
    scalar = "bridge.alpha"
    micro = ident["microbatch"]
    if not integer(micro) or micro < 1 or micro > 128 or 128 % micro:
        raise ValueError("invalid registered microbatch")
    sample_count = ident["each_epoch_N"]
    steps = (sample_count + 127) // 128
    if (not integer(sample_count) or sample_count < 1 or ident["steps"] != steps or
            ident["final_batch_each_epoch"] != (sample_count-1) % 128 + 1 or
            ident["epochs"] != 1 or ident["signed_nominal_steps"] != 116):
        raise ValueError("expected the one-epoch B1 workload")
    with (directory / "training.jsonl").open(encoding="utf-8") as f:
        for step, line in enumerate(f, 1):
            row = json.loads(line)
            ids = row["source_ids"]
            if (row["step"] != step or not isinstance(ids, list) or any(not integer(i) or i < 0 for i in ids)
                    or len(ids) != min(128, sample_count - 128 * (step-1))):
                raise ValueError("optimizer step or macro batch has a different input denominator")
            micros = row["micros_preclip_grad_norm"]
            if (not isinstance(micros, list) or len(micros) != (len(ids)+micro-1)//micro
                    or any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in micros)):
                raise ValueError("actual microbatch gradient count disagrees with this full or final macro batch")
            updates = row["parameter_updates"]
            if set(updates) != param_names:
                raise ValueError("optimizer did not report the registered parameters")
            for name, value in updates.items():
                norm = value["grad_norm"]
                changed = value["changed_bf16"]
                if (not math.isfinite(norm) or norm < 0 or not integer(changed) or not 0 <= changed <= state[name].numel()):
                    raise ValueError("invalid per-parameter optimizer observation")
            groups.append(ids)
            if not math.isfinite(row["seconds"]) or row["seconds"] < 0:
                raise ValueError("invalid step clock")
            step_seconds += row["seconds"]
            if prefix:
                budget = row["training_budget"]
                for name in ("instruction_tokens", "logical_tokens", "supervised_tokens", "virtual_tokens",
                             "physical_nonpadding_tokens", "physical_padded_tokens", "examples"):
                    if not integer(budget[name]) or budget[name] < 0:
                        raise ValueError("invalid training positions")
                if (budget["examples"] != len(ids) or budget["virtual_tokens"] != len(ids)*16
                        or budget["logical_tokens"] + budget["virtual_tokens"] != budget["physical_nonpadding_tokens"]
                        or budget["physical_nonpadding_tokens"] > budget["physical_padded_tokens"]
                        or not 0 < budget["instruction_tokens"] <= budget["logical_tokens"]
                        or not 0 < budget["supervised_tokens"] <= budget["logical_tokens"]):
                    raise ValueError("training positions, supervision or examples are inconsistent")
                for name in ("forward_seconds", "backward_seconds"):
                    if not math.isfinite(budget[name]) or budget[name] < 0:
                        raise ValueError("invalid observed forward or backward time")
                for name in ("instruction_tokens", "logical_tokens", "supervised_tokens", "virtual_tokens",
                             "physical_nonpadding_tokens", "physical_padded_tokens", "examples", "forward_seconds", "backward_seconds"):
                    token_counts[name] = token_counts.get(name, 0) + budget[name]
                observations = row["observations"]
                if [x["train_index"] for x in observations] != ids:
                    raise ValueError("training prefix observations do not belong to this optimizer batch")
                for x in observations:
                    count = x["write_nonzero"]
                    if (not integer(count) or not 0 <= count <= 16*ident["receiver_width"] or x["virtual_tokens"] != 16
                            or not is_sha(x["logical_prompt_sha256"]) or not math.isfinite(x["write_norm"])
                            or (x["write_norm"] == 0) != (count == 0)):
                        raise ValueError("invalid physical prefix observation during training")
                    physical_writes["examined_examples"] += 1
                    physical_writes["nonzero_first_update" if step == 1 else "nonzero_later_updates"] += count > 0
                if step == 1:
                    grad_open = {"gate_grad_norm": updates[scalar]["grad_norm"], "changed_bf16": updates[scalar]["changed_bf16"],
                                 "non_gate_max_grad_norm": max(updates[k]["grad_norm"] for k in param_names - {scalar})}
                elif any(updates[k]["grad_norm"] > 0 and updates[k]["changed_bf16"] > 0 for k in param_names - {scalar}):
                    projection_after_open = True
    if len(groups) != steps or len({i for group in groups for i in group}) != sample_count:
        raise ValueError("training rows were lost, duplicated or drawn from another epoch")
    info = {"steps": len(groups), "examples": sample_count, "macro_batch": 128, "microbatch": ident["microbatch"],
            "source_order_sha256": token_sha(groups), "summed_update_seconds": step_seconds,
            "observed_training_counts": token_counts if prefix else {"virtual_tokens": 0, "instruction_tokens": None,
                "forward_seconds": None, "backward_seconds": None},
            "timing": timer(directory, "fit", "updates", steps)}
    if prefix:
        info.update(first_update=grad_open, later_non_gate_gradient_and_bf16_change=projection_after_open,
                    observed_prefix_writes=physical_writes)
    return groups, info


def read_fit(directory, calls, selected_sha, selected_fit, selected_seed, package, producer, operator_sha, *, prefix):
    import torch

    stage, arm = (STAGE, ARM) if prefix else ("B", "B1")
    seed = calls["seed"]
    sources = frozen_sources(package, producer, prefix)
    if calls["sources"] != sources or prefix and calls["operator_sha256"] != operator_sha:
        raise ValueError("the model execution source differs from the frozen sources")
    proof = json.loads((directory / "fit.json").read_bytes())
    ident = proof["identity"]
    if (proof != calls["fit"] or proof["schema"] != "galatea.c2c.proxy-fit.v1"
            or proof["fit_sha256"] != calls["fit_sha256"] or digest(directory/"bridge.pt") != proof["fit_sha256"]
            or digest(directory/"training.jsonl") != proof["training_sha256"]
            or (ident["stage"], ident["arm"], ident["seed"]) != (stage, arm, seed) or ident["timing_only"] is not False
            or ident["a1_selection_sha256"] != selected_sha or ident["a1_fit_sha256"] != selected_fit
            or ident["a1_selected_seed"] != selected_seed or ident["a0_sha256"] != calls["a0_sha256"]
            or ident["alpha_sha256"] != calls["alpha"]["pip_freeze_sha256"]
            or ident["source_sha256"] != hashlib.sha256(canonical(sources)).hexdigest()):
        raise ValueError("physical fit, trace, selected A1 model or training source differs from the evaluated run")
    for key in SHARED_TRAINING:
        if key.endswith("sha256") and not is_sha(ident[key]):
            raise ValueError("invalid training data or source identity")
    fit_calls = json.loads((directory / "calls.json").read_bytes())
    if (fit_calls.get("fit") != ident or fit_calls["run_id"] == calls["run_id"] or fit_calls["schema"] != calls["schema"]
            or any(fit_calls[k] != calls[k] for k in ("stage", "arm", "seed", "timing_only", "sources", "assets", "a0_sha256"))
            or fit_calls["model_loads"] != calls["model_loads"]
            or prefix and (fit_calls["run_id"] != ident["run_id"] or ident["operator_sha256"] != operator_sha
                           or fit_calls["action"] != "fit" or calls["action"] != "eval")
            or fit_calls["alpha"]["pip_freeze_sha256"] != ident["alpha_sha256"]):
        raise ValueError("training and evaluation run provenance disagree")
    # The original file contains a seed and source identity as well as the tensors.
    obj = torch.load(directory/"bridge.pt", map_location="cpu", weights_only=True)
    if obj["identity"] != ident:
        raise ValueError("serialized weights belong to another fit or seed")
    state = obj["state"]
    names = PREFIX_WEIGHTS if prefix else B1_WEIGHTS
    allowed = names if prefix else names | {"slot_mean", "slot_rms", "stats_count"}
    if set(state) != allowed or any(state[n].dtype != torch.bfloat16 for n in names):
        raise ValueError("unexpected fitted parameter namespace or dtype")
    width = ident["prefix_width"] if prefix else 256
    rx, tx = ident["receiver_width"], ident["sender_width"]
    if any(not integer(value) or value <= 0 for value in (width, rx, tx)):
        raise ValueError("invalid fitted bridge dimensions")
    shapes = {"alpha": (), "q.weight": (width, rx), "k.weight": (width, tx), "v.weight": (width, tx),
              "o.weight": (rx, width), "queries": (16, rx)}
    for n in names:
        field = n.split(".", 1 if prefix else 2)[-1]
        if tuple(state[n].shape) != shapes[field] or not torch.isfinite(state[n]).all().item():
            raise ValueError("fitted tensors are nonfinite or have a different physical shape")
    counts = {n: state[n].numel() for n in sorted(names)}
    if not prefix and ident.get("sites") != [9, 14, 19]:
        raise ValueError("reference must use B1 residual sites")
    if prefix and (ident.get("prefix_slots") != 16 or ident["trainable_params"] != sum(counts.values())):
        raise ValueError("prefix length or trainable parameter count differs from actual weights")
    order, info = trace(directory, ident, names, state, prefix)
    # Invert the actual seed permutation to bind these original optimizer rows to the signed, ordered split.
    shuffled = [i for group in order for i in group]
    permutation = torch.randperm(len(shuffled), generator=torch.Generator().manual_seed(seed)).tolist()
    unshuffled = [None] * len(shuffled)
    for j, i in zip(permutation, shuffled, strict=True):
        unshuffled[j] = i
    if token_sha(unshuffled) != ident["train_indices_sha256"]:
        raise ValueError("training order does not reproduce the selected ordered training split and seed")
    info.update(fit_sha256=proof["fit_sha256"], training_sha256=proof["training_sha256"],
                training_calls_sha256=digest(directory/"calls.json"), parameters=sum(counts.values()),
                parameter_counts=counts)
    return ident, order, info


def compare_budget(b1, prefix):
    ref_id, ref_order, ref_info = b1
    new_id, new_order, new_info = prefix
    if any(ref_id[k] != new_id[k] for k in SHARED_TRAINING) or ref_order != new_order:
        raise ValueError("different training partition, macro-batch order, seed source or workload")
    a, b = ref_info["parameters"], new_info["parameters"]
    if new_id["b1_trainable_params"] != a or a < 1:
        raise ValueError("prefix budget reference differs from the physical B1 weights")
    matched = 100 * abs(b-a) <= 5 * a
    return {"B1": ref_info, ARM: new_info, "within_five_percent": matched,
            "parameter_difference_fraction": [b-a, a],
            "attribution": "channel_comparison_within_parameter_budget" if matched else "channel_and_capacity",
            "common_data_counts_observed_in_prefix_run": {
                k:new_info.get("observed_training_counts", {}).get(k)
                for k in ("instruction_tokens", "logical_tokens", "supervised_tokens")},
            "counter_scope": {"B1": "old optimizer trace and run clocks; no independent token/forward/backward counters",
                              ARM: "actual prefix-run training counters on the same sample indices and microbatch boundaries",
                              "update_seconds": "producer elapsed wall time per macro update, including other work",
                              "forward_backward_seconds": "producer synchronized wall intervals; not individual kernel timings"},
            "training_identity": {k:ref_id[k] for k in SHARED_TRAINING}}
