"""Exercise both channels with frozen random Gemma4ForCausalLM twins; CPU tensors only."""
import argparse
import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import torch
import transformers
from torch.nn import functional as F
from transformers.models.gemma4 import modeling_gemma4
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM

from channels import ReadOnlySlots, SoftPrefix, global_layers, observe_sender


def snapshot(module):
    return {k: v.detach().clone() for k, v in module.named_parameters()}


def digest(module):
    h = hashlib.sha256()
    for name, parameter in module.named_parameters():
        h.update(name.encode())
        h.update(parameter.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def bits(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def maxdiff(a, b):
    return (a - b).detach().abs().max().item()


def optimize(module, forward, targets, count):
    opt = torch.optim.AdamW(module.parameters(), lr=.03, weight_decay=0.0)
    steps = []
    for _ in range(count):
        opt.zero_grad(set_to_none=True)
        logits = forward()
        loss = F.cross_entropy(logits[:, -1, :], targets)
        loss.backward()
        grads = {n: p.grad.detach().clone() for n, p in module.named_parameters()}
        assert all(torch.isfinite(v).all() for v in grads.values())
        before = snapshot(module)
        opt.step()
        steps.append({"loss": loss.item(), "before": before, "gradient": grads, "after": snapshot(module)})
    return steps


def with_positions(receiver, run):
    """Capture actual text and external-slot position_ids at the official RoPE entry."""
    observed = {"text": [], "memory": []}
    def record(_module, args):
        x, ids, layer_type = args
        role = "text" if x.ndim == 3 else "memory"
        observed[role].append((layer_type, ids.detach().clone()))
    hook = receiver.model.rotary_emb.register_forward_pre_hook(record)
    try:
        return run(), observed
    finally:
        hook.remove()


def grad_norms(step):
    return {k: v.norm().item() for k, v in step["gradient"].items()}


def altered_slots(event, only_row=None, invalid_only=False):
    change = torch.ones_like(event.valid)
    if invalid_only:
        change = ~event.valid
    if only_row is not None:
        change[1 - only_row] = False
    def alter(x):
        # A feature-dependent change survives the two RMS norms on the B path.
        replacement = x.flip(-1) * 31 + torch.arange(x.shape[-1], dtype=x.dtype)
        return torch.where(change[..., None], replacement, x)
    return replace(event, hidden=alter(event.hidden), raw_kv={i: alter(z) for i, z in event.raw_kv.items()})


def main(output):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(20261129)
    config = Gemma4TextConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=30, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, global_head_dim=8, num_global_key_value_heads=2,
        attention_k_eq_v=True, hidden_size_per_layer_input=0, enable_moe_block=False,
        sliding_window=8, vocab_size=48, max_position_embeddings=128, use_cache=False,
    )
    config._attn_implementation = "eager"
    receiver = Gemma4ForCausalLM(config).eval().requires_grad_(False)
    sender = copy.deepcopy(receiver)
    sites = global_layers(receiver)
    assert [i + 1 for i in sites] == [6, 12, 18, 24, 30]
    assert next(sender.parameters()).data_ptr() != next(receiver.parameters()).data_ptr()
    start = digest(receiver)
    assert digest(sender) == start
    ids = torch.tensor([[2, 6, 7, 12, 19, 8]]).repeat(2, 1)
    source_ids = torch.tensor([[2, 18, 22, 9], [2, 27, 31, 9]])
    source_pos = torch.arange(4).repeat(2, 1)
    source_valid = torch.tensor([[True, True, True, False]]).repeat(2, 1)
    event = observe_sender(sender, source_ids, source_pos, source_valid)
    original_event = {i: t.clone() for i, t in event.raw_kv.items()}
    original_hidden = event.hidden.clone()
    boundary = 2
    permit = (torch.arange(ids.shape[1]) >= boundary).repeat(2, 1)
    labels = torch.tensor([17, 29])
    stock, stock_positions = with_positions(receiver, lambda: receiver(input_ids=ids, use_cache=False).logits)
    stock = stock.detach()
    assert stock.shape == (2, 6, 48) and bits(stock[0], stock[1])

    prefix = SoftPrefix(32, 32)
    ext = ReadOnlySlots(receiver)
    def a(e=event, *, zeros=False):
        return prefix(receiver, ids, boundary, e, zero_control=zeros)[0]
    def b(e=event, math="merge", trace=None, allowed=permit):
        return ext(receiver, ids, e, math=math, query_allowed=allowed, trace=trace)
    checks = {}
    def checked(name, condition):
        checks[name] = bool(condition)
        if not condition:
            raise AssertionError(name)

    a_off, off_positions = prefix(receiver, ids, boundary)
    checked("A_off_stock_bits", bits(a_off, stock) and torch.equal(off_positions, torch.arange(6)))
    checked("B_off_stock_bits", bits(b(None), stock))
    (a_base, positions), a_positions = with_positions(receiver, lambda: prefix(receiver, ids, boundary, event))
    checked("A_actual_physical_positions", {kind for kind, _ in a_positions["text"]} ==
            {"sliding_attention", "full_attention"} and all(
            torch.equal(v, torch.arange(10).expand_as(v)) for _, v in a_positions["text"]))
    checked("A_only_question_shifted", positions.tolist() == [0, 1, 6, 7, 8, 9])
    zero_prefix = a(zeros=True)
    checked("A_zero_slots_separate_from_off", maxdiff(zero_prefix, stock) > 0)
    b_zero = b()
    checked("B_differentiable_zero_gate_stock_bits", bits(b_zero, stock))
    soft_steps = optimize(prefix, a, labels, 1)
    steps = optimize(ext, b, labels, 2)
    checked("A_mapper_updated", not bits(soft_steps[0]["before"]["project.weight"],
                                         soft_steps[0]["after"]["project.weight"]))
    for i in sites:
        gate = f"sites.{i}.gate"
        weight = f"sites.{i}.map.weight"
        checked(f"B_first_gradient_L{i+1}",
                steps[0]["gradient"][gate].abs().item() > 0 and not steps[0]["gradient"][weight].any())
        checked(f"B_open_update_L{i+1}", steps[1]["gradient"][weight].norm().item() > 0
                and not bits(steps[1]["before"][weight], steps[1]["after"][weight]))

    trace, reference = {}, {}
    with torch.no_grad():
        a_final = a()
        b_final, b_positions = with_positions(receiver, lambda: b(trace=trace))
        a_swap, b_swap = a(event.swap()), b(event.swap())
        b_concat, b_separate = b(math="concat", trace=reference), b(math="separate")
        checked("joint_concat_lse_all_logits", torch.allclose(b_concat, b_final, atol=2e-5, rtol=1e-5))
        checked("separate_softmax_is_different", maxdiff(b_final, b_separate) > 1e-6)
        checked("A_B_off_after_update_stock_bits", bits(a(None), stock) and bits(b(None), stock))
        for name, matched, swapped in (("A", a_final, a_swap), ("B", b_final, b_swap)):
            checked(name + "_swap_changes_last_logits", maxdiff(matched[:, -1], swapped[:, -1]) > 1e-6)
            checked(name + "_swap_exchanges_rows", torch.allclose(matched.flip(0), swapped, atol=1e-6, rtol=1e-6))
            checked(name + "_history_blind_to_future_event", bits(matched[:, :boundary], swapped[:, :boundary]))
        masked_values = altered_slots(event, invalid_only=True)
        changed_row = altered_slots(event, only_row=0)
        for name, run, before in (("A", a, a_final), ("B", b, b_final)):
            checked(name + "_masked_slot_values_invisible", bits(run(masked_values), before))
            changed = run(changed_row)
            checked(name + "_per_request_isolation", bits(changed[1], before[1]) and maxdiff(changed[0], before[0]) > 0)
        partly_denied = permit.clone()
        partly_denied[0] = False
        mixed = b(allowed=partly_denied)
        checked("B_disjoint_query_permissions", bits(mixed[0], stock[0]) and bits(mixed[1], b_final[1]))
        checked("B_actual_text_positions_unchanged",
                {kind for kind, _ in stock_positions["text"]} == {"sliding_attention", "full_attention"}
                and len(stock_positions["text"]) == len(b_positions["text"])
                and all(ka == kb and bits(pa, pb) and torch.equal(pa, torch.arange(6).expand_as(pa))
                        for (ka, pa), (kb, pb) in zip(stock_positions["text"], b_positions["text"])))
        checked("B_actual_external_positions", not stock_positions["memory"]
                and len(b_positions["memory"]) == len(sites)
                and all(kind == "full_attention" and bits(pos, source_pos) for kind, pos in b_positions["memory"]))
        checked("B_self_key_lengths", all(t["self_k"].size(-2) == ids.size(1) for t in trace.values()))
        shifted = replace(event, positions=event.positions + 5)
        later = {}
        b(shifted, trace=later)
        sin = receiver.model.rotary_emb(event.hidden, torch.ones_like(source_pos), "full_attention")[1][0, 0]
        rotating = sin.ne(0)
        checked("global_partial_rope", rotating.sum().item() == 2 and rotating.numel() == 8)
        for i in sites:
            seen, moved = trace[i], later[i]
            checked(f"raw_K_and_V_branch_L{i+1}",
                    bits(seen["raw_memory"], moved["raw_memory"]) and bits(seen["memory_v"], moved["memory_v"])
                    and bits(seen["memory_k"][..., ~rotating], moved["memory_k"][..., ~rotating])
                    and maxdiff(seen["memory_k"][..., rotating], moved["memory_k"][..., rotating]) > 0)
            checked(f"joint_heads_L{i+1}", torch.allclose(seen["head_delta"], reference[i]["head_delta"],
                                                          atol=3e-5, rtol=1e-5))

    # Compare the two joint algorithms in backward after both maps and gates have moved.
    gradients = {}
    for kind in ("merge", "concat"):
        ext.zero_grad(set_to_none=True)
        F.cross_entropy(b(math=kind)[:, -1], labels).backward()
        gradients[kind] = {name: par.grad.detach().clone() for name, par in ext.named_parameters()}
    checked("joint_concat_lse_gradients", all(torch.allclose(v, gradients["concat"][k], rtol=2e-4, atol=1e-6)
                                              for k, v in gradients["merge"].items()))
    invalid = ~event.valid[..., None]
    poisoned = replace(event, hidden=event.hidden.masked_fill(invalid, torch.nan),
                       raw_kv={i: z.masked_fill(invalid, torch.nan) for i, z in event.raw_kv.items()})
    with torch.no_grad():
        checked("masked_nonfinite_padding_isolated", bits(a(poisoned), a_final) and bits(b(poisoned), b_final))
    no_memory = replace(poisoned, valid=torch.zeros_like(event.valid))
    for kind in ("merge", "concat", "separate"):
        ext.zero_grad(set_to_none=True)
        empty = b(no_memory, math=kind)
        checked(kind + "_all_masked_stock_bits", bits(empty, stock))
        empty.square().mean().backward()
        checked(kind + "_all_masked_finite_zero_grad", all(
            v.grad is not None and torch.isfinite(v.grad).all() and not v.grad.any()
            for v in ext.parameters()))
    checked("source_storage_unchanged", bits(event.hidden, original_hidden)
            and all(bits(t, original_event[i]) for i, t in event.raw_kv.items()))
    checked("both_cores_frozen", start == digest(receiver) == digest(sender)
            and all(v.grad is None for m in (sender, receiver) for v in m.parameters()))
    evidence = {"query_ids": ids, "source_ids": source_ids, "source_positions": source_pos, "source_valid": source_valid,
                "question_permission": permit, "prefix_text_positions": positions, "target_tokens": labels,
                "sender_raw": event.raw_kv, "sender_hidden": event.hidden, "stock": stock, "A_off": a_off,
                "A_zero_slots": zero_prefix, "B_zero_gate": b_zero.detach(), "A_before_update": a_base.detach(),
                "A_final": a_final, "B_final": b_final, "A_swapped": a_swap, "B_swapped": b_swap,
                "B_concat": b_concat, "B_separate": b_separate, "merge_trace": trace, "concat_trace": reference,
                "A_steps": soft_steps, "B_steps": steps, "B_joint_grads": gradients,
                "text_rope_base": stock_positions, "rope_A": a_positions, "rope_B": b_positions, "A_saved": prefix.state_dict(), "B_saved": ext.state_dict()}
    output.mkdir(parents=False, exist_ok=False)
    path = output / "actual.pt"
    torch.save(evidence, path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    restored_a, restored_b = SoftPrefix(32, 32), ReadOnlySlots(receiver)
    restored_a.load_state_dict(saved["A_saved"], strict=True)
    restored_b.load_state_dict(saved["B_saved"], strict=True)
    with torch.no_grad():
        checked("A_saved_reloaded_logits_bits", bits(restored_a(receiver, ids, boundary, event)[0], a_final))
        checked("B_saved_reloaded_logits_bits", bits(restored_b(receiver, ids, event, query_allowed=permit), b_final))
    summary = {"torch": torch.__version__, "transformers": transformers.__version__, "device": str(stock.device),
               "dtype": str(stock.dtype), "seed": 20261129, "global_sites_one_based": [i+1 for i in sites],
               "checkpoint_weights_loaded": False, "uses_cache": False, "frozen_model_sha256": start,
               "vendor_modeling_sha256": hashlib.sha256(Path(modeling_gemma4.__file__).read_bytes()).hexdigest(),
               "source_files": {s: hashlib.sha256((Path(__file__).parent/s).read_bytes()).hexdigest()
                                for s in ("channels.py", "trial.py")},
               "max_abs": {"A_swap_last": maxdiff(a_final[:, -1], a_swap[:, -1]),
                           "B_swap_last": maxdiff(b_final[:, -1], b_swap[:, -1]),
                           "B_separate_vs_joint": maxdiff(b_final, b_separate),
                           "B_concat_vs_merge": maxdiff(b_final, b_concat),
                           "B_concat_grad_vs_merge": max(maxdiff(v, gradients["concat"][k])
                                                        for k, v in gradients["merge"].items()),
                           "A_zero_slots_vs_closed": maxdiff(zero_prefix, stock)},
               "A_losses": [soft_steps[0]["loss"], F.cross_entropy(a_final[:, -1], labels).item()],
               "B_losses": [step["loss"] for step in steps] + [F.cross_entropy(b_final[:, -1], labels).item()],
               "A_grad_norms": [grad_norms(x) for x in soft_steps], "B_grad_norms": [grad_norms(x) for x in steps],
               "checks": checks, "checks_passed": sum(checks.values()),
               "actual_bytes": path.stat().st_size, "actual_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (output/"result.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k in
                      ("device", "checks_passed", "global_sites_one_based", "max_abs", "A_losses", "B_losses", "actual_sha256")}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True, help="New directory under an existing external test root")
    main(parser.parse_args().output)
