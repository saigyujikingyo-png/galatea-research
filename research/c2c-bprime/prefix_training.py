"""One B1-budget epoch with FP32 AdamW masters and the original signed ordering."""
import json
import math
from pathlib import Path
import time

import torch

from prefix_model import ARM, PREFIX_SLOTS, STAGE, PrefixBridge, insertion_point, training_forward, training_inputs


def clock(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    return time.monotonic()


def fit(args, output, calls):
    import b_run
    from execution import save_fit, write_json, write_row
    from inputs import b_packet, compact, digest, sha, token_sha

    model, sender, tok, stok = b_run.load_models(args)
    bridge = PrefixBridge(args.seed, model.config.hidden_size, sender.config.hidden_size).to(args.device)
    chats, dataset, train, held, collator, source = b_run.data_train(args, tok, stok)
    updates = math.ceil(len(train) / 128)
    stop = min(20, updates) if args.timing else updates
    identity = {"stage": STAGE, "arm": ARM, "seed": args.seed, "receiver_width": model.config.hidden_size,
                "sender_width": sender.config.hidden_size, "sender_depths": [29, 36], "sender_slots": 8,
                **bridge.budget, "epochs": 1, "steps": stop, "signed_nominal_steps": 116,
                "each_epoch_N": len(train), "final_batch_each_epoch": (len(train) - 1) % 128 + 1,
                "microbatch": args.microbatch, "source_sha256": sha(compact(calls["sources"])),
                "operator_sha256": calls["operator_sha256"], "run_id": calls["run_id"],
                "timing_only": args.timing, "train_indices_sha256": token_sha(train),
                "held_indices_sha256": token_sha(held), **source["split"],
                "parquet_sha256": digest(args.parquet), "a0_sha256": args.a0_sha256,
                "alpha_sha256": args.alpha_sha256, "a1_selection_sha256": args.selection_sha256}
    write_json(output / "calls.json", {**calls, "fit": identity, "upstream_data": source,
                                       "model_loads": args.model_loads, "steps_planned": 116})
    masters = bridge.optimizer()
    order = torch.randperm(len(train), generator=torch.Generator().manual_seed(args.seed))
    shuffled = [train[j] for j in order.tolist()]
    path = output / "training.jsonl"
    with path.open("xb") as stream:
        for index in range(stop):
            group = shuffled[index * 128:(index + 1) * 128]
            t0 = clock(args.device)
            masters.start(False)
            budget = dict(examples=len(group), instruction_tokens=0, logical_tokens=0, supervised_tokens=0,
                          virtual_tokens=0, physical_nonpadding_tokens=0, physical_padded_tokens=0,
                          forward_seconds=0., backward_seconds=0.)
            observations = []
            losses, gradients = [], []
            monitor = {"train_index": None, "checked": 0}
            for k in range(0, len(group), args.microbatch):
                subset = group[k:k+args.microbatch]
                batch, positions, prompts = b_run.training_batch(dataset, chats, collator, subset, tok)
                boundaries = [insertion_point(tok, chats[i][0]["content"], ids)
                              for i, ids in zip(subset, prompts, strict=True)]
                packets = [b_packet(sender, b_run.teacher_input(ids, stok, tok)) for ids in prompts]
                peers = [None] * len(packets)
                if monitor["train_index"] is None:
                    peers, monitor = b_run.training_monitor(chats, subset, prompts, tok, stok, sender, False,
                                                          monitor["checked"])
                begun = clock(args.device)
                values = [bridge(packet) for packet in packets]
                physical, insertions = training_inputs(model, batch, positions, boundaries, values)
                loss = training_forward(model, physical)
                end_forward = clock(args.device)
                # Match B1 even on a partial final macro/microbatch.
                (loss / (128 // args.microbatch)).backward()
                end_backward = clock(args.device)
                gradients.append(masters.collect())
                losses.append(loss.detach().item())
                budget["forward_seconds"] += end_forward - begun
                budget["backward_seconds"] += end_backward - end_forward
                budget["instruction_tokens"] += sum(map(len, prompts))
                budget["logical_tokens"] += int(batch["attention_mask"].sum().item())
                budget["supervised_tokens"] += int((physical["labels"] != -100).sum().item())
                budget["virtual_tokens"] += len(subset) * PREFIX_SLOTS
                budget["physical_nonpadding_tokens"] += int(physical["attention_mask"].sum().item())
                budget["physical_padded_tokens"] += physical["attention_mask"].numel()
                with torch.no_grad():
                    for j, (train_id, raw, at) in enumerate(zip(subset, values, insertions, strict=True)):
                        v = raw.detach().float()
                        info = {"train_index": train_id, "logical_insert_at": boundaries[j],
                                "physical_insert_at": at, "virtual_tokens": PREFIX_SLOTS,
                                "last_prompt_position": positions[j][-1] + PREFIX_SLOTS,
                                "write_norm": v.norm().item(), "write_nonzero": torch.count_nonzero(v).item(),
                                "logical_prompt_sha256": token_sha(prompts[j])}
                        if peers[j] is not None:
                            alt = bridge(peers[j]).float()
                            info.update(half_difference_norm=((v - alt) * .5).norm().item(),
                                        common_norm=((v + alt) * .5).norm().item())
                        observations.append(info)
            norm, changes = masters.step()
            write_row(stream, {"step": index+1, "loss": sum(losses)/len(losses), "source_ids": group,
                               "preclip_grad_norm": norm, "micros_preclip_grad_norm": gradients,
                               "learning_rate": masters.opt.param_groups[0]["lr"], "parameter_updates": changes,
                               "gate_after": float(bridge.bridge.scalar().detach()),
                               "paired_training_observation": monitor, "observations": observations,
                               "training_budget": budget, "seconds": clock(args.device) - t0})
    return save_fit(output, bridge, identity, path)


def load_fit(path, expected, *, seed, device, sources, operator_sha):
    from inputs import compact, digest, sha

    path = Path(path)
    proof = json.loads((path / "fit.json").read_bytes())
    if (proof["schema"] != "galatea.c2c.proxy-fit.v1" or proof["fit_sha256"] != expected
            or digest(path / "bridge.pt") != expected or digest(path / "training.jsonl") != proof["training_sha256"]):
        raise ValueError("prefix weight or training trace does not match the signed fit")
    obj = torch.load(path / "bridge.pt", map_location="cpu", weights_only=True)
    ident = proof["identity"]
    calls = json.loads((path / "calls.json").read_bytes())
    if (obj["identity"] != ident or calls["fit"] != ident or calls["run_id"] != ident["run_id"]
            or (ident["stage"], ident["arm"], ident["seed"], ident["timing_only"]) != (STAGE, ARM, seed, False)
            or calls["sources"] != sources or ident["source_sha256"] != sha(compact(sources))
            or ident["operator_sha256"] != operator_sha):
        raise ValueError("prefix seed, implementation, training calls or fit type differs")
    bridge = PrefixBridge(seed, ident["receiver_width"], ident["sender_width"])
    if any(ident[k] != value for k, value in bridge.budget.items()):
        raise ValueError("prefix trainable parameter budget changed")
    for name, value in bridge.named_parameters():
        actual = obj["state"][name]
        if actual.dtype != value.dtype or actual.shape != value.shape or not torch.isfinite(actual).all():
            raise ValueError(f"invalid fitted prefix tensor {name}")
    bridge.load_state_dict(obj["state"], strict=True)
    return bridge.to(device).eval(), proof
