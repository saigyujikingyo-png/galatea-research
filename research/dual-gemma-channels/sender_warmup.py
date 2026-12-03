"""Train the common eight-slot sender on paired frozen pilot activations, then reopen it."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import zipfile

import torch
from torch import nn
from torch.nn import functional as F


REV = "a19cfe00be84568a6867111c9a68c9c44fdcffe6"
PILOT = "d9bf9bfa46e5835e303c530fd76880c138626af66bc9e47690bb529421cc3ca4"
TRAIN = "948668c09c4cf91d3b14fbf76ea20a81f61b1e09e4788526a61ae2833948c59f"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_run(root, expected_hash, role, expected):
    path = root / "complete.json"
    check(sha(path) == expected_hash, "different capture manifest")
    doc = json.loads(path.read_bytes())
    revision_key = "asset_revision" if doc["backend"] == "tiny-random-hf-cpu" else "revision"
    check((doc["role"], doc["pilot_sha256"], doc["inputs_sha256"], doc[revision_key]) ==
          (role, PILOT, TRAIN, REV), "wrong model, data, pilot or role")
    records = {(r["kind"], r["key"]): r for r in doc["rows"]}
    check(set(records) == expected and len(records) == len(doc["rows"]), "wrong row membership")
    check(all(r["backend"] == doc["backend"] for r in records.values())
          and len({r["physical_uid"] for r in records.values()}) == len(records),
          "wrong backend or reused physical UID")
    return doc, records


def load_row(root, row, event, pair, target, lexical_sha, image_sha):
    name = row["kind"] + "-" + row["key"] + ".pt"
    path = root / name
    check(row["file"] == name and sha(path) == row["sha256"], "changed capture file")
    obj = torch.load(path, map_location="cpu", weights_only=True)
    ref = {k: v for k, v in row.items() if k not in ("file", "sha256")}
    check(obj["row"] == ref, "embedded row differs from manifest")
    check((ref["event"], ref["pair"], ref["target"], ref["lexical_ids_sha256"], ref["png_sha256"]) ==
          (event, pair, target, lexical_sha, image_sha), "unbound member, label, prompt or image")
    x = obj["actual"]
    n = ref["length"]
    check(x["batch"]["uid"] == ref["physical_uid"] and x["batch"]["bounds"] == [0, n]
          and x["batch"]["computed"] == 0 and ref["last_index"] == ref["last_position"] == n - 1
          and x["embed_ids"][-1].item() == ref["last_token"], "wrong physical read position")
    check(ref["kind"] == "right" or not ref.get("candidate_ids") or
          ref["candidate_logits"] == x["native_logits"][0, ref["candidate_ids"]].float().tolist(),
          "wrong raw candidate readout")
    layers = [x[f"layer_{i}"] for i in (24, 30)]
    check(all(t.ndim == 2 and t.shape == layers[0].shape and t.shape[0] ==
              (n if ref["kind"] == "right" else 1) and t.dtype == torch.bfloat16 and
              torch.isfinite(t).all() for t in layers), "invalid frozen hidden state")
    return torch.stack(layers, dim=1)  # [physical token, layer, width]


def load_batch(args):
    check(sha(args.pilot) == PILOT and sha(args.train) == TRAIN, "unbound pilot")
    plan = json.loads(args.pilot.read_bytes())
    with zipfile.ZipFile(args.train) as z:
        raw = {p["pair"]: p for p in json.loads(z.read("pairs.json"))}
    events = {m["event"] for p in plan["rows"] for m in p["members"]}
    source_set = {("right", e) for e in events}
    receiver_set = {("donor", e) for e in events}
    receiver_set.update(("question", p["pair"]) for p in plan["rows"])
    receiver_set.update(("anchor", a["anchor"]) for a in plan["anchors"])
    source, sr = load_run(args.source, args.source_sha256, "source", source_set)
    receiver, rr = load_run(args.receiver, args.receiver_sha256, "receiver", receiver_set)
    check(source["backend"] == receiver["backend"], "cannot mix capture backends")
    if source["backend"] == "vllm-modelopt":
        check(isinstance(args.run, str) and args.run.strip() and
              source.get("run") == receiver.get("run") == args.run,
              "target captures must belong to the same assigned run")
        check(source["verified_model_files"] == receiver["verified_model_files"],
              "different underlying checkpoints")
    else:
        check(args.cpu_fixture and source["backend"] == "tiny-random-hf-cpu",
              "target capture requires both actual ModelOpt workers")
    batch = []
    for p in plan["rows"]:
        pid = p["pair"]
        question = load_row(args.receiver, rr["question", pid], None, pid, None,
                            p["question_lexical_ids_sha256"], None)[0]
        histories, teachers = [], []
        for raw_member, m in zip(raw[pid]["members"], p["members"], strict=True):
            e = m["event"]
            check(e == raw_member["event"] and m["png_sha256"] == raw_member["png_sha256"], "event mismatch")
            for role, root, index, output in (("right", args.source, sr, histories),
                                              ("donor", args.receiver, rr, teachers)):
                h = load_row(root, index[role, e], e, pid, raw_member["target"],
                             m[role + "_lexical_ids_sha256"], m["png_sha256"])
                output.append(h if role == "right" else h[0])
        batch.append((histories, question, torch.stack(teachers)))
    check(len(batch) == 6, "requires the frozen six training pairs")
    return source["backend"], batch


class SharedSender(nn.Module):
    def __init__(self, center, key_dim=32):
        super().__init__()
        self.register_buffer("center", center.detach().float().clone())
        width = center.numel()
        self.keys = nn.Linear(width, key_dim, bias=False)
        self.queries = nn.Parameter(torch.randn(8, key_dim) / math.sqrt(key_dim))
        self.value_down = nn.Linear(width, key_dim, bias=False)
        self.value_up = nn.Linear(key_dim, width, bias=False)

    def forward(self, right):
        features = right.float().mean(dim=1) - self.center
        features = F.rms_norm(features, (features.shape[-1],), eps=1e-6)
        weights = (self.queries @ self.keys(features).T / math.sqrt(self.queries.shape[-1])).softmax(-1)
        slots = weights @ (features + self.value_up(F.gelu(self.value_down(features))))
        return slots.bfloat16()


class LocalReadout(nn.Module):
    """Auxiliary reader for the two donor sites. Excluded from the A and B sender export."""
    def __init__(self, width, key_dim=32):
        super().__init__()
        self.query = nn.Linear(width, key_dim, bias=False)
        self.key = nn.Linear(width, key_dim, bias=False)
        self.value = nn.Linear(width, key_dim, bias=False)
        self.outputs = nn.ModuleList(nn.Linear(key_dim, width, bias=False) for _ in (24, 30))

    def forward(self, question, slots):
        q = question.float()
        v = slots.float()
        attn = (self.query(F.rms_norm(q, (q.shape[-1],), eps=1e-6)) @ self.key(v).T
                / math.sqrt(self.key.out_features)).softmax(-1)
        read = attn @ self.value(v)
        return q + torch.stack([project(read[i]) for i, project in enumerate(self.outputs)])


def frozen_statistics(batch):
    event_means = [h.float().mean(dim=(0, 1)) for histories, _, _ in batch for h in histories]
    center = torch.stack(event_means).mean(0)
    teacher = torch.stack([t.float() for _, _, t in batch])
    layer_scale = teacher.square().mean(dim=(0, 1, 3)).sqrt().clamp_min(1e-6)
    return center, layer_scale


def objective(sender, reader, batch, scale):
    student = torch.stack([torch.stack([reader(q, sender(h)) for h in histories])
                           for histories, q, _ in batch])
    teacher = torch.stack([t.float() for _, _, t in batch])
    residual = (student - teacher) / scale.reshape(1, 1, -1, 1)
    direction = (residual[:, 0] - residual[:, 1]) * 0.5
    center = residual.mean(dim=1)
    diff_loss = F.smooth_l1_loss(direction, torch.zeros_like(direction))
    center_loss = F.smooth_l1_loss(center, torch.zeros_like(center))
    return diff_loss + 0.1 * center_loss


def run(args):
    if args.device == "cpu":
        torch.set_num_threads(2)
    torch.manual_seed(20261129)
    backend, data = load_batch(args)
    batch = [([h.to(args.device) for h in hs], q.to(args.device), t.to(args.device)) for hs, q, t in data]
    center, scale = frozen_statistics(batch)
    width = center.numel()
    if backend == "vllm-modelopt":
        check(width == 2816, "production capture width mismatch")
    sender, reader = SharedSender(center).to(args.device), LocalReadout(width).to(args.device)
    params = list(sender.parameters()) + list(reader.parameters())
    opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=0)
    before_params = [p.detach().clone() for p in sender.parameters()]
    with torch.no_grad():
        before_slots = [sender(h).clone() for hs, _, _ in batch for h in hs]
    before = objective(sender, reader, batch, scale)
    before.backward()
    grad = {name: float(torch.linalg.vector_norm(torch.cat([p.grad.flatten() for p in module.parameters()])))
            for name, module in (("sender", sender), ("auxiliary_reader", reader))}
    check(all(math.isfinite(g) and g > 0 for g in grad.values()), "missing true gradient")
    torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    opt.step()
    with torch.no_grad():
        after = objective(sender, reader, batch, scale)
        check(torch.isfinite(after).item(), "nonfinite updated loss")
        delta = torch.linalg.vector_norm(torch.cat(
            [(p - old).flatten() for p, old in zip(sender.parameters(), before_params, strict=True)]))
        new_slots = [sender(h) for hs, _, _ in batch for h in hs]
        changed = sum(not torch.equal(old, new) for old, new in zip(before_slots, new_slots, strict=True))
        check(torch.isfinite(delta).item() and delta.item() > 0, "no finite sender parameter change")
        args.out.mkdir(parents=True, exist_ok=False)
        state = {"sender": sender.state_dict(), "auxiliary_reader": reader.state_dict(),
                 "optimizer": opt.state_dict(), "layer_scale": scale, "steps": 1,
                 "input_backend": backend, "capture_hashes": [args.source_sha256, args.receiver_sha256]}
        file = args.out / "sender-update.pt"
        with file.open("xb") as f:
            torch.save(state, f)
        saved = torch.load(file, map_location=args.device, weights_only=True)
        restored = SharedSender(center).to(args.device)
        restored.load_state_dict(saved["sender"])
        same = sum(torch.equal(sender(h), restored(h)) for hs, _, _ in batch for h in hs)
        check(same == 12, "reopened sender differs on a physical event")
        return {"backend": backend, "device": args.device, "fit_pairs": 6, "physical_events": 12,
                "readout_sites": [24, 30], "slots": 8, "width": width, "wire_dtype": "bfloat16",
                "shape_per_event": [8, width], "optimizer_steps": 1, "exact_reopened_events": same,
                "sender_parameters": sum(p.numel() for p in sender.parameters()),
                "parameter_change_l2": delta.item(), "changed_bf16_events": changed,
                "gradient_norms": grad, "local_loss_before": before.item(), "local_loss_after": after.item(),
                "sha256": sha(file), "capture_hashes": saved["capture_hashes"],
                "scope": "paired cached activation fit, auxiliary reader, no bridged language forward or evaluation"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "receiver", "train", "pilot", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    for name in ("source", "receiver"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--run", help="both physical captures must match this preassigned job")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-fixture", action="store_true")
    args = parser.parse_args()
    result = run(args)
    with (args.out / "result.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(result, allow_nan=False))
