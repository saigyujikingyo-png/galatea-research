"""Offline blind-event sender distillation on registered physical training pairs."""
import argparse
import importlib.util
import json
import math
import time
from pathlib import Path

import torch

from campaign_cache import json_new
from campaign_plan import TRAIN, canonical, raw_index, read
from pilot_inputs import REV, file_sha, require
from pilot_worker import same, tensor_sha
from sender_module import DeployedSender, EventSender, RightEvent, SenderOptions


def oracle_module():
    path = Path(__file__).resolve().parents[1] / "dual-gemma-oracle" / "oracle_slots.py"
    # Git worktrees may use CRLF. Verify the Git blob bytes after LF normalization.
    import hashlib
    digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    require(digest == "8c9247fa8a3b11d868e7128bcb9755c22f21c489674f96c8cdc58b820914414f",
            "different registered O/S teacher arithmetic")
    spec = importlib.util.spec_from_file_location("registered_sender_oracle_slots", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pair_components(wires):
    """Physical member order is fixed. Only each same-parity group mean enters the loss."""
    require(wires.ndim == 3 and wires.shape[:2] == (2, 8), "expected two physical eight-slot members")
    grouped = wires.float().reshape(2, 4, 2, wires.shape[-1]).mean(1)
    return ((grouped[0] - grouped[1]) * 0.5, (grouped[0] + grouped[1]) * 0.5)


def scale_record(square_sum, entries):
    require(entries > 0 and math.isfinite(square_sum) and square_sum >= 0, "invalid fit scale")
    rms = math.sqrt(square_sum / entries)
    return {"fit_rms": rms, "entries": entries, "zero_target": rms == 0.,
            "divisor": rms if rms else 1.}


def component_loss(predicted, target, scales):
    p, t = pair_components(predicted), pair_components(target)
    return [((x - y) / scales[name]["divisor"]).square().mean()
            for name, x, y in zip(("half_difference", "common"), p, t, strict=True)]


class StoredRights:
    """Read only full original right captures. The fitted cache authenticates both layer tensors."""
    def __init__(self, root, run):
        self.root, self.run = root, run

    def right(self, event):
        require(isinstance(event, str) and len(event) == 24 and all(c in "0123456789abcdef" for c in event),
                "invalid native event name")
        path = self.root / ("right-" + event + ".pt")
        body = torch.load(path, map_location="cpu", weights_only=True)
        row, actual = body["row"], body["actual"]
        require(row["kind"] == "right" and row["event"] == row["key"] == event
                and row["physical_uid"] == actual["batch"]["uid"], "wrong original right capture")
        hidden = torch.stack([actual["layer_24"], actual["layer_30"]], dim=1)
        return RightEvent(event, row["pair"], self.run, row["physical_uid"], file_sha(path), REV, hidden)


class FitPanel:
    def __init__(self, cache, raw, inputs, design, oracle, width, run):
        self.cache, self.raw, self.inputs = cache, raw, inputs
        self.oracle, self.width, self.run = oracle, width, run
        self.design = design
        self.keys = design["pairs"]
        pool, batches = design["donor_pool"], design["batches"]
        require(design["split"] == "fit" and cache.parts["source"][1]["split"] == "fit"
                and cache.parts["receiver"][1]["split"] == "fit", "only registered fit returns may train")
        require(self.keys and len(set(self.keys)) == len(self.keys) and len(set(pool)) == len(pool)
                and set(self.keys) <= set(pool) <= set(cache.pair_ids) & raw.keys(),
                "unregistered training pair or donor")
        require(batches and all(b and len(set(b)) == len(b) and set(b) <= set(self.keys) for b in batches)
                and set().union(*map(set, batches)) == set(self.keys), "wrong registered update panel")
        require(math.isfinite(design["lr"]) and design["lr"] > 0., "invalid sender learning rate")
        self.kinds = {p: raw[p]["kind"] for p in pool}

    def mapping(self, condition):
        return self.oracle.donor_map(self.design["donor_pool"], self.kinds, condition, "fit", self.design["seed"])

    def row(self, key):
        require(key in self.kinds, "unregistered training material")
        row, source = self.cache.pair(key), self.raw[key]
        events = [m["event"] for m in source["members"]]
        targets = [m["target"] for m in source["members"]]
        require(len(events) == len(set(events)) == 2 and row["pair"] == key and row["kind"] == source["kind"]
                and list(row["events"]) == events and list(row["targets"]) == targets,
                "different registered physical member order, training pair or kind")
        return row

    def initial_wire(self, row, member):
        return row['wires'][member]

    def rights(self, row):
        rights = []
        for i, event in enumerate(row["events"]):
            state = self.inputs.right(event)
            trace = row["source_trace"][i]
            require(state.pair == row["pair"] and state.event == trace["event"] == trace["key"] == event
                    and trace["kind"] == "right" and trace["pair"] == row["pair"] and trace["target"] == row["targets"][i]
                    and state.uid == trace["uid"] and state.run == self.run and state.encoder == REV,
                    "right source belongs to a different event, member or execution")
            original = trace.get("original")
            if original:
                require(original["run"] == state.run and original["role"] == "source"
                        and original["physical_uid"] == state.uid and original["file_sha256"] == state.source_sha256,
                        "right capture differs from the imported native receipt")
            require(state.hidden.dtype == torch.bfloat16 and tuple(state.hidden.shape) == (trace["tokens"], 2, self.width)
                    and state.hidden.device.type == "cpu" and not state.hidden.requires_grad
                    and torch.isfinite(state.hidden).all().item()
                    and all(tensor_sha(state.hidden[:, j]) == trace["hidden_sha256"][layer]
                            and list(state.hidden[:, j].shape) == trace["hidden_rows"][layer]
                            for j, layer in enumerate(("24", "30"))),
                    "missing or altered original token positions or layer states")
            rights.append(state)
        require(rights[0].uid != rights[1].uid, "duplicate physical member request")
        return rights

    @torch.no_grad()
    def target(self, row, donor_key):
        donor = row if donor_key == row["pair"] else self.row(donor_key)
        require(row["kind"] == donor["kind"] and
                (donor is row or set(row["events"]).isdisjoint(donor["events"])), "wrong same-kind donor")
        return self.oracle.oracle_slots(row, donor, self.width, physical=True)


def preflight(panel, base, mapping):
    sums = [0., 0.]
    entries = 0
    evidence = []
    uids, events = set(), set()
    with torch.no_grad():
        for key in panel.keys:
            row = panel.row(key)
            rights = panel.rights(row)
            for i, state in enumerate(rights):
                require(state.uid not in uids and state.event not in events, "same physical right counted twice")
                uids.add(state.uid)
                events.add(state.event)
                original, _ = base.encode(state)
                require(same(original, panel.initial_wire(row, i)), "native frozen eight slots do not reproduce")
            actual, records = panel.target(row, key)
            parts = pair_components(actual)
            for i, component in enumerate(parts):
                sums[i] += component.double().square().sum().item()
            entries += parts[0].numel()
            if mapping[key] != key:
                _, records = panel.target(row, mapping[key])
            evidence.append({"pair": key, "kind": row["kind"], "donor": mapping[key], "teacher": records,
                             "scale_O_slots_sha256": [tensor_sha(member) for member in actual],
                             "rights": [{"event": s.event, "uid": s.uid, "sha256": s.source_sha256}
                                        for s in rights]})
    scales = dict(zip(("half_difference", "common"), (scale_record(s, entries) for s in sums), strict=True))
    return scales, evidence


def update(sender, optimizer, panel, batch, mapping, scales):
    start = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    values = [0., 0.]
    names = dict(sender.named_parameters())
    before = {key: param.detach().clone() for key, param in names.items() if param.requires_grad}
    for key in batch:
        row = panel.row(key)
        rights = panel.rights(row)
        target, _ = panel.target(row, mapping[key])
        prediction = torch.stack([sender.encode(right)[0] for right in rights])
        losses = component_loss(prediction, target, scales)
        objective = sum(losses) / len(batch)
        require(torch.isfinite(objective).item(), "nonfinite sender objective")
        objective.backward()
        for i, loss in enumerate(losses):
            values[i] += loss.item() / len(batch)
    gradients = {}
    for k in before:
        grad = names[k].grad
        require(grad is not None and torch.isfinite(grad).all().item(), "missing or nonfinite sender gradient")
        gradients[k] = {"norm": grad.double().norm().item(), "nonzero": grad.count_nonzero().item(),
                        "sha256": tensor_sha(grad)}
    optimizer.step()
    changed = {}
    for k, initial in before.items():
        weight = names[k].detach()
        require(torch.isfinite(weight).all().item(), "nonfinite sender coefficient")
        changed[k] = {"changed": (weight != initial).sum().item(), "delta_norm": (weight - initial).double().norm().item(),
                      "sha256": tensor_sha(weight)}
    return {"pairs": list(batch), "members": len(batch) * 2, "half_difference_loss": values[0], "common_loss": values[1],
            "gradients": gradients, "parameters": changed, "seconds": time.perf_counter() - start}


def fit(panel, original, original_sha, condition, binding, out):
    start = time.perf_counter()
    require(condition in ("O", "S"), "unknown teacher condition")
    out.mkdir(parents=True, exist_ok=False)
    try:
        sender = EventSender.from_original(original, original_sha, SenderOptions(), trainable=True)
        mapping = panel.mapping(condition)
        scales, sources = preflight(panel, sender, mapping)
        scope = dict(binding, condition=condition, split="fit", scale_source="registered_O_pairs",
                     registration_sha256=canonical(panel.design), original_sender_sha256=original_sha)
        json_new(out / "targets.json", {"sources": sources, "scales": scales, "binding": scope})
        prepared_s = time.perf_counter() - start
        optimizer = torch.optim.AdamW(sender.parameter_groups(), lr=panel.design["lr"], weight_decay=0.)
        steps = []
        for number, batch in enumerate(panel.design["batches"], 1):
            result = update(sender, optimizer, panel, batch, mapping, scales)
            path = out / f"step-{number:06d}.json"
            json_new(path, result)
            steps.append(file_sha(path))
        training = dict(scope, steps=steps, targets_sha256=file_sha(out/"targets.json"))
        digest = sender.save(out/"event-sender.pt", original_sha=original_sha, training=training)
        deployed = DeployedSender.open(original, original_sha, learned=out/"event-sender.pt", learned_sha=digest,
                                      expected_training=scope)
        publications = []
        for key in panel.keys:
            rights = panel.rights(panel.row(key))
            for state in rights:
                handle, payload, readout = deployed.build_publication(state, session="distill-export-check",
                        version=1, source="registered-right", visible_ns=0, expires_ns=100, third_party=False)
                with torch.no_grad():
                    expected, _ = sender.encode(state)
                require(same(expected.unsqueeze(0), payload), "cold sender publication differs")
                publications.append({"pair": key, "event": handle.event, "payload_sha256": tensor_sha(payload),
                                     "right_uid": readout["source_uid"]})
        completion = dict(training, status="MEASURED", updates=len(steps),
                raw_full_slot_count=8, group_members_per_layer=4, actual_train_members=2*sum(map(len,panel.design["batches"])),
                trainable_parameters=sum(p.numel() for p in sender.parameters() if p.requires_grad),
                receiver_updates=0, gpu_calls=0, export_sha256=digest, cold_publications=publications,
                preflight_seconds=prepared_s, wall_seconds=time.perf_counter()-start)
        json_new(out/"complete.json", completion)
        return completion
    except Exception as exc:
        json_new(out/"failed.json", {"condition": condition, "error": repr(exc), "binding": binding})
        raise

PILOT_PLAN = "a790be99bef139683a847a71b27322ed9dd470a63533f5658e472b5f3b028c93"
PILOT_INDEX = "2cf88dde4c61b72007e983ab22e38a79a3d331d9c37159b1772123165634c1ae"
FULL_PLAN = "51c6faefc2e17b25ff2c08409f5505df117069400793e2b761f00101aaa9eccb"
FULL_INDEX = "64b77580425febdc79f478a17c11e172857a92f4e53511b79682c741248e4298"


def import_pilot_subset(args, plan, design, raw, inputs):
    """Project an expressly registered fit subset from its original physical takes."""
    import zipfile
    from types import SimpleNamespace
    from transformers import AutoProcessor
    from campaign_cache import collect_pair, read_sender
    from campaign_import_pilot import check_plan
    from campaign_native_cache import check_pair
    from pilot_inputs import inputs_identity

    check_plan(plan, json.loads(args.pilot.read_bytes()))
    archive = inputs.archive
    signed = json.loads(args.index.read_bytes()) if file_sha(args.index) == args.index_sha256 else {}
    require(signed.get("plan_sha256") == args.plan_sha256 and "fit" in signed["parts"],
            "registered parent index is absent or belongs to another plan")
    expected = inputs_identity(args.processor, weights=(args.processor/"model.safetensors.index.json").is_file())
    require(all(archive.verified.get(k) == v for k,v in expected.items()), "wrong processor for the parent captures")
    processor = AutoProcessor.from_pretrained(str(args.processor), local_files_only=True, trust_remote_code=False)
    base, _ = read_sender(args.sender, plan)
    role_rows = {}
    split = plan["splits"]["fit"]["pairs"]
    require(design["split"] == "fit" and set(design["donor_pool"]) <= set(split),
            "can only import members already registered in the pilot fit split")
    meta = {"split":"fit", "run":inputs.run, "runtime_identity":{"backend":"vllm-modelopt",
            "native_run":inputs.run, "native_manifests":archive.digests}}
    rows = {}
    # Each native take is unpacked once by the original collector. Repeated training steps reuse those rows.
    with zipfile.ZipFile(args.train) as data, torch.no_grad():
        for key in design["donor_pool"]:
            sides = {}
            for role in ("source","receiver"):
                opts = SimpleNamespace(role=role, run=inputs.run, split="fit")
                binding = canonical([args.plan_sha256,args.index_sha256,args.registration_sha256,role,"fit",key,archive.digests])
                sides[role] = collect_pair(opts,raw[key],data,None,processor,None,base,binding,observe=archive.observe)
            a,b = sides["source"],sides["receiver"]
            check_pair(a,b,meta)
            rows[key] = b | {"wires":a["wires"], "source_trace":a["source_trace"]}
            role_rows[key] = {role:[{k:v for k,v in t["original"].items()} for t in traces]
                              for role,traces in (("source",a["source_trace"]),("receiver",[*b["donor_trace"],b["question_trace"]]))}
    return SimpleNamespace(pair=rows.__getitem__, pair_ids=split, parts={r:(None,meta) for r in ("source","receiver")},
            manifest_sha256=canonical(role_rows), source_sha256=archive.digests["source"],
            receiver_sha256=archive.digests["receiver"])


def run(args):
    setup_start = time.perf_counter()
    require(not args.out.exists(), "output directory already exists")
    from bridge_campaign import indexed
    require((args.plan_sha256,args.index_sha256) in ((PILOT_PLAN,PILOT_INDEX), (FULL_PLAN,FULL_INDEX)),
            "expected the registered pilot or full-training fit index")
    if args.plan_sha256 == PILOT_PLAN:
        require((args.source_sha256, args.receiver_sha256) == (
            "7204045ea3b48e971c7982735452fd1047048fd59d033bed5ca3a24e7b1d74fe",
            "7e2421cd63a69f0e461ad769435ab8127a83be066d9a0eacc1574630161e5de9"),
            "different original native manifests for this registered pilot index")
    plan = read(args.plan, args.plan_sha256)
    raw, _ = raw_index(args.train, TRAIN)
    require(file_sha(args.registration) == args.registration_sha256, "wrong preregistered fit design")
    design = json.loads(args.registration.read_bytes())
    require(design["plan_sha256"] == args.plan_sha256 and design["index_sha256"] == args.index_sha256
            and design["format"] == "galatea.sender-distill.fit.v1", "registration belongs to a different fit index")
    require(file_sha(args.sender) == plan["sender_sha256"], "wrong frozen parent sender")
    pool = design["donor_pool"]
    require(design["split"] == "fit" and set(design["pairs"]) <= set(pool) <= set(plan["splits"]["fit"]["pairs"]),
            "teacher pool is outside the registered fit split")
    oracle = oracle_module()
    oracle.donor_map(pool, {k:raw[k]["kind"] for k in pool}, args.condition, "fit", design["seed"])
    cache = None
    if args.processor is None:
        cache = indexed(args.index, args.index_sha256, plan, args.plan_sha256, "fit")
        require(cache.parts["source"][1]["runtime_identity"]["backend"] == "vllm-modelopt", "native parent required")
    if args.plan_sha256 == PILOT_PLAN:
        from sender_inputs import PilotSenderInputs
        require(all(x is not None for x in (args.pilot,args.source,args.source_sha256,args.receiver,args.receiver_sha256)),
                "pilot requires original native source and receiver receipts")
        require(args.event_root is None, "pilot takes use their registered native manifests")
        inputs = PilotSenderInputs(args)
        if cache is None:
            cache = import_pilot_subset(args, plan, design, raw, inputs)
        inputs.bind_cache(cache)
    else:
        require(cache is not None, "full fit requires its original authenticated fit cache")
        require(args.event_root is not None, "full fit requires actual per-token right PTs for each registered student event")
        inputs = StoredRights(args.event_root, cache.parts["source"][1]["run"])
    panel = FitPanel(cache, raw, inputs, design, oracle, 2816, inputs.run)
    binding = {"run":args.run,"plan_sha256":args.plan_sha256,"index_sha256":args.index_sha256,
               "fit_cache_sha256":cache.manifest_sha256,"registration_file_sha256":args.registration_sha256,
               "native_run":inputs.run,"source_receipt_sha256":cache.source_sha256,"receiver_receipt_sha256":cache.receiver_sha256,
               "material_origin":"reimported_registered_native_subset" if args.processor is not None else "existing_fit_cache"}
    setup_seconds = time.perf_counter() - setup_start
    result = fit(panel,args.sender,plan["sender_sha256"],args.condition,binding,args.out)
    json_new(args.out/"timing.json", {"receipt_sha256":file_sha(args.out/"complete.json"),
            "input_setup_seconds":setup_seconds, "fit_and_cold_seconds":result["wall_seconds"],
            "run_wall_seconds":time.perf_counter()-setup_start, "threads":torch.get_num_threads(), "device":"cpu"})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "index", "train", "sender", "registration", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    for key in ("plan", "index", "registration"):
        parser.add_argument("--"+key+"-sha256", required=True)
    for key in ("pilot", "source", "receiver", "event-root", "processor"):
        parser.add_argument("--"+key, type=Path)
    for key in ("source-sha256", "receiver-sha256"):
        parser.add_argument("--"+key)
    parser.add_argument("--condition", required=True, choices=("O","S"))
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    require(args.run.strip(), "missing run identity")
    torch.set_num_threads(1)
    try:
        run(args)
    except Exception as exc:
        if not args.out.exists():
            try:
                args.out.mkdir(parents=True, exist_ok=False)
            except FileExistsError:
                raise exc
            json_new(args.out/"failed.json", {"status":"INPUT_REFUSED", "condition":args.condition,
                    "run":args.run, "registration_sha256":args.registration_sha256, "error":repr(exc), "updates":0})
        raise


if __name__ == "__main__":
    main()
