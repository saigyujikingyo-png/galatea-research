"""Read authenticated event-only states and capture additional registered right events in independent shards."""
from functools import lru_cache
import re
import json
from pathlib import Path

import torch
from campaign_plan import canonical
from pilot_inputs import ASSETS, REV, SHARDS, file_sha, require
from pilot_worker import tensor_sha
from sender_module import RightEvent


def json_read(path):
    return json.loads(Path(path).read_bytes())


def enrollment(plan, cache, raw, split, keys):
    entries = {}
    for key in keys:
        require(key in plan["splits"][split]["pairs"], "pair outside registered split")
        old = cache._load("source", key)
        physical = raw[key]
        for member, item in enumerate(physical["members"]):
            event = item["event"]
            trace = old["source_trace"][member]
            require(event not in entries and old["events"][member] == trace["event"] == event
                    and old["targets"][member] == item["target"] and old["family"] == physical["family"]
                    and old["pair"] == key and trace["kind"] == "right", "incorrect source member or family")
            entries[event] = {"pair": key, "member": member, "old_uid": trace["uid"],
                              "target": item["target"], "png_sha256": item["png_sha256"],
                              "rgb_sha256": item["pixel_sha256"], "tokens": trace["tokens"],
                              "lexical_sha256": trace["lexical_sha256"], "expanded_sha256": trace["expanded_ids_sha256"],
                              "old_layers": trace.get("hidden_sha256"), "old_wire": tensor_sha(old["wires"][member])}
    return entries


def verify_event(row, request, event, width):
    hidden = row["hidden"]
    require(row["event"] == event and row["pair"] == request["pair"] and row["member"] == request["member"]
            and row["old_uid"] == request["old_uid"] and row["uid"] and row["run"]
            and row["lexical_sha256"] == request["lexical_sha256"]
            and row["expanded_sha256"] == request["expanded_sha256"]
            and row["png_sha256"] == request["png_sha256"] and row["rgb_sha256"] == request["rgb_sha256"]
            and hidden.dtype == torch.bfloat16 and hidden.shape == (request["tokens"], 2, width)
            and torch.isfinite(hidden).all().item()
            and [tensor_sha(hidden[:, i]) for i in (0, 1)] == row["layers"],
            "wrong event, member, token stream, image, capture or right layer")
    if row["uid"] == request["old_uid"] and request["old_layers"]:
        require(row["layers"] == [request["old_layers"][k] for k in ("24", "30")],
                "claimed original UID has different hidden-state bytes")
    return RightEvent(event, row["pair"], row["run"], row["uid"], row["source_sha256"], REV, hidden)


class Rights:
    def __init__(self, entries, requests, width, sources_sha):
        self.entries, self.requests = entries, requests
        self.width, self.sources_sha = width, sources_sha
        require(set(entries) == set(requests), "incomplete or excess registered right events")

    @lru_cache(maxsize=10)
    def right(self, event):
        root, desc = self.entries[event]
        path = root / ("event-" + event + ".pt")
        require(file_sha(path) == desc["sha256"], "changed reduced event bytes")
        row = torch.load(path, map_location="cpu", weights_only=True)
        require(row["uid"] == desc["uid"] and row["run"] == desc["run"], "event file belongs to another capture")
        return verify_event(row, self.requests[event], event, self.width)


def load_shards(paths, requests, split, width, parent_sha, fixture):
    entries, uids, origins = {}, set(), []
    for path, digest in paths:
        path = Path(path)
        require(file_sha(path) == digest, "changed physical-rights receipt")
        doc = json_read(path)
        require(doc["format"] == "galatea.paired-sender.rights.v1" and doc["status"] == "COMPLETE"
                and doc["index_sha256"] == parent_sha and doc["split"] == split and doc["fixture"] is fixture,
                "different cache parent, scope or split")
        for event, desc in doc["events"].items():
            require(event in requests and event not in entries and desc["uid"] not in uids
                    and desc["run"] == doc["run"] and desc["pair"] == requests[event]["pair"]
                    and desc["member"] == requests[event]["member"], "duplicate or misassigned physical event")
            uids.add(desc["uid"])
            entries[event] = (path.parent, desc)
        origins.append(digest)
    return Rights(entries, requests, width, canonical(sorted(origins)))


def save_event(out, request, event, *, hidden, run, uid, source_sha, lexical, expanded, png, rgb, width):
    row = {"event": event, "pair": request["pair"], "member": request["member"], "old_uid": request["old_uid"],
           "run": run, "uid": uid, "source_sha256": source_sha, "lexical_sha256": lexical, "expanded_sha256": expanded,
           "png_sha256": png, "rgb_sha256": rgb, "layers": [tensor_sha(hidden[:, i]) for i in (0, 1)], "hidden": hidden}
    require(len(source_sha) == 64, "missing physical source digest")
    verify_event(row, request, event, width)
    path = out / ("event-" + event + ".pt")
    with path.open("xb") as stream:
        torch.save(row, stream)
    return {"pair": request["pair"], "member": request["member"], "uid": uid, "run": run, "sha256": file_sha(path),
            "new_layers": row["layers"], "old_layers": request["old_layers"],
            "source_sha256": source_sha, "old_uid": request["old_uid"], "same_old_uid": uid == request["old_uid"]}


def capture_shard(args, plan, cache, raw, entry_keys, parent_sha):
    from native_alignment import read_row
    requests = enrollment(plan, cache, raw, args.split, entry_keys)
    records, uids = {}, set()
    width = 16 if args.cpu_fixture else 2816
    def accept(event, hidden, row, source_sha):
        require(row["physical_uid"] not in uids and event not in records and row["target"] == requests[event]["target"],
                "duplicate capture, wrong registered target or wrong member")
        uids.add(row["physical_uid"])
        records[event] = save_event(args.out, requests[event], event, hidden=hidden, run=args.run,
                    uid=row["physical_uid"], source_sha=source_sha, lexical=row["lexical_ids_sha256"],
                    expanded=row["expanded_ids_sha256"], png=row["png_sha256"], rgb=row["rgb_sha256"], width=width)

    if args.import_common:
        from sender_recapture_custody import open_events
        path, digest = args.import_common
        common, states, _ = open_events(Path(path).parent, digest)
        require(Path(path).name == "complete.json" and args.split == "fit" and not args.cpu_fixture
                and common["index_sha256"] == parent_sha and common["native_run"] == args.run
                and set(states) == set(requests), "different recapture or registered event set")
        for event, state in states.items():
            r = common["events"][event]
            q = requests[event]
            digests = r["input_sha256"]
            require(q["pair"] == state.pair == r["pair"] and q["member"] == r["member"] and q["old_uid"] == r["old_uid"]
                    and q["old_wire"] == r["wire"]["old_sha256"] and
                    all(q["old_layers"][k] == r["layers"][k]["old_sha256"] for k in ("24","30")),
                    "old fit cache differs from the shared recapture")
            desc = {"physical_uid":state.uid,"target":q["target"],"lexical_ids_sha256":digests["lexical"],
                    "expanded_ids_sha256":digests["physical_ids"],"png_sha256":digests["png"],"rgb_sha256":digests["rgb"]}
            accept(event, state.hidden, desc, state.source_sha256)
    elif args.import_native is not None:
        require(not args.cpu_fixture and file_sha(args.import_native) == args.import_sha256, "wrong signed native return")
        meta = json_read(args.import_native)
        require(meta["run"] == args.run and meta["role"] == "source" and meta["backend"] == "vllm-modelopt"
                and meta.get("revision", meta.get("asset_revision")) == REV and meta["status"] == "COMPLETE",
                "different native backend, model, role or run")
        from campaign_plan import DEV, TRAIN
        require(meta["inputs_sha256"] == (DEV if args.split == "dev" else TRAIN)
                and meta["verified_model_files"] == ASSETS | SHARDS | {"model.safetensors.index.json":
                    "ac5e677ed9f8d9b689170bbae0c88ce163e284d02b09100e14afddaa9ec4a15c"}
                and meta["stage"] == "returned" and meta["weight_updates"] == 0
                and meta["actual_event_requests"] == len(requests)
                and meta["worker"]["model_class"] == "Gemma4ForConditionalGeneration"
                and meta["worker"]["packed_methods"] and meta["worker"]["global_sites"] == [6,12,18,24,30],
                "unregistered native source model, split, kernel or row count")
        rows = {r["event"]: r for r in meta["rows"]}
        require(len(rows) == len(meta["rows"]) and set(rows) == set(requests), "wrong native event set")
        for event, row in rows.items():
            q = requests[event]
            data = read_row(args.import_native.parent, row, (q["pair"], event, q["lexical_sha256"], q["png_sha256"]),
                            "vllm-modelopt", width)
            a = data["actual"]
            old = cache._load("source", q["pair"])["source_trace"][q["member"]]
            uid = args.run + "-source-right-" + event + "-" + row["nonce"]
            require(re.fullmatch(r"[0-9a-f]{32}", row["nonce"]) and row["kind"] == "right" and row["key"] == event
                    and a["external_uid"] == uid and re.fullmatch(re.escape(uid) + r"(?:-[0-9a-f]{8})?", row["physical_uid"])
                    and row["last_token"] == old["last_token"] and row["image_rows"] == old["image_rows"]
                    and a["pixels"] == old["applied_pixels"]
                    and tensor_sha(a["patch_positions"]) == old["patch_positions_sha256"],
                    "different physical UID, right role, positions or processed image")
            accept(event, torch.stack([a["layer_24"], a["layer_30"]], dim=1), row, row["sha256"])
    elif args.cpu_fixture:
        for event,q in requests.items():
            gen = torch.Generator().manual_seed(int(canonical(["fixture", event])[:15], 16))
            h = torch.randn(q["tokens"], 2, width, generator=gen).bfloat16()
            desc = dict(physical_uid="fixture-" + event, target=q["target"], lexical_ids_sha256=q["lexical_sha256"],
                        expanded_ids_sha256=q["expanded_sha256"], png_sha256=q["png_sha256"], rgb_sha256=q["rgb_sha256"])
            accept(event, h, desc, tensor_sha(h))
    else:
        raise ValueError("import the already returned, independently signed native capture")
    require(set(records) == set(requests), "incomplete capture shard")
    return {"format":"galatea.paired-sender.rights.v1","status":"COMPLETE","run":args.run,"split":args.split,
            "fixture":args.cpu_fixture,"index_sha256":parent_sha,"events":records,
            "new_model_requests":0,
            "import_sha256":args.import_common[1] if args.import_common else args.import_sha256}
