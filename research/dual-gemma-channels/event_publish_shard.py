"""Resume and authenticate native right-event receipts on a filesystem with atomic links."""
from contextlib import contextmanager
from pathlib import Path
import json
import os
import re

import torch

from event_publish_plan import atomic_json, event_order, folder
from native_alignment import read_row
from pilot_inputs import ASSETS, REV, SHARDS, check_expansion, file_sha, require
from pilot_worker import tensor_sha
from sender_recapture_custody import INDEX_FILE, PARAMS


@contextmanager
def exclusive(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".writer.lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            if not handle.seek(0, os.SEEK_END):
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield  # Closing the file releases the lock, including on process death.


def runtime_fields(meta):
    identity = {k: meta[k] for k in ("device", "worker", "engine_version", "verified_model_files")}
    worker, device = identity["worker"], identity["device"]
    require(meta["verified_model_files"] == ASSETS | SHARDS | {"model.safetensors.index.json": INDEX_FILE}
            and worker["model_class"] == "Gemma4ForConditionalGeneration"
            and worker["global_sites"] == [6, 12, 18, 24, 30] and worker["packed_methods"]
            and meta["engine_version"].split("+")[0] == "0.32.0"
            and device["uuid"] and worker["device_capability"] == device["sm"], "unrecognized native execution")
    return identity


def input_record(pair, index, original):
    item = pair["members"][index]
    return {"event": item["event"], "pair": pair["pair"], "member": index, "kind": "right",
            "original_uid": original["uid"], "original_tokens": original["tokens"],
            "rendered_tokens": original["tokens"], "expanded_ids_sha256": original["expanded_ids_sha256"],
            "lexical_ids_sha256": original["lexical_sha256"],
            "png_sha256": item["png_sha256"], "pixel_sha256": item["pixel_sha256"]}


def check_event(root, desc, pair, index, original, run, *, common_state=None):
    item = pair["members"][index]
    event = item["event"]
    ext = f"{run}-source-right-{event}-{desc['nonce']}"
    uid = desc["physical_uid"]
    require(re.fullmatch(r"[a-f0-9]{32}", desc["nonce"]) and
            (uid == ext or re.fullmatch(re.escape(ext) + r"-[0-9a-f]{8}", uid))
            and uid != original["uid"], "run/event/nonce do not own this second physical request")
    require((desc["kind"], desc["key"], desc["pair"], desc["event"], desc["target"]) ==
            ("right", event, pair["pair"], event, item["target"]), "wrong physical event or member")
    raw = read_row(root, desc, (pair["pair"], event, original["lexical_sha256"], item["png_sha256"]),
                   "vllm-modelopt", 2816)
    actual = raw["actual"]
    require(actual["external_uid"] == ext and actual["batch"]["uid"] == uid
            and desc["length"] == original["tokens"] and desc["last_position"] == original["last_position"]
            and desc["last_token"] == original["last_token"] and desc["expanded_ids_sha256"] == original["expanded_ids_sha256"]
            and desc["image_rows"] == original["image_rows"] and bool(desc["image_rows"])
            and desc["rgb_sha256"] == item["pixel_sha256"] and actual["pixels"] == original["applied_pixels"]
            and tensor_sha(actual["patch_positions"]) == original["patch_positions_sha256"],
            "different original positions, applied pixels or patch locations")
    from types import SimpleNamespace
    indices = check_expansion(SimpleNamespace(image=True, lexical=raw["lexical_ids"], key=event),
                              actual["embed_ids"].tolist())
    require(indices == desc["image_rows"], "wrong multimodal token expansion")
    require(all(torch.isfinite(actual[f"layer_{k}"]).all().item() for k in (24, 30)),
            "nonfinite unpooled right state")
    layers = [tensor_sha(actual[f"layer_{k}"]) for k in (24, 30)]
    if common_state is not None:
        require((common_state.event, common_state.pair, common_state.run, common_state.uid, common_state.source_sha256) ==
                (event, pair["pair"], run, uid, desc["sha256"])
                and [tensor_sha(common_state.hidden[:, j]) for j in (0, 1)] == layers,
                "original open_events and native row disagree")
    return {"uid": uid, "old_uid": original["uid"], "layers": layers}


def verify_shard(root, digest, book, job, source, book_sha, *, common=None, pilot=False):
    from sender_recapture_custody import artifact
    doc = artifact(root / "complete.json", digest)
    require(doc["status"] == "COMPLETE" and doc["stage"] == "returned" and doc["revision"] == REV
            and doc["backend"] == "vllm-modelopt" and doc["role"] == "source" and doc["run"] == book["run"]
            and doc["weight_updates"] == 0 and doc["inputs_sha256"] == source.data_sha, "wrong native result")
    runtime_fields(doc)
    if pilot:
        require(book["panel"] == "twelve" and len(book["jobs"]) == 1 and doc["capture_parameters_sha256"] == PARAMS,
                "expected the original 24-event capture")
    else:
        require((doc["book_sha256"], doc["split"], doc["shard"], doc["original_source_sha256"]) ==
                (book_sha, job["split"], job["number"], source.sha), "wrong native shard provenance")
    n = 2 * len(job["pairs"])
    require(len(doc["rows"]) == len(doc["input_records"]) == doc["actual_event_requests"] == n, "partial native return")
    uids, originals, rows, tokens = set(), set(), {}, 0
    for p, key in enumerate(job["pairs"]):
        pair, traces = source.pair(key)
        for i, old in enumerate(traces):
            event = pair["members"][i]["event"]
            row = doc["rows"][2*p+i]
            rec = doc["input_records"][2*p+i]
            require(input_record(pair, i, old).items() <= rec.items(),
                    "different registered member or physical input")
            item = check_event(root, row, pair, i, old, book["run"],
                               common_state=common[event] if common is not None else None)
            rows[event] = item
            uid = item["uid"]
            originals.add(item["old_uid"])
            require(uid not in uids, "reused native UID")
            uids.add(uid)
            tokens += row["length"]
    require(uids.isdisjoint(originals), "reused an original capture UID")
    return uids, tokens, rows


def recovered_row(root, event):
    """A complete raw file can be recovered offline before issuing another forward."""
    name = "right-" + event + ".pt"
    path = root / name
    require(path.is_file(), "unresolved native request, no automatic replay: " + event)
    raw = torch.load(path, map_location="cpu", weights_only=True)
    return dict(raw["row"], file=name, sha256=file_sha(path))


async def collect_job(root, job, book, book_sha, source, archive, get_session):
    native = root / folder(job)
    with exclusive(native.parent):
        native.mkdir(exist_ok=True)
        state = native.parent / "progress"
        state.mkdir(exist_ok=True)
        binding = {"book_sha256": book_sha, "split": job["split"], "shard": job["number"],
                   "original_source_sha256": source.sha, "run": book["run"]}
        atomic_json(state / "scope.json", binding)
        final = native / "complete.json"
        if final.exists():
            digest = file_sha(final)
            verify_shard(native, digest, book, job, source, book_sha)
            return digest
        # Preflight all dormant intents, including an unfinished event later in this shard.
        for _, _, event in event_order(job, source.raw):
            pending = (state / (event + ".intent.json")).is_file()
            raw_exists = (native / ("right-" + event + ".pt")).is_file()
            done = (state / (event + ".done.json")).is_file()
            require(pending == raw_exists and (not done or pending),
                    "unresolved native request or unowned file, no automatic replay: " + event)
        rows, records, uids = [], [], set()
        for key in job["pairs"]:
            pair, traces = source.pair(key)
            for i, old in enumerate(traces):
                rec = input_record(pair, i, old)
                event = rec["event"]
                intent = state / (event + ".intent.json")
                done = state / (event + ".done.json")
                request = dict(binding, **rec)
                if intent.exists():
                    require(json.loads(intent.read_bytes()) == request, "foreign unfinished event")
                    if done.exists():
                        row = json.loads(done.read_bytes())
                    else:
                        row = recovered_row(native, event)
                else:
                    take, runtime = await get_session()
                    atomic_json(state / "runtime.json", runtime_fields(runtime))
                    atomic_json(intent, request)
                    actual, row = await take(pair, i, archive, old, out=native)
                    require(rec.items() <= actual.items(), "input readback differs from original event")
                uid = check_event(native, row, pair, i, old, book["run"])["uid"]
                require(uid not in uids, "reused request inside shard")
                uids.add(uid)
                if not done.exists():
                    with (native / row["file"]).open("r+b") as h:
                        os.fsync(h.fileno())
                    atomic_json(done, row)
                rows.append(row)
                records.append(rec)
        stored_runtime = runtime_fields(json.loads((state / "runtime.json").read_bytes()))
        atomic_json(final, {**binding, **stored_runtime, "status": "COMPLETE", "stage": "returned",
                            "revision": REV, "inputs_sha256": source.data_sha, "role": "source", "backend": "vllm-modelopt",
                            "input_records": records, "rows": rows, "actual_event_requests": len(rows), "weight_updates": 0})
        return file_sha(final)
