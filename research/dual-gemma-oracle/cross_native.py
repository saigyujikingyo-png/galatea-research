"""Capture the three registered fit-12 donor layouts in one native GB10 session."""
import asyncio
from contextlib import ExitStack
import hashlib
import math
import os
from pathlib import Path
import re
from unittest.mock import patch
from uuid import UUID
from zipfile import ZipFile

from cross_panel import COUNTS, TEACHERS, donor_text
from fixed_o300_records import require
from receiver_order_data import stem_order, utf8_sha


WIDTH = 2816
LAYERS = (24, 30)
IMAGE_FIELDS = ("png_sha256", "rgb_sha256", "applied_pixels", "patch_positions_sha256", "image_rows")
TOKEN_FIELDS = ("lexical_sha256", "expanded_ids_sha256", "tokens", "last_position", "last_token")


def _fit_input(trace, old):
    fields = ("backend", "kind", "key", "pair", "event", "target", *IMAGE_FIELDS)
    if trace["mode"] == "original":
        fields += TOKEN_FIELDS
    require(trace["fit_donor_uid"] == old["uid"] != trace["uid"]
            and all(trace[k] == old[k] for k in fields), "different signed fit donor or physical input")


def _check_modes(pair, modes, record):
    """Check the six nonce-bound takes using only their artifact and its external receipt."""
    import torch
    from pilot_inputs import CHOICES, IMAGE, ids_sha
    from pilot_worker import tensor_sha

    require(set(modes) == set(TEACHERS), "incomplete teacher layouts")
    events = modes["original"]["events"]
    require(len(events) == len(set(events)) == 2 and all(re.fullmatch("[0-9a-f]{24}", e) for e in events),
            "expected two distinct physical events")
    original = modes["original"]["donor_trace"]
    require(sorted(t["target"] for t in original) == [0, 1] and len({t["fit_donor_uid"] for t in original}) == 2,
            "invalid original targets or historical member UIDs")
    nonces = set()
    for mode in TEACHERS:
        donor = modes[mode]
        h = donor["teacher_h"]
        require(donor["pair"] == pair and donor["events"] == events and len(donor["donor_trace"]) == 2
                and h.shape == (2, 2, WIDTH) and h.dtype == torch.bfloat16 and h.device.type == "cpu"
                and torch.isfinite(h).all().item() and h.ne(0).any(dim=-1).all().item(),
                "wrong pair, members or L24/L30 tensor")
        for i, (event, t) in enumerate(zip(events, donor["donor_trace"], strict=True)):
            nonce, uid = t["nonce"], t["external_uid"]
            run = record["run"]
            target = original[i]["target"]
            require(t["backend"] == "vllm-modelopt" and t["kind"] == "donor" and t["mode"] == mode
                    and t["pair"] == pair and t["key"] == t["event"] == event and t["target"] == target
                    and t["display_target"] == {"original": target, "reversed": 1-target, "stem": None}[mode]
                    and t["device_uuid_sha256"] == record["device_uuid_sha256"]
                    and t["logical_uid"] == f"{run}/fit/{pair}/{mode}/{event}"
                    and re.fullmatch("[0-9a-f]{32}", nonce) and nonce not in nonces
                    and uid == f"{run}-{pair}-{mode}-{event}-{nonce}"
                    and re.fullmatch(re.escape(uid) + "(?:-[0-9a-f]{8})?", t["uid"]),
                    "misattributed or repeated teacher take")
            nonces.add(nonce)
            require(all(t[k] == original[i][k] for k in (*IMAGE_FIELDS, "fit_donor_uid", "history_sha256"))
                    and t["fit_donor_uid"] and t["fit_donor_uid"] != t["uid"], "changed donor image or history")
            pixels = t["applied_pixels"]
            require(isinstance(pixels, dict) and pixels["dtype"] in ("torch.bfloat16", "torch.float16", "torch.float32")
                    and len(pixels["shape"]) == 2 and min(pixels["shape"]) > 0
                    and re.fullmatch("[0-9a-f]{64}", pixels["sha256"]), "missing applied pixel evidence")
            lexical, expanded = t["lexical_ids"], t["expanded_ids"]
            require(ids_sha(lexical) == t["lexical_sha256"] and ids_sha(expanded) == t["expanded_ids_sha256"]
                    and lexical.count(IMAGE) == 1 and len(expanded) == t["tokens"] == t["last_position"] + 1
                    and expanded[-1] == t["last_token"] and t["image_rows"]
                    and [j for j, token in enumerate(expanded) if token == IMAGE] == t["image_rows"],
                    "wrong teacher token or image positions")
            for j, layer in enumerate(LAYERS):
                require(t["hidden_rows"][str(layer)] == [1, WIDTH]
                        and t["hidden_sha256"][str(layer)] == tensor_sha(h[i, j:j+1]),
                        "teacher tensor differs from its native layer read")
            require(all(re.fullmatch("[0-9a-f]{64}", t[k]) for k in
                        ("body_sha256", "rendered_sha256", "history_sha256", "projected_image_sha256",
                         "embeddings_sha256", "patch_positions_sha256", "png_sha256", "rgb_sha256", "logits_sha256"))
                    and t["candidate_ids"] == list(CHOICES) and len(t["candidate_logits"]) == 2
                    and all(math.isfinite(v) for v in t["candidate_logits"]) and t["vocab_size"] == 262144
                    and t["logits_dtype"] in ("torch.bfloat16", "torch.float16", "torch.float32")
                    and 0 <= t["emitted"] < t["vocab_size"], "missing teacher input or vocabulary evidence")
    for i in range(2):
        for field in ("body_sha256", "rendered_sha256", "lexical_sha256", "expanded_ids_sha256"):
            require(len({modes[m]["donor_trace"][i][field] for m in TEACHERS}) == len(TEACHERS),
                    "teacher layouts did not change the input")


def load_captured(out, key, record):
    """Open the signed pair on CPU; no fit cache, model, vLLM or device is needed."""
    import torch

    require(re.fullmatch("[0-9a-f]{24}", key) and record["file"] == key + ".pt"
            and re.fullmatch("[0-9a-f]{64}", record["device_uuid_sha256"]), "wrong teacher artifact identity")
    with (Path(out) / record["file"]).open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == record["sha256"], "teacher file SHA mismatch")
        stream.seek(0)
        modes = torch.load(stream, map_location="cpu", weights_only=True)
    _check_modes(key, modes, record)
    return modes


def load_teacher_pair(out, pair, record, case):
    """Additionally bind the freshly captured layouts to the receiver's signed fit pair."""
    modes = load_captured(out, pair, record)
    require(case["pair"] == pair and list(case["events"]) == modes["original"]["events"]
            and list(case["targets"]) == [t["target"] for t in modes["original"]["donor_trace"]],
            "fit member order or targets changed")
    for donor in modes.values():
        for trace, old in zip(donor["donor_trace"], case["donor_trace"], strict=True):
            _fit_input(trace, old)
    return modes


def _check_registered_input(actual, expected, prompt, mode):
    for field in ("lexical_sha256", "rendered_sha256", "expanded_ids_sha256", "body_sha256"):
        require(actual[field] == expected[field],
                f"teacher {prompt.pair}/{prompt.event}/{mode} differs from registration in {field}")


def _prepare(a, raw, fit, processor, registered_pairs):
    from campaign_cache import read_image, render
    from pilot_capture import cpu_prepare
    from pilot_inputs import ids_sha

    panel = {}
    with ZipFile(a.train) as images:
        for entry in registered_pairs:
            pair = entry["pair"]
            row, case = raw[pair], fit.pair(pair)
            members = row["members"]
            require(row["pair"] == case["pair"] == pair and list(case["events"]) == [m["event"] for m in members]
                    and list(case["targets"]) == [m["target"] for m in members] and len(members) == 2
                    and sorted(case["targets"]) == [0, 1] and stem_order(row["left"], row["options"]) == "none",
                    "wrong fit members or options already present in the stem")
            prepared = []
            for member, old, signed_member, signed_tokens in zip(
                    members, case["donor_trace"], entry["members"], entry["tokens"]["teachers"], strict=True):
                event = member["event"]
                require(re.fullmatch("[0-9a-f]{24}", event) and old["kind"] == "donor"
                        and old["key"] == old["event"] == event and old["pair"] == pair
                        and (old["png_sha256"], old["rgb_sha256"]) == (member["png_sha256"], member["pixel_sha256"]),
                        "wrong registered donor image or event")
                image = read_image(images, member)
                views = {}
                for mode in TEACHERS:
                    body = donor_text(row, member, mode)
                    prompt = render(processor.tokenizer, "donor", body, event, member, image, pair)
                    batch = cpu_prepare(processor, prompt)
                    actual = {"lexical_sha256": ids_sha(prompt.lexical), "rendered_sha256": utf8_sha(prompt.rendered),
                              "expanded_ids_sha256": ids_sha(batch["input_ids"][0].tolist()), "body_sha256": utf8_sha(body)}
                    expected = {**signed_tokens[mode], "body_sha256": signed_member["teacher_body_sha256"][mode]}
                    _check_registered_input(actual, expected, prompt, mode)
                    views[mode] = (prompt, body, expected)
                require(ids_sha(views["original"][0].lexical) == old["lexical_sha256"]
                        and len({tuple(p.lexical) for p, _, _ in views.values()}) == len(TEACHERS),
                        "original fit words changed or two teacher layouts tokenize identically")
                prepared.append((views, old, utf8_sha(member["history"])))
            panel[pair] = prepared
    events = [old["event"] for prepared in panel.values() for _, old, _ in prepared]
    require(len(set(events)) == COUNTS["matched_members"], "repeated teacher event across the fit panel")
    return panel


def _board(a):
    import torch

    expected = UUID(a.expected_uuid.lower().removeprefix("gpu-"))
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "select exactly one visible GB10")
    prop = torch.cuda.get_device_properties(0)
    actual = UUID(str(prop.uuid).lower().removeprefix("gpu-"))
    require(actual == expected and "gb10" in prop.name.lower() and (prop.major, prop.minor) == (12, 1),
            "actual GPU differs from the assigned GB10")
    return {"device": "gb10", "name": prop.name, "sm": [12, 1], "uuid_sha256": utf8_sha(str(actual))}


def _free_bytes(reserve_mib):
    import torch

    free, total = torch.cuda.mem_get_info(0)
    floor = reserve_mib * 1024**2
    require(free >= floor, f"actual free GB10 memory below the requested reserve: free={free}, total={total}, required={floor} bytes")
    return free


async def _observe(capture, processor, run, uuid_sha, mode, view, old, history_sha):
    from campaign_native_cache import native_values
    from pilot_inputs import ids_sha

    prompt, body, expected = view
    pair, event = prompt.pair, prompt.event
    logical = f"{run}/fit/{pair}/{mode}/{event}"

    def consume(fields, batch, nonce, emitted, uid):
        ids, h, logits, trace = native_values(prompt, fields, batch, nonce, emitted, uid, logical)
        display_target = {"original": old["target"], "reversed": 1-old["target"], "stem": None}[mode]
        trace.update(mode=mode, history_sha256=history_sha, body_sha256=utf8_sha(body),
                     rendered_sha256=utf8_sha(prompt.rendered), lexical_ids=list(prompt.lexical),
                     expanded_ids=ids[0].tolist(), vocab_size=logits.shape[-1], display_target=display_target,
                     fit_donor_uid=old["uid"], device_uuid_sha256=uuid_sha)
        _check_registered_input(trace, expected, prompt, mode)
        require(ids_sha(trace["expanded_ids"]) == trace["expanded_ids_sha256"]
                and ids_sha(trace["lexical_ids"]) == trace["lexical_sha256"], "native teacher IDs differ from trace")
        _fit_input(trace, old)
        return h[0], trace

    return await capture(processor, prompt, f"{run}-{pair}-{mode}-{event}", consume)


async def _take(a, processor, panel, streams, board, identity, before):
    import torch
    from pilot_capture import native_session
    from pilot_inputs import file_sha

    evidence, records, used = {}, {}, set()
    async with native_session(a, evidence) as capture:
        worker = evidence["worker"]
        require(worker["gpu"] == board["name"] and worker["device_capability"] == board["sm"]
                and worker["model_class"] == "Gemma4ForConditionalGeneration"
                and worker["global_sites"] == [6, 12, 18, 24, 30] and worker["packed_methods"],
                "wrong attached native Gemma worker")
        identity.update(worker=worker, vllm=evidence["engine_version"])
        attached = _free_bytes(a.reserve_mib)
        minimum = min(before, attached)
        for pair, prepared in panel.items():
            events = [old["event"] for _, old, _ in prepared]
            modes = {mode: {"pair": pair, "events": events, "teacher_h": [], "donor_trace": []} for mode in TEACHERS}
            for views, old, history_sha in prepared:
                for mode, view in views.items():
                    h, trace = await _observe(capture, processor, a.run, board["uuid_sha256"], mode, view, old, history_sha)
                    require(trace["nonce"] not in used, "repeated teacher take")
                    used.add(trace["nonce"])
                    modes[mode]["teacher_h"].append(h)
                    modes[mode]["donor_trace"].append(trace)
                    minimum = min(minimum, _free_bytes(a.reserve_mib))
            for donor in modes.values():
                donor["teacher_h"] = torch.stack(donor["teacher_h"])
            record = {"file": pair + ".pt", "run": a.run, "device_uuid_sha256": board["uuid_sha256"]}
            _check_modes(pair, modes, record)
            stream = streams[pair]
            torch.save(modes, stream)
            stream.flush()
            os.fsync(stream.fileno())
            records[pair] = {**record, "sha256": file_sha(stream.name)}
    require(len(used) == COUNTS["native_teacher_calls"], "incomplete physical teacher denominator")
    return {"pairs": records, "native_teacher_calls": len(used), "run": a.run, "actual_device": board,
            "runtime_identity": identity, "reserve_mib": a.reserve_mib, "free_before_attach_bytes": before,
            "free_after_attach_bytes": attached, "minimum_observed_free_bytes": minimum}


def capture_teachers(a, raw, keys, fit, registered_pairs):
    """Bind all 72 CPU preparations and native returns to the caller's frozen book['pairs']."""
    from pilot_inputs import REV, TRAIN, file_sha, inputs_identity

    keys = list(keys)
    require(not getattr(a, "cpu_fixture", False) and a.device_class == "gb10" and a.expected_uuid
            and a.reserve_mib >= 12288 and re.fullmatch("[A-Za-z0-9][A-Za-z0-9._-]{0,95}", a.run),
            "physical teacher capture requires an assigned GB10, run and memory reserve")
    require(len(keys) == len(set(keys)) == COUNTS["pairs"] and set(keys) <= set(fit.pair_ids)
            and all(re.fullmatch("[0-9a-f]{24}", k) and k in raw for k in keys), "wrong public fit-12 panel")
    registered_pairs = list(registered_pairs)
    require([entry["pair"] for entry in registered_pairs] == keys, "teacher book differs from ordered fit panel")
    require(all(not (a.out / (k + ".pt")).exists() for k in keys), "prior or unsettled teacher capture")
    meta = fit.parts["receiver"][1]
    cached = meta["runtime_identity"]
    require(meta["split"] == "fit" and meta["data_sha256"] == TRAIN == file_sha(a.train)
            and cached["backend"] == "vllm-modelopt" and cached["revision"] == REV, "wrong signed fit source")
    verified = inputs_identity(a.model, weights=True)
    require(verified == cached["verified_model_files"], "native teacher checkpoint differs from the signed fit donor")

    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                                                    "VLLM_USE_V2_MODEL_RUNNER": "0"}))
        from transformers import AutoProcessor, __version__ as transformers_version
        processor = AutoProcessor.from_pretrained(str(a.model), local_files_only=True, trust_remote_code=False)
        panel = _prepare(a, raw, fit, processor, registered_pairs)
        board = _board(a)
        before = _free_bytes(a.reserve_mib)
        # Reserve the whole one-session panel before dispatch. A partial file blocks reissue.
        streams = {k: stack.enter_context((a.out / (k + ".pt")).open("xb")) for k in keys}
        directory = os.open(a.out, os.O_RDONLY | os.O_DIRECTORY)
        stack.callback(os.close, directory)
        os.fsync(directory)
        identity = {"backend": cached["backend"], "revision": REV, "verified_model_files": verified,
                    "transformers": transformers_version, "processor": type(processor).__name__}
        result = asyncio.run(_take(a, processor, panel, streams, board, identity, before))
    return {**result, "train_sha256": TRAIN, "fit_manifest_sha256": fit.manifest_sha256}
