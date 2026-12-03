"""Four event-only Gemma prefills and twenty independent native teacher reads.

The job owner verifies the stage envelopes. The two loaders reopen the evidence
on CPU, including the returned sender and the original pre-sampling vocabulary.
"""
import asyncio
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import file_digest
import io
import json
import os
import platform
import re
import shutil
from unittest.mock import patch
from uuid import UUID

from cross_native import IMAGE_FIELDS, LAYERS, WIDTH, _board, _free_bytes
from fixed_o300_records import require, sha
from receiver_order_data import utf8_sha


FACES = ("current-original", "current-reversed", "first-original", "first-reversed")
PNG = "25204c2e092ce3412394c5d1679ddc4a5c2618881b117239173d6acb0a9cd652"
RGB = "096be96d917a56f94571991d8d533e42d33e25443b549660f3ff7958f90ec8d7"
# Index validated by inputs_identity and returned by the original a19cfe00 native worker.
MODEL_INDEX = "ac5e677ed9f8d9b689170bbae0c88ce163e284d02b09100e14afddaa9ec4a15c"
FLOAT_DTYPES = ("torch.bfloat16", "torch.float16", "torch.float32")


def _event_ids(book):
    events = tuple(book["tokens"]["events"])
    require(len(events) == 4 and all(re.fullmatch(r"[0-9a-f]{24}", e) for e in events),
            "expected four distinct registered event IDs")
    return events


def _teacher_cells(book):
    tokens = book["tokens"]
    events = _event_ids(book)
    require(set(tokens["direct"]) == set(events) and set(tokens["questions"]) == set(FACES)
            and all(set(tokens["direct"][e]) == set(FACES) for e in events), "wrong two-question token panel")
    return [(e, f) for e in events for f in FACES] + [(None, f) for f in FACES]


def _token_record(book, event, face):
    tokens = book["tokens"]
    if face is None:
        return tokens["events"][event]
    return tokens["questions"][face] if event is None else tokens["direct"][event][face]


def _uid_prefix(run, event, face):
    if face is None:
        return f"{run}/freeze/right/{event}"
    if event is None:
        return f"{run}/teacher/blind/{face}"
    return f"{run}/teacher/direct/{event}/{face}"


def _check_tokens(actual, expected):
    for field in ("body_sha256", "rendered_sha256", "lexical_ids", "expanded_ids", "boundary",
                  "last_position", "last_token"):
        require(actual[field] == expected[field], f"native input differs from registered {field}")


@dataclass
class _View:
    event: str | None
    face: str | None
    body: str
    prompt: object
    expected: dict


def _input_record(processor, view, ids):
    from campaign_model import current_boundary

    prompt = view.prompt
    boundary = None
    if view.event is None or view.expected["boundary"] is not None:
        boundary = current_boundary(processor.tokenizer, prompt.rendered, prompt.lexical)
    return {"body_sha256": utf8_sha(view.body), "rendered_sha256": utf8_sha(prompt.rendered),
            "lexical_ids": list(prompt.lexical), "expanded_ids": ids, "boundary": boundary,
            "last_position": len(ids) - 1, "last_token": ids[-1]}


def _views(a, book, processor, stage):
    from copy import deepcopy
    from PIL import Image
    from campaign_cache import render
    from pilot_capture import cpu_prepare
    from pilot_inputs import sha as bytes_sha
    from twoq_inputs import load_events

    events = load_events(a.data)
    keys = _event_ids(book)
    require(set(events) == set(keys), "different event panel")
    if stage == "freeze":
        cells = [(event, None) for event in keys]
    else:
        from twoq_inputs import load_questions
        questions = load_questions(a.data)
        require(set(questions) == set(FACES), "different question panel")
        cells = _teacher_cells(book)

    require(all(row["image_file"] == "event.png" for row in events.values()), "unexpected event image")
    blob = (a.data / "event.png").read_bytes()
    require(bytes_sha(blob) == PNG, "different registered PNG")
    with Image.open(io.BytesIO(blob)) as opened:
        image = opened.convert("RGB")
    require(image.size == (192, 192) and bytes_sha(image.tobytes()) == RGB, "different registered image pixels")

    views = []
    for event, face in cells:
        if event is None:
            body = questions[face]["body"]
            prompt = render(processor.tokenizer, "question", body, face, pair=face)
        else:
            row = events[event]
            body = row["history"]
            if face is not None:
                body += "\n" + questions[face]["body"]
            member = {"event": event, "target": None, "png_sha256": PNG, "pixel_sha256": RGB}
            prompt = render(processor.tokenizer, "right" if face is None else "donor", body, event, member,
                            image, pair=face)
        view = _View(event, face, body, prompt, deepcopy(_token_record(book, event, face)))
        ids = cpu_prepare(processor, prompt)["input_ids"][0].tolist()
        _check_tokens(_input_record(processor, view, ids), view.expected)
        views.append(view)
    return views


def _check_runtime(a, result):
    from pilot_inputs import ASSETS, REV, SHARDS

    board, runtime = result["actual_device"], result["runtime_identity"]
    require(board["device"] == "gb10" and "gb10" in board["name"].lower() and board["sm"] == [12, 1]
            and re.fullmatch("[0-9a-f]{64}", board["uuid_sha256"]), "wrong native board record")
    if getattr(a, "expected_uuid", None):
        expected = str(UUID(a.expected_uuid.lower().removeprefix("gpu-")))
        require(board["uuid_sha256"] == utf8_sha(expected), "different assigned board")
    worker, files = runtime["worker"], runtime["verified_model_files"]
    pins = ASSETS | SHARDS
    require(runtime["backend"] == "vllm-modelopt" and runtime["revision"] == REV
            and set(files) == set(pins) | {"model.safetensors.index.json"}
            and all(files[k] == digest for k, digest in pins.items())
            and files["model.safetensors.index.json"] == MODEL_INDEX
            and runtime["vllm"].split("+")[0] == "0.32.0" and runtime["transformers"] and runtime["processor"]
            and worker["torch"] and worker["gpu"] == board["name"] and worker["device_capability"] == board["sm"]
            and worker["model_class"] == "Gemma4ForConditionalGeneration" and worker["global_sites"] == [6, 12, 18, 24, 30]
            and any("expert" in name and "nvfp4" in method.lower() for name, method in worker["packed_methods"].items()),
            "different native model, worker or runtime")
    require(result.get("run", a.run) == a.run and result["reserve_mib"] >= 12288
            and result["reserve_mib"] * 1024**2 <= result["minimum_observed_free_bytes"]
            <= min(result["free_before_attach_bytes"], result["free_after_attach_bytes"]), "wrong run or memory reserve")


def _physical(fields, batch):
    """Keep the bytes needed to check the worker evidence after detaching it."""
    import torch

    raw = {key: fields[key] for key in ("external_uid", "batch", "embed_ids", "position_ids", "positions_24",
           "positions_30", "embeddings_sha256", "native_logits", "sampler_argmax")}
    if "pixels" in fields:
        descriptor = fields["pixels"]
        pixels = batch["pixel_values"]
        # The worker returns a digest of the cast pixels. describe_row already matched it to this CPU input.
        raw["pixels"] = pixels.reshape(-1, pixels.shape[-1]).to(getattr(torch, descriptor["dtype"].split(".")[-1]))
        raw["patch_positions"] = fields["patch_positions"]
        raw["encoded_image"] = fields["encoded_image"]
    return raw


def _verify_take(a, book, event, face, trace, raw, h, result, seen):
    import torch
    from campaign_plan import canonical
    from pilot_inputs import CHOICES, IMAGE, ids_sha
    from pilot_worker import tensor_sha

    expected = _token_record(book, event, face)
    _check_tokens(trace, expected)
    logical = _uid_prefix(a.run, event, face)
    nonce, physical = trace["nonce"], raw["batch"]["uid"]
    external = logical.replace("/", "-") + "-" + nonce
    require(re.fullmatch("[0-9a-f]{32}", nonce) and nonce not in seen
            and trace["logical_uid"] == logical and trace["external_uid"] == raw["external_uid"] == external
            and re.fullmatch(re.escape(external) + "(?:-[0-9a-f]{8})?", physical) and physical == trace["uid"],
            "wrong or repeated native request")
    seen.add(nonce)
    kind = "right" if face is None else ("question" if event is None else "donor")
    require((trace["backend"], trace["kind"], trace["event"], trace["key"], trace["pair"], trace["target"])
            == ("vllm-modelopt", kind, event, event if event is not None else face, face, None)
            and trace["device_uuid_sha256"] == result["actual_device"]["uuid_sha256"]
            and trace["runtime_sha256"] == canonical(result["runtime_identity"]), "misattributed native evidence")
    lexical, ids = trace["lexical_ids"], raw["embed_ids"]
    n = len(trace["expanded_ids"])
    require(ids.shape == (n,) and ids.dtype in (torch.int32, torch.int64) and ids.tolist() == trace["expanded_ids"]
            and ids_sha(ids.tolist()) == trace["expanded_ids_sha256"] and ids_sha(lexical) == trace["lexical_sha256"]
            and n == trace["tokens"] == trace["last_position"] + 1 and ids[-1].item() == trace["last_token"]
            and raw["batch"]["bounds"] == [0, n] and raw["batch"]["computed"] == 0
            and raw["embeddings_sha256"] == trace["embeddings_sha256"]
            and re.fullmatch("[0-9a-f]{64}", trace["embeddings_sha256"]), "wrong executed prefill")
    positions = torch.arange(n)
    rows = n if kind == "right" else 1
    require(raw["position_ids"].dtype in (torch.int32, torch.int64) and torch.equal(raw["position_ids"], positions) and h.shape == (rows, 2, WIDTH)
            and h.dtype == torch.bfloat16 and h.device.type == "cpu" and torch.isfinite(h).all().item(),
            "wrong native positions or hidden states")
    for j, layer in enumerate(LAYERS):
        require(raw[f"positions_{layer}"].dtype in (torch.int32, torch.int64) and torch.equal(raw[f"positions_{layer}"], positions)
                and trace["hidden_rows"][str(layer)] == [rows, WIDTH]
                and trace["hidden_sha256"][str(layer)] == tensor_sha(h[:, j]), "wrong hidden layer or token position")

    image_rows = (ids == IMAGE).nonzero().flatten().tolist()
    require(image_rows == trace["image_rows"] and lexical.count(IMAGE) == int(event is not None), "wrong modality")
    if event is None:
        require(not image_rows and not {"pixels", "patch_positions", "encoded_image"}.intersection(raw)
                and all(trace[k] is None for k in ("png_sha256", "rgb_sha256", "applied_pixels",
                        "patch_positions_sha256", "projected_image_sha256"))
                and trace["expanded_ids"] == lexical and type(trace["boundary"]) is int
                and 0 <= trace["boundary"] < n, "blind teacher saw a different input")
    else:
        pixels, patches, projected = raw["pixels"], raw["patch_positions"], raw["encoded_image"]
        require((trace["png_sha256"], trace["rgb_sha256"]) == (PNG, RGB) and image_rows
                and pixels.ndim == 2 and min(pixels.shape) > 0 and str(pixels.dtype) in FLOAT_DTYPES
                and torch.isfinite(pixels).all().item()
                and trace["applied_pixels"] == {"sha256": tensor_sha(pixels), "shape": list(pixels.shape),
                                                "dtype": str(pixels.dtype)}
                and patches.shape == (pixels.shape[0], 2) and patches.dtype in (torch.int32, torch.int64)
                and tensor_sha(patches) == trace["patch_positions_sha256"]
                and projected.shape == (len(image_rows), WIDTH) and projected.is_floating_point()
                and torch.isfinite(projected).all().item() and tensor_sha(projected) == trace["projected_image_sha256"],
                "different applied image, patches or projected image rows")
    logits = raw["native_logits"]
    require(logits.shape == (1, 262144) and trace["vocab_size"] == logits.shape[-1]
            and str(logits.dtype) == trace["logits_dtype"] and str(logits.dtype) in FLOAT_DTYPES
            and torch.isfinite(logits).all().item() and tensor_sha(logits) == trace["logits_sha256"]
            and type(trace["emitted"]) is int and 0 <= trace["emitted"] < logits.shape[-1]
            and raw["sampler_argmax"] == trace["emitted"], "wrong native vocabulary or emitted first token")
    if face is not None:
        require(trace["candidate_ids"] == list(CHOICES) and all(type(v) is float for v in trace["candidate_logits"])
                and trace["candidate_logits"] == logits[0, list(CHOICES)].float().tolist(), "wrong native A/B tuple")
    else:
        require(trace["candidate_ids"] is None and trace["candidate_logits"] is None
                and trace["body_sha256"][:24] == event, "wrong event history or question leaked into event take")


def _run_native(a, book, stage, consume, *, parent=None):
    from campaign_plan import canonical
    from pilot_capture import native_session
    from pilot_inputs import REV, inputs_identity

    require(not a.cpu_fixture and a.device_class == "gb10" and a.expected_uuid and a.reserve_mib >= 12288
            and re.fullmatch("[A-Za-z0-9][A-Za-z0-9._-]{0,95}", a.run)
            and a.out == a.job / stage, "expected a reserved GB10 stage")
    with patch.dict(os.environ, {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "VLLM_USE_V2_MODEL_RUNNER": "0"}):
        from transformers import AutoProcessor, __version__ as transformers_version
        from campaign_native_cache import native_values

        files = inputs_identity(a.model, weights=True)
        processor = AutoProcessor.from_pretrained(str(a.model), local_files_only=True, trust_remote_code=False)
        views = _views(a, book, processor, stage)
        board = _board(a)
        before = _free_bytes(a.reserve_mib)

        async def take():
            evidence, seen = {}, set()
            async with native_session(a, evidence) as capture:
                runtime = {"backend": "vllm-modelopt", "revision": REV, "verified_model_files": files,
                           "transformers": transformers_version, "processor": type(processor).__name__,
                           "worker": evidence["worker"], "vllm": evidence["engine_version"]}
                attached = _free_bytes(a.reserve_mib)
                result = {"actual_device": board, "runtime_identity": runtime, "reserve_mib": a.reserve_mib,
                          "free_before_attach_bytes": before, "free_after_attach_bytes": attached,
                          "minimum_observed_free_bytes": min(before, attached)}
                _check_runtime(a, result)
                if parent is not None:
                    require(board == parent["actual_device"] and runtime == parent["runtime_identity"],
                            "teacher and freeze used different native runtimes")
                for view in views:
                    logical = _uid_prefix(a.run, view.event, view.face)

                    def finish(fields, batch, nonce, emitted, external):
                        ids, h, logits, trace = native_values(view.prompt, fields, batch, nonce, emitted, external, logical)
                        actual = _input_record(processor, view, ids[0].tolist())
                        _check_tokens(actual, view.expected)
                        # Preserve the observed worker positions from native_values independently of registration.
                        require(all(trace[k] == actual[k] for k in ("last_position", "last_token")),
                                "worker read a different final token")
                        trace.update(actual, device_uuid_sha256=board["uuid_sha256"], runtime_sha256=canonical(runtime),
                                     vocab_size=logits.shape[-1])
                        raw = _physical(fields, batch)
                        _verify_take(a, book, view.event, view.face, trace, raw, h, result, seen)
                        consume(view, trace, raw, h)
                    await capture(processor, view.prompt, logical.replace("/", "-"), finish)
                    result["minimum_observed_free_bytes"] = min(result["minimum_observed_free_bytes"], _free_bytes(a.reserve_mib))
            require(len(seen) == len(views), "incomplete native denominator")
            return result

        return asyncio.run(take())


def _open_pt(path, digest):
    import torch

    with path.open("rb") as stream:
        require(file_digest(stream, "sha256").hexdigest() == digest, f"changed native file {path.name}")
        stream.seek(0)
        return torch.load(stream, map_location="cpu", weights_only=True)


def _write_pt(path, value):
    import torch

    with path.open("xb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    return sha(path)


@contextmanager
def _sender_math():
    import torch

    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.no_grad():
            yield {"machine": platform.machine(), "torch": str(torch.__version__),
                   "intraop_threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads()}
    finally:
        torch.set_num_threads(before)


def _wires(event, h, sender):
    import torch
    from oracle_slots import oracle_slots

    require(torch.get_num_threads() == 1, "sender forward requires one CPU intra-op thread")
    s = sender(h)
    # oracle_slots has a two-member ABI. Broadcasting this one event over that axis
    # uses its original per-member FP64 scaling and introduces no second observation.
    wires = {"wires": s.expand(2, -1, -1), "events": [event, event]}
    donor = {"teacher_h": h[-1].expand(2, -1, -1), "events": [event, event]}
    z, _ = oracle_slots(wires, donor, WIDTH, False)
    return s, z[0].clone()


def _same_image(left, right):
    return all(left[k] == right[k] for k in IMAGE_FIELDS)


def freeze(a, book):
    """Capture H, S and Z from precisely one question-free right prefill per event."""
    from campaign_cache import read_sender
    from campaign_plan import REAL_SENDER, canonical
    from pilot_worker import tensor_sha

    require(a.out == a.job / "freeze" and sha(a.sender) == REAL_SENDER, "wrong freeze root or trained sender")
    with a.sender.open("rb") as src, (a.out / "sender.pt").open("xb") as dst:
        shutil.copyfileobj(src, dst)
    sender, _ = read_sender(a.out / "sender.pt", {"sender_sha256": REAL_SENDER})
    records = {}
    image_trace = None

    def save(view, trace, raw, h):
        nonlocal image_trace
        require(image_trace is None or _same_image(trace, image_trace), "events consumed different image inputs")
        image_trace = trace
        s, z = _wires(view.event, h, sender)
        trace.update(sender_sha256=REAL_SENDER, sender_cpu_sha256=canonical(sender_cpu),
                     sender_wire_sha256=tensor_sha(s), slots_sha256=tensor_sha(z),
                     layer_order=list(LAYERS) * 4, slot_position=trace["last_position"])
        path = a.out / (view.event + ".pt")
        digest = _write_pt(path, {"event": view.event, "trace": trace, "native": raw, "h": h, "S": s, "Z": z})
        records[view.event] = {"file": path.name, "sha256": digest}

    with _sender_math() as sender_cpu:
        result = _run_native(a, book, "freeze", save)
    require(set(records) == set(_event_ids(book)), "incomplete event return")
    return {**result, "sender_sha256": REAL_SENDER, "sender_cpu": sender_cpu, "events": records,
            "native_event_calls": len(records)}


def load_frozen(a, book, frozen):
    """Verify every frozen right input and rebuild both wires from returned CPU bytes."""
    import torch
    from campaign_plan import REAL_SENDER, canonical
    from pilot_worker import tensor_sha
    from sender_warmup import SharedSender

    _check_runtime(a, frozen)
    root = a.job / "freeze"
    keys = _event_ids(book)
    require(set(frozen["events"]) == set(keys) and frozen["native_event_calls"] == len(keys)
            and frozen["sender_sha256"] == REAL_SENDER, "wrong frozen denominator or sender")
    # Reopen the same one-step export without importing a model loader on the scoring host.
    export = _open_pt(root / "sender.pt", REAL_SENDER)
    weights = export["sender"]
    require(export["steps"] == 1, "wrong frozen sender step")
    sender = SharedSender(weights["center"], key_dim=weights["queries"].shape[1])
    sender.load_state_dict(weights)
    sender.eval().requires_grad_(False)
    source_cpu = frozen["sender_cpu"]
    require(source_cpu["machine"] and source_cpu["torch"] and source_cpu["intraop_threads"] == 1
            and source_cpu["interop_threads"] > 0, "missing original sender CPU runtime")
    found, seen = {}, set()
    image_trace = None
    with _sender_math() as local_cpu:
        for event in keys:
            record = frozen["events"][event]
            require(record["file"] == event + ".pt", "different event file")
            art = _open_pt(root / record["file"], record["sha256"])
            h, trace = art["h"], art["trace"]
            require(art["event"] == event and trace["sender_sha256"] == REAL_SENDER
                    and trace["sender_cpu_sha256"] == canonical(source_cpu)
                    and trace["layer_order"] == list(LAYERS) * 4 and trace["slot_position"] == trace["last_position"],
                    "different frozen event, sender or read position")
            _verify_take(a, book, event, None, trace, art["native"], h, frozen, seen)
            require(image_trace is None or _same_image(image_trace, trace), "different frozen image inputs")
            image_trace = trace
            s, z = _wires(event, h, sender)
            for name, rebuilt, digest in (("S", s, "sender_wire_sha256"), ("Z", z, "slots_sha256")):
                actual = art[name]
                require(actual.dtype == torch.bfloat16 and actual.shape == (8, WIDTH)
                        and tensor_sha(actual) == trace[digest] == tensor_sha(rebuilt),
                        f"{event}/{name} byte mismatch: freeze CPU {source_cpu}, replay CPU {local_cpu}")
            found[event] = art
    return found


def _teacher_name(event, face):
    return ("blind" if event is None else "direct-" + event) + "-" + face + ".pt"


def teacher(a, book, frozen):
    """Use a fresh native session for sixteen joint prompts and four bare questions."""
    require(a.out == a.job / "teacher", "different teacher root")
    events = load_frozen(a, book, frozen)
    frozen_traces = {e: art["trace"] for e, art in events.items()}
    del events
    freeze_nonces = {trace["nonce"] for trace in frozen_traces.values()}
    cells = set()
    with (a.out / "rows.jsonl").open("x", encoding="utf-8", newline="\n") as rows:
        def save(view, trace, raw, h):
            event, face = view.event, view.face
            require((event, face) not in cells and trace["nonce"] not in freeze_nonces and
                    (event is None or _same_image(trace, frozen_traces[event])), "repeated cell or changed teacher image")
            kind = "blind" if event is None else "direct"
            path = a.out / _teacher_name(event, face)
            digest = _write_pt(path, {"native": raw, "h": h})
            row = {"kind": kind, "event": event, "face": face, "candidate_ids": trace["candidate_ids"],
                   "candidate": trace["candidate_logits"], "emitted": trace["emitted"], "trace": trace,
                   "native_file": path.name, "native_sha256": digest}
            rows.write(json.dumps(row, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n")
            rows.flush()
            cells.add((event, face))
        result = _run_native(a, book, "teacher", save, parent=frozen)
    require(cells == set(_teacher_cells(book)), "incomplete native teacher matrix")
    return {**result, "native_teacher_calls": len(cells), "teacher_rows_sha256": sha(a.out / "rows.jsonl")}


def load_teacher_rows(a, book, teacher_result):
    """Reopen the native logits and actual emitted tokens for the twenty registered cells."""
    _check_runtime(a, teacher_result)
    root = a.job / "teacher"
    expected = set(_teacher_cells(book))
    with (root / "rows.jsonl").open("rb") as stream:
        require(file_digest(stream, "sha256").hexdigest() == teacher_result["teacher_rows_sha256"],
                "changed teacher rows")
        stream.seek(0)
        rows = [json.loads(line) for line in stream]
    cells = [(r["event"], r["face"]) for r in rows]
    require(len(rows) == teacher_result["native_teacher_calls"] == 20 and set(cells) == expected,
            "wrong native teacher matrix")
    seen = set()
    image_trace = None
    for row, (event, face) in zip(rows, cells, strict=True):
        trace = row["trace"]
        require(row["kind"] == ("blind" if event is None else "direct")
                and row["native_file"] == _teacher_name(event, face), "wrong teacher cell or file")
        art = _open_pt(root / row["native_file"], row["native_sha256"])
        _verify_take(a, book, event, face, trace, art["native"], art["h"], teacher_result, seen)
        if event is not None:
            require(image_trace is None or _same_image(trace, image_trace), "different teacher images")
            image_trace = trace
        require(row["candidate_ids"] == trace["candidate_ids"] and row["candidate"] == trace["candidate_logits"]
                and all(type(v) is float for v in row["candidate"])
                and type(row["emitted"]) is int and row["emitted"] == trace["emitted"], "different teacher readout")
    return rows
