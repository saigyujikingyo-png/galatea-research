"""Exercise the two registered drivers and their distinct failure exits on CPU."""

import argparse
import asyncio
from collections import Counter
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import torch


class Engine:
    def __init__(self, book, inputs, wave, fault):
        self.book, self.mm, self.wave, self.fault = book, inputs, wave, fault
        self.model_config = NS(is_encoder_decoder=False)
        self.renderer = NS(render_cmpl=self.render, default_cmpl_tok_params=None)
        self.index = -1
        self.nonces = set()
        self.submitted = set()
        self.detached = False
        self.table = torch.linspace(-3, 3, 262144).view(1, -1)
        self.token = self.table.numel() - 1
        self.local = [
            torch.full((n, 2816), j + 1, dtype=torch.bfloat16) for j, n in enumerate((256, 266))
        ]
        self.hits = Counter()

    def render(self, parsed, tok_params, *, skip_mm_cache):
        from vllm.inputs.engine import tokens_input

        [p] = parsed
        if not skip_mm_cache:
            raise AssertionError("cache unexpectedly enabled")
        if "multi_modal_data" not in p:
            return [tokens_input(p["prompt_token_ids"])]
        images = p["multi_modal_data"]["image"]
        budget = p["mm_processor_kwargs"]["max_soft_tokens"]
        v = self.book["variants"][f"{len(images)}x{budget}"]
        assert v["lex"] == p["prompt_token_ids"]
        for image, crop in zip(images, v["crops"], strict=True):
            assert image.size == (crop["width"], crop["height"])
        spans = [
            self.mm.PlaceholderRange(
                offset=s,
                length=c["rows"] + 2,
                is_embed=torch.tensor([False] + [True] * c["rows"] + [False], dtype=torch.bool),
            )
            for s, c in zip(v["offsets"], v["crops"], strict=True)
        ]
        return [
            {
                "type": "multimodal",
                "prompt_token_ids": v["ids"],
                "mm_hashes": {"image": p["multi_modal_uuids"]["image"]},
                "mm_placeholders": {"image": spans},
            }
        ]

    async def collective_rpc(self, method, *, args):
        assert method == "gemma_vision"
        action, data = args
        if action == "attach":
            return [{"model": "Gemma4ForConditionalGeneration", "book_sha256": data["book_sha256"]}]
        if action == "detach":
            self.detached = True
            return [True]
        if action == "arm":
            self.index += 1
            self.row = self.book["order"][self.index]
            for k in self.row:
                assert self.row[k] == data[k]
            assert data["nonce"] not in self.nonces
            self.nonces.add(data["nonce"])
            self.intent = data
            return [True]
        assert action == "take"
        if self.fault == "drop_blob" and self.index == 1:
            raise RuntimeError("injected missing worker return")
        f = io.BytesIO()
        torch.save(self.raw, f)
        return [f.getvalue()]

    async def generate(self, p, params, uid):
        assert uid == self.intent["uid"] and uid not in self.submitted
        self.submitted.add(uid)
        row = self.row
        v = self.book["variants"][row["variant"]]
        arm = row["arm"]
        features = self.wave.bound_features(p, v, arm)
        stages = ["language_prefill", "vocab", "sampling"]
        actual = arm == "pixel"
        if actual:
            stages += [
                "image_path",
                "vision_encoder",
                "patch_embedding",
                "pooling",
                "projection",
                "image_field_h2d",
            ]
        if arm in ("local", "edge"):
            stages += ["projected_h2d"] * len(v["crops"])
        self.hits[arm] += 1
        if self.fault == "unexpected_tower" and arm == "text":
            stages.append("vision_encoder")
        raw = {
            "row_id": row["row_id"],
            "variant": row["variant"],
            "arm": arm,
            "uid": uid + "-inner",
            "nonce": self.intent["nonce"],
            "last_position": len(p["prompt_token_ids"]) - 1,
            "valid_patches": [c["valid_patches"] for c in v["crops"]] if actual else [],
            "patch_capacity": [c["patch_capacity"] for c in v["crops"]] if actual else [],
            "features": features,
            "stages": [
                {"stage": s, "host_start_ns": 1, "host_end_ns": 2, "gpu_ms": 0.125} for s in stages
            ],
            "transfers": [],
        }
        if self.book["kind"] == "parity":
            from vision_worker import digest

            if actual:
                taken = self.local[: len(v["crops"])]
            else:
                taken = [x["embedding"].data for x in p["mm_kwargs"]["prompt_embeds"]]
                raw["transfers"] = [
                    {"stage": "projected_h2d", "bytes": t.numel() * t.element_size()} for t in taken
                ]
            mask_bounds = [
                (s + 1, s + c["rows"]) for s, c in zip(v["offsets"], v["crops"], strict=True)
            ]
            scopes = [
                {
                    "name": f"model.layers.{i}.self_attn",
                    "field_exposed": True,
                    "ranges": None if (i + 1) % 6 == 0 else mask_bounds,
                }
                for i in range(30)
            ]
            values = [digest(x) for x in taken]
            if self.fault == "stale" and arm == "local":
                values[0] = "0" * 64
            raw.update(
                native_logits=self.table,
                sampler_logits=self.table,
                pixels_sha256=[c["pixels_bf16_sha256"] for c in v["crops"]] if actual else [],
                patch_positions_sha256=[c["positions_sha256"] for c in v["crops"]]
                if actual
                else [],
                projected_sha256=values if actual else [],
                mounted_sha256=values,
                embeddings_sha256="+".join(values),
                attention_scopes=scopes,
            )
            if row["role"] == "reference":
                raw["projections"] = taken
        self.raw = raw
        yield NS(
            request_id=uid,
            finished=True,
            outputs=[NS(token_ids=[self.token])],
            prompt_token_ids=p["prompt_token_ids"],
        )


async def exercise(args):
    from verify_input import load_export
    import vllm.inputs as vinputs

    if hasattr(vinputs, "parse_model_prompt"):
        raise AssertionError("unexpected top-level parser masks the original-image regression")
    parser = load_export(args.image_source, "vllm.renderers.inputs.preprocess")
    assert parser.parse_model_prompt.__module__ == "vllm.renderers.inputs.preprocess"

    mm = load_export(args.image_source, "vllm.multimodal.inputs")
    load_export(args.image_source, "vllm.inputs.engine")
    sys.path.insert(0, str(args.device))
    import vision_wave

    book = json.loads((args.device / "vision-book.json").read_bytes())
    n = len(book["order"])
    if n == 12:
        cases = {
            "complete": ("complete", 12, 12),
            "boundary": ("boundary_stop", 6, 6),
            "stale": ("evidence_stop", 4, 4),
            "drop_blob": ("interrupted", 2, 1),
        }
    else:
        assert n == 66
        cases = {
            "complete": ("complete", 66, 66),
            "boundary": ("boundary_stop", 6, 6),
            "unexpected_tower": ("evidence_stop", 2, 2),
            "drop_blob": ("interrupted", 2, 1),
        }
    args.out.mkdir(exist_ok=False)
    result = {}
    for fault, (outcome, scheduled, returned) in cases.items():
        engine = Engine(book, mm, vision_wave, fault)
        guards = []

        def guard(reservation, **fields):
            assert reservation == "cpu-local"
            if fields:
                guards.append(fields)

        try:
            ok = await vision_wave.evaluate(
                engine,
                book,
                args.device / "event.png",
                args.out / fault,
                reservation="cpu-local",
                assert_live=guard,
                can_start_arm=lambda _: fault != "boundary",
            )
            assert ok == (outcome in ("complete", "boundary_stop"))
        except RuntimeError as exc:
            if fault != "drop_blob" or str(exc) != "injected missing worker return":
                raise
        status = json.loads((args.out / fault / "wave-status.json").read_bytes())
        assert list(x["row_id"] for x in guards) == [x["row_id"] for x in book["order"][:scheduled]]
        assert (
            status["outcome"] == outcome
            and status["submitted"] == status["engine_replies"] == scheduled
        )
        assert status["intents"] == len(engine.nonces) == len(engine.submitted) == scheduled
        assert status["returned"] == status["received_blobs"] == returned and engine.detached
        if fault == "complete":
            measures = json.loads((args.out / fault / "measures.json").read_bytes())
            if n == 66:
                assert len(measures) == 6 and all(
                    g["measured"] == 10 and g["warmup"] == 1 for g in measures
                )
            else:
                assert len(measures) == 2
                for g in measures.values():
                    assert len(g["ordinary_pairs"]) == len(g["transfers"]) == 3
                    assert [x["source_input_equal"] for x in g["transfers"]] == [True, True, False]
        result[fault] = status
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ("device", "image-source", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    asyncio.run(exercise(ap.parse_args()))
