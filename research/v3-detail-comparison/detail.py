"""Task-specific local crop inference. No services, devices or models at import."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import time


MODELS = {
    "florence": {
        "repo": "microsoft/Florence-2-base-ft",
        "revision": "f6c1a25888ffc1d945ee8a1a77ac833c7303d46e",
        "dtype": "float16", "pixels": 768, "image_tokens": 577,
    },
    "smol": {
        "repo": "HuggingFaceTB/SmolVLM-500M-Instruct",
        "revision": "753c1752602b5e739af7a7fa6947a635051897a3",
        "dtype": "bfloat16", "pixels": 512, "image_tokens": 64,
    },
}
TASKS = {
    "describe": ("<CAPTION>", "Describe the visible objects and their appearance briefly."),
    "ocr": ("<OCR>", "Read the visible text. Return only the text; if none is readable, return NONE."),
}


@dataclass(frozen=True)
class Crop:
    """Pixel data and parent identity, before any model-specific resize."""
    image: object
    source_sha256: str
    parent_size: tuple[int, int]
    rect: tuple[int, int, int, int]
    rgb_sha256: str

    def reference(self):
        return {"source_sha256": self.source_sha256, "parent_size": self.parent_size,
                "rect": self.rect, "rgb_sha256": self.rgb_sha256,
                "scope": "local_crop"}


def read_crop(root, row):
    from PIL import Image
    import io
    root = Path(root).resolve()
    path = (root / row["file"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError("crop source is outside the dataset")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != row["sha256"]:
        raise ValueError("source image changed")
    rect = tuple(row["crop"])
    if len(rect) != 4 or any(type(v) is not int for v in rect):
        raise ValueError("integer pixel crop required")
    with Image.open(io.BytesIO(raw)) as original:
        size = original.size
        x, y, w, h = rect
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > size[0] or y + h > size[1]:
            raise ValueError("crop outside parent")
        with original.convert("RGB") as rgb:
            image = rgb.crop((x, y, x + w, y + h)).copy()
    return Crop(image, digest, size, rect, hashlib.sha256(image.tobytes()).hexdigest())


def map_box_to_parent(box, crop):
    """Only for actual crop-local pixel boxes; captions never invent a box."""
    if len(box) != 4 or any(type(v) not in (int, float) or not math.isfinite(v) for v in box):
        raise ValueError("finite box required")
    x1, y1, x2, y2 = box
    x, y, w, h = crop.rect
    if not 0 <= x1 < x2 <= w or not 0 <= y1 < y2 <= h:
        raise ValueError("box outside crop")
    return [x + x1, y + y1, x + x2, y + y2]


def eos_reached(ids, eos_token_id):
    eos = eos_token_id if isinstance(eos_token_id, (tuple, list)) else [eos_token_id]
    return bool(ids) and ids[-1] in eos


def parameter_report(model):
    aliases, tensors = {}, {}
    for name, parameter in model.named_parameters(remove_duplicate=False):
        aliases.setdefault(id(parameter), []).append(name)
        tensors[id(parameter)] = parameter
    dtypes, devices = {}, {}
    for parameter in tensors.values():
        dtypes[str(parameter.dtype)] = dtypes.get(str(parameter.dtype), 0) + parameter.numel()
        devices[str(parameter.device)] = devices.get(str(parameter.device), 0) + parameter.numel()
    return {"unique_parameter_tensors": len(tensors), "unique_parameter_numel": sum(p.numel() for p in tensors.values()),
            "dtype_numel": dtypes, "device_numel": devices,
            "tied_parameter_names": [names for names in aliases.values() if len(names) > 1]}


def configure_florence_legacy_cache(model):
    # This exact Microsoft revision consumes and returns tuple caches. Prevent
    # Transformers 4.57 from pre-creating an incompatible empty DynamicCache.
    # Only this loaded instance changes; caching and all weights stay intact.
    model.language_model._supports_default_dynamic_cache = lambda: False
    return {"florence_cache": "legacy_tuple", "forced_eos_at_cap": False}


class Backend:
    """One model in one existing worker; explicit local snapshot, no downloads."""
    def __init__(self, name, snapshot, *, device="cuda:0", clock=time.perf_counter, report=None):
        if name not in MODELS:
            raise ValueError("unknown model arm")
        import torch
        from transformers import AutoProcessor, AutoModelForCausalLM, Idefics3ForConditionalGeneration
        self.name, self.clock, self.device = name, clock, device
        self.torch = torch
        profile = MODELS[name]
        self.dtype = getattr(torch, profile["dtype"]) if device.startswith("cuda") else torch.float32
        started = clock()
        # The frozen execution manifest verifies all local snapshot bytes first.
        self.processor = AutoProcessor.from_pretrained(str(snapshot), local_files_only=True,
                                                        trust_remote_code=name == "florence")
        cls = AutoModelForCausalLM if name == "florence" else Idefics3ForConditionalGeneration
        kw = {"local_files_only": True, "torch_dtype": self.dtype,
              "attn_implementation": "eager", "output_loading_info": True}
        if name == "florence":
            kw["trust_remote_code"] = True
        self.model, info = cls.from_pretrained(str(snapshot), **kw)
        self.loading_info = info
        if report is not None:
            report({"kind": "checkpoint_loading_info", "model": name, "info": info,
                    "parameters_before_device_move": parameter_report(self.model)})
        if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError("checkpoint did not load exactly: " + repr(info))
        self.compatibility = configure_florence_legacy_cache(self.model) if name == "florence" else {}
        if report is not None:
            report({"kind": "runtime_compatibility", "model": name, "adaptations": self.compatibility})
        self.model.eval().to(device)
        self._sync()
        self.load_seconds = clock() - started
        self.parameters = parameter_report(self.model)

    def _sync(self):
        if self.device.startswith("cuda"):
            self.torch.cuda.synchronize(self.device)

    def prepare(self, crop, task):
        if task not in TASKS:
            raise ValueError("unsupported task")
        if self.name == "florence":
            batch = self.processor(text=TASKS[task][0], images=crop.image, return_tensors="pt")
            # The pinned wrapper prepends image tokens but forwards kwargs as-is.
            # Batch one has no text padding; native generate builds the full
            # all-valid mask. A short text-only mask is dimensionally wrong.
            batch.pop("attention_mask", None)
        else:
            messages = [{"role": "user", "content": [
                {"type": "image"}, {"type": "text", "text": TASKS[task][1]}]}]
            prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
            batch = self.processor(text=prompt, images=[crop.image], return_tensors="pt",
                                   size={"longest_edge": 512}, max_image_size={"longest_edge": 512},
                                   do_image_splitting=False)
        shape = tuple(batch["pixel_values"].shape)
        profile = MODELS[self.name]
        if self.name == "florence":
            if shape != (1, 3, 768, 768):
                raise ValueError("Florence preprocessing differs from the frozen profile")
            image_tokens = self.processor.image_seq_length
        else:
            if shape != (1, 1, 3, 512, 512):
                raise ValueError("Smol must receive exactly one image tile")
            image_tokens = int((batch["input_ids"] == self.model.config.image_token_id).sum().item())
        if image_tokens != profile["image_tokens"]:
            raise ValueError("unexpected number of visual tokens")
        trace = {"pixel_shape": shape, "image_tokens": image_tokens,
                 "input_tokens": int(batch["input_ids"].shape[-1]), "native_dtype": profile["dtype"],
                 "image_splitting": False if self.name == "smol" else None}
        # Preserve integer token IDs and masks. Cast floating image tensors only.
        batch = {k: v.to(device=self.device, dtype=self.dtype if v.is_floating_point() else v.dtype)
                 for k, v in batch.items()}
        return batch, trace

    def infer(self, crop, task, *, max_new_tokens=64, timeout=5.0, cancelled=None):
        if max_new_tokens != 64 or timeout <= 0:
            raise ValueError("frozen finite request budget")
        from transformers import StoppingCriteria, StoppingCriteriaList
        started = self.clock()
        clock = self.clock
        deadline = started + timeout
        class Stop(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return clock() >= deadline or (cancelled is not None and cancelled.is_set())
        batch, trace = self.prepare(crop, task)
        prepared = self.clock()
        if prepared >= deadline or (cancelled is not None and cancelled.is_set()):
            return {"model": self.name, "task": task, "reference": crop.reference(),
                    "status": "cancelled" if cancelled is not None and cancelled.is_set() else "timeout",
                    "text": "", "generated_tokens": 0, "eos": False,
                    "preprocess_ms": (prepared-started)*1000,
                    "elapsed_ms": (prepared-started)*1000, "preprocess": trace}
        prompt_length = batch["input_ids"].shape[-1]
        with self.torch.inference_mode():
            output = self.model.generate(**batch, max_new_tokens=max_new_tokens,
                                         do_sample=False, num_beams=1, forced_eos_token_id=None,
                                         stopping_criteria=StoppingCriteriaList([Stop()]))
        self._sync()
        all_ids = output[0].detach().cpu().tolist()
        # Florence is encoder-decoder: skip its decoder start, not the source prompt.
        ids = all_ids[1:] if self.name == "florence" else all_ids[prompt_length:]
        generation = self.model.language_model if self.name == "florence" else self.model
        complete = eos_reached(ids, generation.generation_config.eos_token_id)
        text = self.processor.batch_decode([ids], skip_special_tokens=True)[0].strip()
        ended = self.clock()
        if cancelled is not None and cancelled.is_set():
            status = "cancelled"
        elif ended >= deadline:
            status = "timeout"
        else:
            status = "complete" if complete else "truncated"
        return {"model": self.name, "task": task, "reference": crop.reference(),
                "status": status, "text": text, "generated_tokens": len(ids),
                "eos": complete, "preprocess_ms": (prepared-started)*1000,
                "elapsed_ms": (ended-started)*1000, "preprocess": trace}
