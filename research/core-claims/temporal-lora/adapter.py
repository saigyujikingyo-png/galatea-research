"""The frozen 24-target Q/V adapter. Import only for explicitly requested Torch work."""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path

import torch

SEED = 20261106
BASE_ID = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
BASE_REVISION = "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c"
BASE_ASSETS = "7f4e6f0fc0d034077ad09c4fc3a1d6b3eed3be2380037d20f49b2ae72798ad46"
TARGETS = tuple(f"deberta.encoder.layer.{layer}.attention.self.{projection}"
                for layer in range(12) for projection in ("query_proj", "value_proj"))
CONFIG = {"rank": 8, "alpha": 16, "dropout": 0, "bias": "none", "dtype": "float32", "width": 768}
ALLOCATOR_BYTES = 6 * 1024**3
PAIR_VERSION = "TEMPORAL_NLI_QV_LORA/2"
PAIR_OBJECTIVE = {"recipe": "VISIBLE_TEMPORAL_PAIRS/1", "loss": "CE_PLUS_RELATIVE_LOGIT_SOFTPLUS",
                  "margin": 1.0, "weight": 0.25, "normalization": "PER_CE_ANCHOR_DIVIDE_BY_8",
                  "directions": {"subject": ["entails", "neutral"], "time": ["contradicts", "neutral"]}}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)


def relative_pair_loss(anchor_logits, counterpart_logits, kind, anchor_is_a, label_index):
    """Both endpoints stay in autograd at one parameter version; direction never flips."""
    require(kind in PAIR_OBJECTIVE["directions"] and type(anchor_is_a) is bool, "PAIR_DIRECTION_REQUIRED")
    require(set(label_index) == {"entails", "neutral", "contradicts"}
            and all(type(i) is int for i in label_index.values()) and set(label_index.values()) == {0, 1, 2}, "PAIR_LABEL_ORDER")
    require(tuple(anchor_logits.shape) == (1, 3) and tuple(counterpart_logits.shape) == (1, 3), "PAIR_BATCH_ONE")
    a, b = (anchor_logits, counterpart_logits) if anchor_is_a else (counterpart_logits, anchor_logits)
    positive, neutral = PAIR_OBJECTIVE["directions"][kind]
    difference = (a[:, label_index[positive]] - a[:, label_index[neutral]]) - (b[:, label_index[positive]] - b[:, label_index[neutral]])
    return torch.nn.functional.softplus(PAIR_OBJECTIVE["margin"] - difference).mean()


def scaled_anchor_loss(ce, pair_term=None):
    return ce / 8 if pair_term is None else (ce + PAIR_OBJECTIVE["weight"] * pair_term) / 8


def validate_training(training, version):
    common = {"updates", "presentations", "epochs", "seed", "baseBefore", "baseAfter", "fitPins"}
    require(version in ("TEMPORAL_NLI_QV_LORA/1", PAIR_VERSION), "ADAPTER_VERSION")
    expected = common if version == "TEMPORAL_NLI_QV_LORA/1" else common | {"objective", "pairIndexSha256", "accounting"}
    require(type(training) is dict and set(training) == expected, "ADAPTER_TRAINING_FIELDS")
    require(type(training["updates"]) is int and training["updates"] == 270
            and type(training["presentations"]) is int and training["presentations"] == 2160
            and type(training["epochs"]) is int and training["epochs"] == 2
            and type(training["seed"]) is int and training["seed"] == SEED, "ADAPTER_TRAINING_COUNTS")
    require(isinstance(training["baseBefore"], str) and len(training["baseBefore"]) == 64
            and all(c in "0123456789abcdef" for c in training["baseBefore"])
            and training["baseBefore"] == training["baseAfter"], "ADAPTER_BASE_CHANGED")
    require(type(training["fitPins"]) is list and len(training["fitPins"]) == 6
            and all(isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v) for v in training["fitPins"]), "ADAPTER_FIT_PINS")
    if version == PAIR_VERSION:
        require(canonical(training["objective"]) == canonical(PAIR_OBJECTIVE), "ADAPTER_PAIR_OBJECTIVE")
        pin = training["pairIndexSha256"]
        require(isinstance(pin, str) and len(pin) == 64 and all(c in "0123456789abcdef" for c in pin), "ADAPTER_PAIR_PIN")
        accounting = training["accounting"]
        counts = {"ceAnchors": 2160, "anchorForwards": 2160, "extraSubjectForwards": 720,
                  "extraTimeForwards": 480, "totalForwards": 3360, "subjectPairTerms": 720, "timePairTerms": 480}
        require(type(accounting) is dict and set(accounting) == (set(counts) | {"anchorTokens", "extraTokens", "totalTokens"}),
                "ADAPTER_PAIR_ACCOUNTING_FIELDS")
        require(all(type(accounting[key]) is int and accounting[key] == value for key, value in counts.items()),
                "ADAPTER_PAIR_ACCOUNTING_COUNTS")
        require(all(type(accounting[key]) is int for key in ("anchorTokens", "extraTokens", "totalTokens"))
                and 2160 <= accounting["anchorTokens"] <= 2160 * 512
                and 1200 <= accounting["extraTokens"] <= 1200 * 512
                and accounting["totalTokens"] == accounting["anchorTokens"] + accounting["extraTokens"], "ADAPTER_PAIR_TOKENS")


class LoRALinear(torch.nn.Module):
    def __init__(self, base, generator):
        super().__init__()
        require(type(base) is torch.nn.Linear and base.weight.dtype == torch.float32, "ORIGINAL_FP32_LINEAR_REQUIRED")
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        a = torch.empty((8, base.in_features), dtype=torch.float32, device="cpu")
        torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=generator)
        self.lora_A = torch.nn.Parameter(a.to(base.weight.device))
        self.lora_B = torch.nn.Parameter(torch.zeros((base.out_features, 8), dtype=torch.float32, device=base.weight.device))

    def forward(self, value):
        return self.base(value) + 2 * torch.nn.functional.linear(
            torch.nn.functional.linear(value, self.lora_A), self.lora_B)


def adapter_parameter_names():
    return {f"{name}.{suffix}" for name in TARGETS for suffix in ("lora_A", "lora_B")}


def install(model):
    require(not any(isinstance(m, LoRALinear) for m in model.modules()), "ADAPTER_ALREADY_INSTALLED")
    # Validate the entire target set before mutating the model.
    originals = []
    for name in TARGETS:
        original = model.get_submodule(name)
        require(type(original) is torch.nn.Linear and original.weight.dtype == torch.float32
                and (original.in_features, original.out_features) == (768, 768), "ADAPTER_TARGET_SHAPE")
        originals.append(original)
    for p in model.parameters():
        p.requires_grad_(False)
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    for name, original in zip(TARGETS, originals, strict=True):
        parent, leaf = name.rsplit(".", 1)
        setattr(model.get_submodule(parent), leaf, LoRALinear(original, generator))
    model.eval()
    require({n for n, p in model.named_parameters() if p.requires_grad} == adapter_parameter_names(), "TRAINABLE_SET")
    return model


def state(model):
    return {name: p.detach().cpu().clone() for name, p in model.named_parameters() if name in adapter_parameter_names()}


def validate_state(value):
    require(type(value) is dict and set(value) == adapter_parameter_names(), "ADAPTER_EXACT_TENSOR_SET")
    for name, tensor in value.items():
        shape = (8, 768) if name.endswith(".lora_A") else (768, 8)
        require(type(tensor) is torch.Tensor and tensor.dtype == torch.float32 and tensor.device.type == "cpu"
                and tuple(tensor.shape) == shape and tensor.layout == torch.strided, "ADAPTER_TENSOR_SHAPE_OR_DTYPE")
        require(bool(torch.isfinite(tensor).all()), "ADAPTER_NONFINITE")


def apply_state(model, value):
    validate_state(value)
    parameters = dict(model.named_parameters())
    require(adapter_parameter_names().issubset(parameters), "ADAPTER_NOT_INSTALLED")
    with torch.no_grad():
        for name, tensor in value.items():
            parameters[name].copy_(tensor.to(parameters[name].device))
    model.eval()


def base_digest(model):
    digest = hashlib.sha256()
    tensors = []
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if name not in adapter_parameter_names():
            tensors.append((name.replace(".base.", "."), tensor))
    for name, tensor in sorted(tensors, key=lambda entry: entry[0]):
        digest.update(canonical([name, str(tensor.dtype), list(tensor.shape)]).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def state_digest(value):
    validate_state(value)
    digest = hashlib.sha256()
    for name in sorted(value):
        digest.update(name.encode())
        digest.update(value[name].contiguous().numpy().tobytes())
    return digest.hexdigest()


def export_final(model, path, training, *, version="TEMPORAL_NLI_QV_LORA/1"):
    require(training["updates"] == 270 and training["presentations"] == 2160
            and training["epochs"] == 2 and training["seed"] == SEED
            and training["baseBefore"] == training["baseAfter"], "INCOMPLETE_FINAL_ADAPTER")
    require(version in ("TEMPORAL_NLI_QV_LORA/1", PAIR_VERSION), "ADAPTER_VERSION")
    if version == PAIR_VERSION:
        validate_training(training, version)
    weights = state(model)
    validate_state(weights)
    require(any(bool(t.ne(0).any()) for n, t in weights.items() if n.endswith(".lora_B")), "UNCHANGED_ADAPTER")
    package = {"version": version, "base": {"modelId": BASE_ID, "revision": BASE_REVISION, "assetsSha256": BASE_ASSETS},
               "config": CONFIG, "targets": list(TARGETS), "state": weights, "training": training}
    with Path(path).open("xb") as stream:
        torch.save(package, stream)
    return sha(Path(path).read_bytes())


def read_package(path, expected_sha256, base_assets_sha256):
    source = Path(path)
    require(source.is_absolute() and source.stat().st_size <= 8 * 1024**2, "ADAPTER_FILE_LIMIT")
    raw = source.read_bytes()
    require(len(raw) <= 8 * 1024**2 and sha(raw) == expected_sha256, "ADAPTER_SHA256_MISMATCH")
    # Decode precisely the bytes that were hashed; no reopen between hash and load.
    package = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    require(type(package) is dict and set(package) == {"version", "base", "config", "targets", "state", "training"}, "ADAPTER_FIELDS")
    require(package["version"] in ("TEMPORAL_NLI_QV_LORA/1", PAIR_VERSION) and base_assets_sha256 == BASE_ASSETS
            and package["base"] == {"modelId": BASE_ID, "revision": BASE_REVISION, "assetsSha256": BASE_ASSETS}, "ADAPTER_BASE_MISMATCH")
    require(canonical(package["config"]) == canonical(CONFIG) and package["targets"] == list(TARGETS), "ADAPTER_CONFIGURATION")
    validate_state(package["state"])
    validate_training(package["training"], package["version"])
    require(any(bool(t.ne(0).any()) for n, t in package["state"].items() if n.endswith(".lora_B")), "UNCHANGED_ADAPTER")
    return package
