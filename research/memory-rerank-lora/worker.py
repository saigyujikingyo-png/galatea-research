"""Frozen BGE context LoRA. Official CLI requires external source/input pins.

Import has no model/tokenizer/CUDA access. Synthetic callers stay CPU-only.
The outer owner holds the once claim and enforces physical process timeouts.
"""
import argparse
import importlib.metadata
import math
import os
from pathlib import Path
import platform
import sys
import time

import torch
from safetensors.torch import load_file, save_file

# A standalone script and the synthetic test both use this local stdlib validator.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as contract

require = contract.require
SOURCE_PATHS = ("research/memory-rerank-lora/PROTOCOL.md", "research/memory-rerank-lora/data.py",
                "research/memory-rerank-lora/worker.py", "test/test-memory-rerank-lora.py")
TARGETS = tuple(f"roberta.encoder.layer.{layer}.attention.self.{part}"
                for layer in range(20, 24) for part in ("query", "value"))
ADAPTER_KEYS = tuple(f"{name}.lora_{part}" for name in TARGETS for part in ("A", "B"))
MANIFEST_SHA256 = "6ded7f0ac5938c566e35510f228cdf668297be76aa1d6de1ec1877dd97311431"
RANK, ALPHA, SEED = 4, 8, 20261106
ALLOCATOR_BYTES = 11 * 1024**3 // 2
MIN_FREE_BYTES = 6 * 1024**3
HYPER = {"rank": RANK, "alpha": ALPHA, "seed": SEED, "dropout": 0,
         "lr": 0.0001, "betas": [0.9, 0.999], "eps": 1e-8, "weightDecay": 0,
         "clipNorm": 1, "dtype": "float32", "attention": "eager", "tf32": False,
         "temperature": 1, "anchorWeight": 0.1, "arm": "context"}
LOSS = "required-groups-logsumexp-rank-plus-pointwise-anchor-v1"
VERSIONS = {"python": "3.12.14", "torch": "2.13.0+cu130", "transformers": "4.57.3",
            "tokenizers": "0.22.1", "safetensors": "0.8.0", "accelerate": "1.12.0",
            "huggingface-hub": "0.36.0", "numpy": "2.5.4"}


def source_hashes():
    root = Path(__file__).resolve().parents[2]
    return {name: contract.sha((root / name).read_bytes()) for name in SOURCE_PATHS}


def verify_source_pins(path, expected_sha):
    pins = contract.read_bound(path, expected_sha, 8192)
    contract.keys(pins, SOURCE_PATHS, "SOURCE_PIN_FIELDS")
    for value in pins.values():
        contract.digest(value)
    require(pins == source_hashes(), "SOURCE_PIN_MISMATCH")
    return pins


def runtime_versions():
    return {"python": platform.python_version(),
            **{name: importlib.metadata.version(name) for name in VERSIONS if name != "python"}}


class LoRALinear(torch.nn.Module):
    """Preserve the original module; no train/eval merge and no base .data write."""
    def __init__(self, base, generator):
        super().__init__()
        require(type(base) is torch.nn.Linear and base.weight.dtype == torch.float32,
                "ORIGINAL_LINEAR_REQUIRED")
        self.base = base
        for parameter in base.parameters():
            parameter.requires_grad_(False)
        self.lora_A = torch.nn.Parameter(torch.empty((RANK, base.in_features), dtype=torch.float32,
                                                     device="cpu"))
        self.lora_B = torch.nn.Parameter(torch.zeros((base.out_features, RANK), dtype=torch.float32,
                                                     device="cpu"))
        torch.nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5), generator=generator)
        self.lora_A = torch.nn.Parameter(self.lora_A.detach().to(base.weight.device))
        self.lora_B = torch.nn.Parameter(self.lora_B.detach().to(base.weight.device))

    def forward(self, value):
        return self.base(value) + torch.nn.functional.linear(
            torch.nn.functional.linear(value, self.lora_A), self.lora_B) * (ALPHA / RANK)


def install_adapter(model, width=1024):
    require(not any(isinstance(module, LoRALinear) for module in model.modules()), "ALREADY_WRAPPED")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    for name in TARGETS:
        original = model.get_submodule(name)
        require(type(original) is torch.nn.Linear and
                (original.in_features, original.out_features) == (width, width), "TARGET_SHAPE")
        parent_name, leaf = name.rsplit(".", 1)
        setattr(model.get_submodule(parent_name), leaf, LoRALinear(original, generator))
    model.eval()
    assert_parameters(model, width)
    return model


def adapter_parameters(model):
    return {name: value for name, value in model.named_parameters() if name in ADAPTER_KEYS}


def assert_parameters(model, width=1024, require_grads=False):
    parameters = dict(model.named_parameters())
    trainable = {name for name, value in parameters.items() if value.requires_grad}
    require(trainable == set(ADAPTER_KEYS), "TRAINABLE_ALLOWLIST")
    require(not model.training and all(not module.training for module in model.modules()), "EVAL_REQUIRED")
    for name, value in parameters.items():
        require(value.dtype == torch.float32, "PARAMETER_DTYPE")
        if name in ADAPTER_KEYS:
            expected = (RANK, width) if name.endswith("_A") else (width, RANK)
            require(tuple(value.shape) == expected and bool(torch.isfinite(value).all()), "ADAPTER_TENSOR")
            if require_grads:
                require(value.grad is not None and bool(torch.isfinite(value.grad).all()), "ADAPTER_GRADIENT")
        else:
            require(not value.requires_grad and value.grad is None, "BASE_GRADIENT")


def make_optimizer(model, width=1024):
    assert_parameters(model, width)
    optimizer = torch.optim.AdamW([adapter_parameters(model)[key] for key in ADAPTER_KEYS],
                                 lr=HYPER["lr"], betas=tuple(HYPER["betas"]), eps=HYPER["eps"],
                                 weight_decay=0, foreach=False, fused=False)
    assert_optimizer(model, optimizer)
    return optimizer


def assert_optimizer(model, optimizer):
    require(type(optimizer) is torch.optim.AdamW and len(optimizer.param_groups) == 1, "OPTIMIZER_TYPE")
    group = optimizer.param_groups[0]
    expected = [id(adapter_parameters(model)[name]) for name in ADAPTER_KEYS]
    require([id(value) for value in group["params"]] == expected and len(set(expected)) == 16,
            "OPTIMIZER_ALLOWLIST")
    require(group["lr"] == HYPER["lr"] and group["betas"] == tuple(HYPER["betas"]) and
            group["eps"] == HYPER["eps"] and group["weight_decay"] == 0 and
            group["foreach"] is False and group["fused"] is False and
            group["amsgrad"] is False and group["maximize"] is False, "OPTIMIZER_RECIPE")


def group_loss(scores, groups):
    require(scores.ndim == 1 and scores.numel() == 4 and scores.dtype == torch.float32 and
            bool(torch.isfinite(scores).all()), "LOSS_SCORES")
    require(type(groups) is list, "LOSS_GROUPS")
    if not groups:
        return torch.nn.functional.softplus(scores).mean()
    positive = set()
    for group in groups:
        require(type(group) is list and len(group) > 0 and len(group) == len(set(group)) and
                all(type(index) is int and 0 <= index < 4 for index in group), "LOSS_GROUP")
        positive.update(group)
    u = torch.stack([torch.logsumexp(scores[group], dim=0) for group in groups])
    negatives = [index for index in range(4) if index not in positive]
    anchor = torch.nn.functional.softplus(-u).mean()
    rank = scores.new_zeros(())
    if negatives:
        negative = scores[negatives]
        v = torch.logsumexp(negative, dim=0)
        rank = (torch.logaddexp(u, v) - u).mean()
        anchor = anchor + torch.nn.functional.softplus(negative).mean()
    return rank + HYPER["anchorWeight"] * anchor


def tensor_hash(value):
    import hashlib
    digest = hashlib.sha256()
    flat = value.detach().contiguous().view(-1)
    for start in range(0, flat.numel(), 1024 * 1024):
        digest.update(flat[start:start + 1024 * 1024].cpu().numpy().tobytes(order="C"))
    return digest.hexdigest()


def base_fingerprint(model):
    # Include buffers and original bias/classifier values; exclude only exact A/B.
    result = []
    for kind, members in (("parameter", model.named_parameters()), ("buffer", model.named_buffers())):
        for name, value in members:
            if name not in ADAPTER_KEYS:
                result.append([kind, name, str(value.dtype), list(value.shape), tensor_hash(value)])
    return contract.sha(contract.canonical(result))


def write_json_new(path, value):
    with Path(path).open("xb") as handle:
        handle.write(contract.canonical(value) + b"\n")
        handle.flush()
        os.fsync(handle.fileno())


class Progress:
    """One owned run receipt, not a retry ledger. Attempt precedes every call."""
    def __init__(self, output_dir, mode):
        self.output = Path(output_dir)
        self.output.mkdir(parents=False, exist_ok=False)
        self.value = {"mode": mode, "workerPid": os.getpid(), "status": "RUNNING", "phase": "preflight",
                      "forwardCalls": 0, "forwardReturns": 0, "trainingPairs": 0,
                      "baselinePairs": 0, "coldPairs": 0, "probePairs": 0,
                      "backwardCalls": 0, "backwardReturns": 0,
                      "optimizerCalls": 0, "optimizerReturns": 0,
                      "environment": {name: os.environ.get(name) for name in
                                      ("TEMP", "TMP", "TMPDIR", "PYTHONDONTWRITEBYTECODE",
                                       "CUDA_VISIBLE_DEVICES")}}
        self.persist()

    def persist(self):
        path = self.output / "progress.json"
        temporary = self.output / "progress.pending.json"
        # Only this new run's own current receipt is replaced; old runs are never opened.
        with temporary.open("wb") as handle:
            handle.write(contract.canonical(self.value) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)

    def count(self, key, amount=1):
        self.value[key] += amount
        self.persist()


class Budget:
    def __init__(self, started_unix, mode, micro=False):
        require(type(started_unix) in (float, int) and math.isfinite(started_unix), "START_CLOCK")
        self.started_unix = started_unix
        self.total_limit = 600 if micro else 5400
        self.phase_start = time.monotonic()
        self.phase_limit = 600 if micro else (3000 if mode == "train" else 900)
        self.save_probe_start = None
        self.check()

    def check(self):
        require(0 <= time.time() - self.started_unix < self.total_limit, "TOTAL_TIMEOUT")
        require(time.monotonic() - self.phase_start < self.phase_limit, "PHASE_TIMEOUT")
        if self.save_probe_start is not None:
            require(0 <= time.time() - self.save_probe_start < 600, "SAVE_PROBE_TIMEOUT")

    def export_phase(self):
        self.save_probe_start = time.time()
        self.phase_start, self.phase_limit = time.monotonic(), 600
        self.check()


def load_official(args, budget, progress):
    old = contract.old_worker()
    assets = old.verify_artifacts(args.model_root, args.manifest, MANIFEST_SHA256, budget, {})
    versions = runtime_versions()
    require(versions == VERSIONS, "RUNTIME_VERSION_MISMATCH")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    budget.check()
    # Only the explicitly invoked official CLI can reach CUDA or official assets.
    require(torch.cuda.is_available(), "CUDA_UNAVAILABLE")
    free, total = torch.cuda.mem_get_info(0)
    require(free >= MIN_FREE_BYTES and total >= ALLOCATOR_BYTES, "CUDA_FREE_MEMORY")
    torch.cuda.set_per_process_memory_fraction(ALLOCATOR_BYTES / total, 0)
    torch.cuda.reset_peak_memory_stats(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    progress.value.update(runtime=versions, admissionFreeBytes=free, allocatorBytes=ALLOCATOR_BYTES)
    progress.persist()
    tokenizer = AutoTokenizer.from_pretrained(str(assets), use_fast=True, from_slow=False,
                                              local_files_only=True, trust_remote_code=False, token=False)
    require(tokenizer.is_fast is True and tokenizer.num_special_tokens_to_add(pair=True) == 4 and
            (tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id) == (0, 2, 1),
            "TOKENIZER_CONFIGURATION")
    tokenizer.padding_side = "right"
    budget.check()
    model, info = AutoModelForSequenceClassification.from_pretrained(
        str(assets), dtype=torch.float32, use_safetensors=True, local_files_only=True,
        trust_remote_code=False, token=False, attn_implementation="eager", output_loading_info=True)
    require(type(info) is dict and all(key in info and type(info[key]) in (list, set) and not info[key]
            for key in ("missing_keys", "unexpected_keys", "mismatched_keys")) and
            "error_msgs" in info and type(info["error_msgs"]) is list and not info["error_msgs"],
            "MODEL_LOADING_INFO")
    config = model.config
    require(config.model_type == "xlm-roberta" and config.num_labels == 1 and
            config.architectures == ["XLMRobertaForSequenceClassification"] and
            config.max_position_embeddings == 8194 and config.hidden_size == 1024 and
            config.num_hidden_layers == 24 and config._attn_implementation == "eager" and
            (config.bos_token_id, config.eos_token_id, config.pad_token_id) == (0, 2, 1),
            "MODEL_CONFIGURATION")
    require(sum(value.numel() for value in model.parameters()) == old.PARAMETER_COUNT and
            sum(value.numel() for value in model.classifier.parameters()) == 1050625 and
            all(value.dtype == torch.float32 for value in model.parameters()), "ORIGINAL_MODEL_PARAMETERS")
    install_adapter(model)
    model.to("cuda:0").eval()
    require(all(value.device.type == "cuda" and value.device.index == 0
                for value in model.parameters()), "MODEL_DEVICE")
    require(all(value.device.type == "cuda" and value.device.index == 0 and
                (not value.is_floating_point() or value.dtype == torch.float32)
                for value in model.buffers()), "MODEL_BUFFERS")
    require(sum(value.numel() for value in adapter_parameters(model).values()) == 65536,
            "ADAPTER_PARAMETER_COUNT")
    budget.check()
    return old, tokenizer, model, versions


class Engine:
    def __init__(self, old, tokenizer, model, budget, progress, device, width=1024):
        self.old, self.tokenizer, self.model = old, tokenizer, model
        self.budget, self.progress, self.device, self.width = budget, progress, device, width
        self.stopped = False

    def prepare(self, queries):
        prepared = {}
        for query in queries:
            texts = []
            for pair in query["pairs"]:
                self.budget.check()
                result = self.old.prepare_text(self.tokenizer, pair["queryText"], pair["statement"],
                    kind=pair["kind"], as_of=pair["asOf"], created_at=pair["createdAt"],
                    valid_from=pair["validFrom"], valid_to=pair["validTo"], deadline=self.budget)
                require(result["status"] == "READY", "TEXT_" + str(result["reason"]))
                texts.append(result["texts"]["context"])
            prepared[query["queryId"]] = texts
        return prepared

    def forward(self, texts, category, training):
        require(not self.stopped, "ENGINE_STOPPED")
        try:
            self.budget.check()
            require(0 < len(texts) <= 2, "FORWARD_BATCH")
            encoded = self.tokenizer([item["query"] for item in texts],
                [item["document"] for item in texts], add_special_tokens=True,
                padding="max_length", max_length=1024, truncation=False, return_tensors="pt",
                return_attention_mask=True, return_token_type_ids=False)
            ids, mask = encoded["input_ids"], encoded["attention_mask"]
            require(tuple(ids.shape) == (len(texts), 1024) and tuple(mask.shape) == (len(texts), 1024)
                    and ids.dtype == mask.dtype == torch.int64, "BATCH_SHAPE_DTYPE")
            for expected, actual, attention in zip(texts, ids.tolist(), mask.tolist()):
                n = len(expected["ids"])
                require(n <= 1024 and actual == expected["ids"] + [1] * (1024 - n) and
                        attention == [1] * n + [0] * (1024 - n), "BATCH_RIGHT_PADDING")
            inputs = {"input_ids": ids.to(self.device), "attention_mask": mask.to(self.device)}
            self.budget.check()
            self.progress.count("forwardCalls")
            self.progress.count(category, len(texts))
            with torch.set_grad_enabled(training):
                output = self.model(**inputs, return_dict=True)
                self.progress.count("forwardReturns")
                self.budget.check()
                require(tuple(output.logits.shape) == (len(texts), 1) and
                        output.logits.dtype == torch.float32 and bool(torch.isfinite(output.logits).all()),
                        "LOGITS_SHAPE_DTYPE_FINITE")
                scores = output.logits[:, 0]
            return scores
        except BaseException:
            self.stopped = True
            raise

    def query_scores(self, texts, category, training):
        require(len(texts) == 4, "QUERY_FOUR_PAIRS")
        # Both B2 graphs remain alive until the single query loss/backwards.
        return torch.cat([self.forward(texts[:2], category, training),
                          self.forward(texts[2:], category, training)])


def train_batches(engine, queries, prepared, optimizer, epochs, accumulation):
    require(epochs > 0 and accumulation > 0 and torch.is_grad_enabled(), "TRAIN_GRAD_CONTEXT")
    try:
        for _epoch in range(epochs):
            for start in range(0, len(queries), accumulation):
                window = queries[start:start + accumulation]
                optimizer.zero_grad(set_to_none=True)
                for query in window:
                    scores = engine.query_scores(prepared[query["queryId"]], "trainingPairs", True)
                    loss = group_loss(scores, contract.group_indices(query)) / len(window)
                    require(bool(torch.isfinite(loss)), "NONFINITE_LOSS")
                    engine.budget.check()
                    engine.progress.count("backwardCalls")
                    loss.backward()
                    engine.progress.count("backwardReturns")
                    assert_parameters(engine.model, engine.width, require_grads=True)
                    engine.budget.check()
                assert_optimizer(engine.model, optimizer)
                norm = torch.nn.utils.clip_grad_norm_(list(adapter_parameters(engine.model).values()),
                                                      HYPER["clipNorm"], error_if_nonfinite=True)
                require(bool(torch.isfinite(norm)), "NONFINITE_GRADIENT_NORM")
                engine.budget.check()
                engine.progress.count("optimizerCalls")
                optimizer.step()
                engine.progress.count("optimizerReturns")
                assert_parameters(engine.model, engine.width, require_grads=True)
                engine.budget.check()
        optimizer.zero_grad(set_to_none=True)
    except BaseException:
        engine.stopped = True
        raise


def rank(scores):
    return sorted(range(len(scores)), key=lambda index: (-scores[index], index))


def score_queries(engine, queries, prepared, category, output_file=None):
    result = []
    for query in queries:
        values = engine.query_scores(prepared[query["queryId"]], category, False).detach().cpu().tolist()
        result.append({"queryId": query["queryId"], "pairIds": [p["pairId"] for p in query["pairs"]],
                       "logits": values, "ranking": rank(values)})
        if output_file is not None:
            for pair, score in zip(query["pairs"], values):
                output_file.write(contract.canonical({"pairId": pair["pairId"], "arm": "context",
                                                      "score": score}) + b"\n")
            output_file.flush()
    return result


def compare_probes(expected, actual):
    require(type(expected) is list and len(expected) == len(actual) and len(actual) > 0, "PROBE_COUNT")
    for left, right in zip(expected, actual):
        contract.keys(left, ("queryId", "pairIds", "logits", "ranking"), "PROBE_FIELDS")
        require(left["queryId"] == right["queryId"] and left["pairIds"] == right["pairIds"] and
                left["ranking"] == right["ranking"], "PROBE_BINDING_RANKING")
        require(type(left["logits"]) is list and len(left["logits"]) == 4 and
                all(type(value) in (int, float) and math.isfinite(value) for value in left["logits"]),
                "PROBE_LOGITS")
        require(torch.allclose(torch.tensor(left["logits"], dtype=torch.float32, device="cpu"),
                               torch.tensor(right["logits"], dtype=torch.float32, device="cpu"),
                               atol=1e-6, rtol=1e-6), "PROBE_LOGITS_MISMATCH")


def official_binding(profile, fit_sha, inference_sha, fit_source, sources, fingerprint, versions,
                     micro_ids):
    old = contract.old_worker()
    require(profile in ("formal", "micro"), "OFFICIAL_PROFILE")
    contract.digest(fit_sha)
    contract.keys(fit_source, contract.FIT_SOURCE_FIELDS, "FIT_SOURCE_FIELDS")
    for value in fit_source.values():
        contract.digest(value)
    require(fit_source["familyMapSha256"] == contract.FAMILY_MAP_SHA256, "FAMILY_MAP_SHA256")
    return {"domain": "official-" + profile, "width": 1024,
            "base": {"modelId": old.MODEL_ID, "revision": old.REVISION,
                     "manifestSha256": MANIFEST_SHA256,
                     "artifacts": {name: [size, sha] for name, (size, sha) in old.ARTIFACTS.items()}},
            "baseFingerprint": fingerprint, "source": sources, "oldWorkerSha256": contract.OLD_WORKER_SHA256,
            "templateSha256": old.TEMPLATE_SHA256,
            "inputs": {"fitSha256": fit_sha, "inferenceSha256": inference_sha, "fitSource": fit_source},
            "split": {"prefix": contract.SPLIT, "familyMapSha256": contract.FAMILY_MAP_SHA256},
            "loss": LOSS, "hyperparameters": HYPER, "runtime": versions,
            "plan": {"epochs": 3 if profile == "formal" else 2,
                     "accumulation": 8 if profile == "formal" else 1,
                     "microQueryIds": micro_ids}}


def save_checkpoint(directory, model, binding, probes, progress, save_probe_start, width=1024):
    require(binding["width"] == width and binding["baseFingerprint"] == base_fingerprint(model),
            "CHECKPOINT_BASE_FINGERPRINT")
    assert_parameters(model, width)
    directory = Path(directory)
    directory.mkdir(parents=False, exist_ok=False)
    tensors = {name: value.detach().cpu().contiguous().clone()
               for name, value in adapter_parameters(model).items()}
    validate_tensors(tensors, width)
    path = directory / "adapter.safetensors"
    save_file(tensors, str(path), metadata={"format": "memory-rerank-lora-adapter-v1",
              "domain": binding["domain"], "bindingSha256": contract.sha(contract.canonical(binding))})
    metadata = {"format": "memory-rerank-lora-checkpoint-v1", "binding": binding,
                "tensorSha256": {name: tensor_hash(value) for name, value in tensors.items()},
                "safetensorsSha256": contract.sha(path.read_bytes()), "probes": probes,
                "counts": {key: progress.value[key] for key in
                           ("forwardCalls", "forwardReturns", "trainingPairs", "probePairs",
                            "backwardCalls", "backwardReturns", "optimizerCalls", "optimizerReturns")},
                "saveProbeStartedUnix": save_probe_start, "writerPid": os.getpid()}
    write_json_new(directory / "checkpoint.json", metadata)
    return contract.sha((directory / "checkpoint.json").read_bytes())


def validate_tensors(tensors, width):
    require(type(tensors) is dict and set(tensors) == set(ADAPTER_KEYS), "CHECKPOINT_TENSOR_KEYS")
    for name, value in tensors.items():
        expected = (RANK, width) if name.endswith("_A") else (width, RANK)
        require(tuple(value.shape) == expected and value.dtype == torch.float32 and
                bool(torch.isfinite(value).all()), "CHECKPOINT_TENSOR_SHAPE_DTYPE_FINITE")


def checkpoint_metadata(directory, expected_sha):
    return contract.read_bound(Path(directory) / "checkpoint.json", expected_sha, 1024 * 1024)


def load_checkpoint(directory, expected_sha, model, expected_binding, width=1024):
    from safetensors import safe_open
    metadata = checkpoint_metadata(directory, expected_sha)
    contract.keys(metadata, ("format", "binding", "tensorSha256", "safetensorsSha256", "probes",
                             "counts", "saveProbeStartedUnix", "writerPid"), "CHECKPOINT_FIELDS")
    require(metadata["format"] == "memory-rerank-lora-checkpoint-v1" and
            metadata["binding"] == expected_binding, "CHECKPOINT_BINDING")
    require(expected_binding["width"] == width and
            expected_binding["baseFingerprint"] == base_fingerprint(model), "CHECKPOINT_BASE_FINGERPRINT")
    path = Path(directory) / "adapter.safetensors"
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 2 * 1024 * 1024,
            "CHECKPOINT_TENSOR_FILE")
    require(contract.sha(path.read_bytes()) == contract.digest(metadata["safetensorsSha256"]),
            "CHECKPOINT_FILE_SHA256")
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        require(set(handle.keys()) == set(ADAPTER_KEYS) and handle.metadata() ==
                {"format": "memory-rerank-lora-adapter-v1", "domain": expected_binding["domain"],
                 "bindingSha256": contract.sha(contract.canonical(expected_binding))},
                "SAFETENSORS_BINDING")
    tensors = load_file(str(path), device="cpu")
    validate_tensors(tensors, width)
    require(metadata["tensorSha256"] == {name: tensor_hash(value) for name, value in tensors.items()},
            "CHECKPOINT_TENSOR_SHA256")
    with torch.no_grad():
        for name, value in adapter_parameters(model).items():
            value.copy_(tensors[name].to(value.device))
    assert_parameters(model, width)
    require(base_fingerprint(model) == expected_binding["baseFingerprint"], "BASE_CHANGED_ON_LOAD")
    return metadata


def select_micro(fit, micro_ids):
    require(len(micro_ids) == 4 and len(set(micro_ids)) == 4, "MICRO_FOUR_QUERY_IDS")
    by_id = {query["queryId"]: query for query in fit["queries"]}
    require(all(query_id in by_id for query_id in micro_ids), "MICRO_QUERY_NOT_FIT")
    queries = [by_id[query_id] for query_id in micro_ids]
    require(len({query["familyId"] for query in queries}) == 4 and
            all(contract.is_fit(query["familyId"]) for query in queries), "MICRO_FOUR_FIT_FAMILIES")
    return queries


def expected_training_counts(profile):
    updates, queries, pairs, probes = (81, 627, 2508, 32) if profile == "formal" else (8, 8, 32, 16)
    return {"forwardCalls": pairs // 2 + probes // 2, "forwardReturns": pairs // 2 + probes // 2,
            "trainingPairs": pairs, "probePairs": probes, "backwardCalls": queries,
            "backwardReturns": queries, "optimizerCalls": updates, "optimizerReturns": updates}


def run_official(args):
    profile = "micro" if args.mode == "micro" else args.profile
    require(args.mode in ("baseline", "train", "cold-score", "micro"), "MODE")
    require(profile == "formal" or args.mode in ("micro", "cold-score"), "PROFILE_MODE")
    micro_ids = args.micro_query_ids.split(",") if args.micro_query_ids else []
    require((profile == "formal" and not micro_ids) or
            (profile == "micro" and len(micro_ids) == 4 and len(set(micro_ids)) == 4), "PROFILE_QUERY_IDS")
    for query_id in micro_ids:
        contract.identifier(query_id)
    training = args.mode in ("train", "micro")
    require(bool(args.fit) == training and bool(args.fit_sha256) == (args.mode != "baseline"),
            "FIT_MODE_ARGUMENTS")
    require(bool(args.checkpoint) == (args.mode == "cold-score") and
            bool(args.checkpoint_sha256) == (args.mode == "cold-score"), "CHECKPOINT_MODE_ARGUMENTS")
    progress = Progress(args.output_dir, args.mode)
    started = time.monotonic()
    engine = None
    try:
        budget = Budget(args.started_unix, args.mode, profile == "micro")
        sources = verify_source_pins(args.source_pins, args.source_pins_sha256)
        inference = contract.load_projection(args.inference, args.inference_sha256, False)
        fit = None
        if training:
            fit = contract.load_projection(args.fit, args.fit_sha256, True)
            contract.match_fit_inference(fit, inference)
        progress.value.update(source=sources, inferenceSha256=args.inference_sha256,
                              fitSha256=args.fit_sha256, profile=profile)
        progress.persist()
        # Reject wrong domain/source/base before loading any official model payload.
        cold = None
        if args.mode == "cold-score":
            cold = checkpoint_metadata(args.checkpoint, args.checkpoint_sha256)
            require(type(cold) is dict and type(cold.get("binding")) is dict, "CHECKPOINT_FIELDS")
            binding = cold["binding"]
            require(binding.get("domain") == "official-" + profile and binding.get("width") == 1024 and
                    binding.get("source") == sources, "CHECKPOINT_DOMAIN_SOURCE")
            require(cold.get("writerPid") != os.getpid(), "COLD_PROCESS_REQUIRED")
            require(cold.get("counts") == expected_training_counts(profile), "CHECKPOINT_STEP_COUNTS")
            require(type(cold.get("saveProbeStartedUnix")) in (int, float) and
                    math.isfinite(cold["saveProbeStartedUnix"]), "SAVE_PROBE_CLOCK")
            budget.save_probe_start = cold["saveProbeStartedUnix"]
            budget.check()
        old, tokenizer, model, versions = load_official(args, budget, progress)
        engine = Engine(old, tokenizer, model, budget, progress, "cuda:0")
        fingerprint = base_fingerprint(model)
        budget.check()
        progress.value["baseFingerprint"] = fingerprint
        progress.persist()
        if args.mode == "baseline":
            progress.value["phase"] = "baseline"
            prepared = engine.prepare(inference["queries"])
            with (progress.output / "scores.jsonl").open("xb") as output:
                score_queries(engine, inference["queries"], prepared, "baselinePairs", output)
            require(progress.value["baselinePairs"] == 1192 and progress.value["forwardCalls"] == 596 and
                    progress.value["forwardReturns"] == 596 and progress.value["optimizerCalls"] == 0,
                    "BASELINE_COUNTS")
        elif training:
            queries = fit["queries"] if profile == "formal" else select_micro(fit, micro_ids)
            prepared = engine.prepare(queries)
            progress.value["phase"] = "training"
            optimizer = make_optimizer(model)
            train_batches(engine, queries, prepared, optimizer,
                          epochs=3 if profile == "formal" else 2,
                          accumulation=8 if profile == "formal" else 1)
            # The optimizer is deliberately not serialized or carried to cold scoring.
            del optimizer
            require(base_fingerprint(model) == fingerprint, "BASE_CHANGED_DURING_TRAIN")
            budget.export_phase()
            progress.value["phase"] = "save-probe"
            by_id = {query["queryId"]: query for query in inference["queries"]}
            probes = (inference["queries"][:8] if profile == "formal" else
                      [by_id[query_id] for query_id in micro_ids])
            frozen_probe = score_queries(engine, probes, engine.prepare(probes), "probePairs")
            expected = expected_training_counts(profile)
            require({key: progress.value[key] for key in expected} == expected, "TRAINING_COUNTS")
            binding = official_binding(profile, args.fit_sha256, args.inference_sha256,
                                       fit["source"], sources, fingerprint, versions, micro_ids)
            checkpoint_sha = save_checkpoint(progress.output / "checkpoint", model, binding,
                                              frozen_probe, progress, budget.save_probe_start)
            progress.value.update(checkpointSha256=checkpoint_sha,
                                  saveProbeStartedUnix=budget.save_probe_start)
        else:
            fit_source = cold["binding"]["inputs"]["fitSource"]
            require(all(fit_source[key] == inference["source"][key] for key in contract.SOURCE_FIELDS),
                    "COLD_SOURCE_PROJECTION_MISMATCH")
            binding = official_binding(profile, args.fit_sha256, args.inference_sha256, fit_source,
                                       sources, fingerprint, versions, micro_ids)
            loaded = load_checkpoint(args.checkpoint, args.checkpoint_sha256, model, binding)
            by_id = {query["queryId"]: query for query in inference["queries"]}
            require(all(query_id in by_id for query_id in micro_ids), "MICRO_INFERENCE_QUERY_IDS")
            probes = (inference["queries"][:8] if profile == "formal" else
                      [by_id[query_id] for query_id in micro_ids])
            progress.value["phase"] = "cold-probe"
            actual = score_queries(engine, probes, engine.prepare(probes), "probePairs")
            compare_probes(loaded["probes"], actual)
            budget.check()
            budget.save_probe_start = None
            progress.value["coldProbe"] = "MATCH_ATOL_RTOL_1E-6_AND_RANKING"
            if profile == "formal":
                progress.value["phase"] = "cold-score"
                prepared = engine.prepare(inference["queries"])
                with (progress.output / "scores.jsonl").open("xb") as output:
                    score_queries(engine, inference["queries"], prepared, "coldPairs", output)
            require(progress.value["coldPairs"] == (1192 if profile == "formal" else 0) and
                    progress.value["probePairs"] == (32 if profile == "formal" else 16) and
                    progress.value["optimizerCalls"] == progress.value["backwardCalls"] == 0,
                    "COLD_COUNTS")
        require(base_fingerprint(model) == fingerprint, "BASE_CHANGED")
        assert_parameters(model)
        require(verify_source_pins(args.source_pins, args.source_pins_sha256) == sources, "SOURCE_CHANGED")
        budget.check()
        progress.value.update(status="COMPLETE", quality="NOT_EVALUATED", fullEvaluation="NOT_RUN",
                              peakAllocatedBytes=torch.cuda.max_memory_allocated(0),
                              peakReservedBytes=torch.cuda.max_memory_reserved(0))
        require(progress.value["peakReservedBytes"] <= ALLOCATOR_BYTES, "ALLOCATOR_LIMIT")
    except BaseException as exc:
        if engine is not None:
            engine.stopped = True
        progress.value.update(status="FAILED_NO_RETRY", error=(str(exc) if
                              isinstance(exc, contract.ContractError) else type(exc).__name__))
    finally:
        progress.value["elapsedSeconds"] = time.monotonic() - started
        progress.persist()
        write_json_new(progress.output / "result.json", progress.value)
    return progress.value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("mode", choices=("baseline", "train", "cold-score", "micro"))
    for name in ("source-pins", "source-pins-sha256", "model-root", "manifest", "inference",
                 "inference-sha256", "output-dir"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--started-unix", required=True, type=float)
    parser.add_argument("--profile", choices=("formal", "micro"), default="formal")
    for name in ("fit", "fit-sha256", "checkpoint", "checkpoint-sha256", "micro-query-ids"):
        parser.add_argument("--" + name)
    result = run_official(parser.parse_args(argv))
    print(contract.canonical({"status": result["status"], "error": result.get("error"),
                              "optimizerCalls": result["optimizerCalls"],
                              "optimizerReturns": result["optimizerReturns"]}).decode("utf-8"))
    return 0 if result["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(contract.canonical({"status": "FAILED_NO_RETRY", "error": str(exc) if
              isinstance(exc, contract.ContractError) else type(exc).__name__}).decode("utf-8"), file=sys.stderr)
        sys.exit(1)
