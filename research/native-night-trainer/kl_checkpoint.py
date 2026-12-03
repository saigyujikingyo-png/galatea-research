"""Opt-in extension of the pinned public trainer; no model/device lifecycle owner."""
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

FORMAT = "native-night-full-checkpoint-v1"
TOKEN_CHUNK = 64
UPSTREAM = {
    "train_chat_qlora_sleep.py": "3aae5444a75450da0110fa3af677465023b1656338a551ad1e394d0184479b90",
    "nvfp4_qlora.py": "0987d69b8bf0c02fa3b43c9a9653627ba8ed7d88a9fa848672fb6e5a4d3b3581",
    "tools_encode.py": "cfb8f5486a1f32c881659bd347eb2cacf363361e4d9074efb8129f0d935db5e5",
}


def require(ok, code):
    if not ok:
        raise ValueError(code)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def exclusive_json(path, value):
    with open(path, "xb") as f:
        f.write(canonical(value) + b"\n")
        f.flush()
        os.fsync(f.fileno())


def pin_files(directory, expected):
    require(isinstance(expected, dict) and 0 < len(expected) <= 1024, "FILE_PINS")
    root = Path(directory)
    require(root.is_dir(), "FILES_MISSING")
    require({p.name for p in root.iterdir() if p.is_file()} == set(expected), "FILE_SET")
    for name, digest in expected.items():
        require(isinstance(name, str) and name not in (".", "..") and
                "/" not in name and "\\" not in name, "FILE_NAME")
        require(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest), "FILE_HASH")
        require(sha(root / name) == digest, "FILE_CHANGED")


def prepare_recipe(path, args):
    recipe = json.loads(Path(path).read_text(encoding="utf-8"))
    require(set(recipe) == {"version", "kl", "baseFiles", "initialAdapter"} and
            recipe["version"] == 1, "RECIPE")
    kl = recipe["kl"]
    require(set(kl) == {"direction", "referenceModelVersion", "temperature", "beta"}, "KL_RECIPE")
    require(kl["direction"] == "PRE_SLEEP_TO_CANDIDATE", "KL_DIRECTION")
    require(isinstance(kl["referenceModelVersion"], str) and
            re.fullmatch(r"[0-9a-f]{64}", kl["referenceModelVersion"]), "REFERENCE_VERSION")
    for key, low, high in (("temperature", .05, 100), ("beta", 0, 100)):
        value = kl[key]
        require(type(value) in (int, float) and math.isfinite(value) and low <= value <= high, "KL_NUMBER")
    require(bool(args.init_adapter), "INITIAL_ADAPTER_REQUIRED")
    require(isinstance(recipe["initialAdapter"], dict) and
            set(recipe["initialAdapter"]) == {"adapter_config.json", "adapter_model.safetensors"}, "ADAPTER_PINS")
    pin_files(args.model_dir, recipe["baseFiles"])
    pin_files(args.init_adapter, recipe["initialAdapter"])
    return json.loads(canonical(recipe))


def forward_kl_sum(candidate, teacher, temperature, beta):
    """beta*T^2 sum KL(p_pre/T || q_candidate/T), on already-selected positions."""
    require(candidate.ndim == 2 and candidate.shape == teacher.shape and candidate.numel() > 0, "KL_SHAPE")
    require(math.isfinite(temperature) and temperature > 0 and math.isfinite(beta) and beta >= 0, "KL_NUMBER")
    require(bool(torch.isfinite(candidate).all()) and bool(torch.isfinite(teacher).all()), "KL_NONFINITE")
    dtype = torch.float64 if candidate.dtype == torch.float64 else torch.float32
    log_p = F.log_softmax(teacher.detach().to(dtype) / temperature, dim=-1)
    log_q = F.log_softmax(candidate.to(dtype) / temperature, dim=-1)
    return beta * temperature ** 2 * (log_p.exp() * (log_p - log_q)).sum()


def cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(cpu_copy(v) for v in value)
    return value


class NightTraining:
    def __init__(self, model, engine, recipe, args, rank, world):
        self.model, self.engine, self.rank, self.world = model, engine, rank, world
        self.params = dict(engine.lora_parameters(model))
        require(bool(self.params) and all(p.dtype == torch.float32 and p.requires_grad
                                         for p in self.params.values()), "FP32_LORA_REQUIRED")
        require({n for n, p in model.named_parameters() if p.requires_grad} == set(self.params), "UNFROZEN_BASE")
        self.modules = {n: m for n, m in model.named_modules() if getattr(m, "lora_r", 0)}
        require(set(self.params) == {n + suffix for n in self.modules for suffix in (".lora_A", ".lora_B")}, "LORA_COVERAGE")
        self.reference = {n: p.detach().clone() for n, p in self.params.items()}
        self.active = False
        self.kl = recipe["kl"]
        ignored = {"out_dir", "teacher_kl_recipe", "full_checkpoint_dir", "resume_full_checkpoint", "resume_checkpoint_sha256"}
        engine_dir = Path(engine.__file__).parent
        self.binding = {
            "recipe": recipe, "world": world,
            "args": {k: v for k, v in vars(args).items() if k not in ignored},
            "data": {"train": sha(args.train_data), "eval": sha(args.eval_data)},
            "sources": {"helper": sha(__file__), **{n: sha(engine_dir / n) for n in UPSTREAM}},
            "torch": str(torch.__version__), "reduction": "original_mean_of_rank_active_token_means",
        }
        self.counts = dict(rows=0, attendedTokens=0, lossTokens=0, klPositions=0)
        binding_hash = hashlib.sha256(canonical(self.binding)).hexdigest()
        require(len(set(self._collect(binding_hash))) == 1, "RANK_BINDING_MISMATCH")

    @contextmanager
    def teacher(self):
        require(not self.active and all(not hasattr(m, "_night_reference") for m in self.modules.values()), "TEACHER_REENTRY")
        self.active = True
        modes = [(m, m.training) for m in self.model.modules()]
        try:
            self.model.eval()
            for name, module in self.modules.items():
                module._night_reference = (self.reference[name + ".lora_A"], self.reference[name + ".lora_B"])
            with torch.no_grad():
                yield
        finally:
            for module in self.modules.values():
                if hasattr(module, "_night_reference"):
                    del module._night_reference
            for module, training in modes:
                module.training = training
            self.active = False

    def _chunk_loss(self, candidate_hidden, teacher_hidden, targets):
        # Also scope the teacher head: never assume it cannot contain a LoRA.
        with self.teacher():
            teacher_logits = self.model.language_model.lm_head(teacher_hidden).float()
        candidate_logits = self.model.language_model.lm_head(candidate_hidden).float()
        ce = F.cross_entropy(candidate_logits, targets, reduction="sum")
        kl = forward_kl_sum(candidate_logits, teacher_logits, self.kl["temperature"], self.kl["beta"])
        return ce, kl

    def loss(self, ids, labels, checkpointing=True):
        targets = labels[:, 1:]
        selected = targets != -100
        count = int(selected.sum())
        require(count > 0, "NO_TARGET_TOKENS")
        with self.teacher():
            teacher_hidden = self.engine.forward_hidden(
                self.model, self.engine.embed_inputs(self.model, ids, None), False)[:, :-1][selected]
        # Candidate backbone checkpoint recomputation runs outside teacher scope.
        candidate_hidden = self.engine.forward_hidden(
            self.model, self.engine.embed_inputs(self.model, ids, None), checkpointing)[:, :-1][selected]
        targets = targets[selected]
        ce = candidate_hidden.new_zeros((), dtype=torch.float32)
        kl = candidate_hidden.new_zeros((), dtype=torch.float32)
        for begin in range(0, count, TOKEN_CHUNK):
            end = begin + TOKEN_CHUNK
            inputs = (candidate_hidden[begin:end], teacher_hidden[begin:end], targets[begin:end])
            # Checkpoint the complete head+CE+KL, not just the backbone. Otherwise
            # a loop would retain every chunk's vocabulary graph until backward.
            # Explicit tensor arguments avoid late-binding the final loop slice.
            if torch.is_grad_enabled():
                a, b = checkpoint(self._chunk_loss, *inputs, use_reentrant=False)
            else:
                a, b = self._chunk_loss(*inputs)
            ce, kl = ce + a, kl + b
        loss = ce + kl
        require(bool(torch.isfinite(loss)), "LOSS_NONFINITE")
        return loss, count, {"ceSum": ce.detach().item(), "weightedKlSum": kl.detach().item(), "klPositions": count}

    def record_step(self, lengths, count):
        self.counts["rows"] += len(lengths)
        self.counts["attendedTokens"] += sum(lengths)
        self.counts["lossTokens"] += count
        self.counts["klPositions"] += count

    def _collect(self, value):
        if self.world == 1:
            return [value]
        require(dist.is_initialized() and dist.get_world_size() == self.world and dist.get_rank() == self.rank, "DISTRIBUTED_BINDING")
        values = [None] * self.world
        dist.all_gather_object(values, value)
        return values

    def save(self, directory, tag, optimizer, scheduler, progress):
        require(not self.active and re.fullmatch(r"[a-zA-Z0-9_-]+", tag), "CHECKPOINT_PHASE")
        target = Path(directory) / tag
        error = None
        if self.rank == 0:
            try:
                target.mkdir(parents=True, exist_ok=False)
            except Exception:
                error = "CHECKPOINT_EXISTS_OR_CREATE_FAILED"
        require(not any(self._collect(error)), "CHECKPOINT_CREATE_FAILED")
        local = {"rank": self.rank, "step": progress["step"]}
        try:
            payload = {
                "format": FORMAT, "binding": self.binding, "rank": self.rank,
                "student": cpu_copy(self.params), "teacher": cpu_copy(self.reference),
                "optimizer": cpu_copy(optimizer.state_dict()), "scheduler": cpu_copy(scheduler.state_dict()),
                "rng": {"python": random.getstate(), "cpu": torch.get_rng_state(),
                        "cuda": torch.cuda.get_rng_state().cpu() if next(iter(self.params.values())).is_cuda else None},
                "progress": progress, "counts": self.counts,
            }
            path = target / f"rank-{self.rank:05d}.pt"
            with path.open("xb") as f:
                torch.save(payload, f)
                f.flush()
                os.fsync(f.fileno())
            local.update(file=path.name, sha256=sha(path))
        except Exception:
            local["error"] = "CHECKPOINT_RANK_WRITE_FAILED"
        ranks = self._collect(local)
        require(all("error" not in x for x in ranks), "CHECKPOINT_INCOMPLETE")
        require([x["rank"] for x in ranks] == list(range(self.world)) and
                len({x["step"] for x in ranks}) == 1, "CHECKPOINT_RANKS")
        manifest = {"format": FORMAT, "binding": self.binding, "world": self.world,
                    "step": progress["step"], "ranks": ranks}
        error = None
        if self.rank == 0:
            try:
                exclusive_json(target / "complete.json", manifest)
            except Exception:
                error = "CHECKPOINT_MANIFEST_WRITE_FAILED"
        require(not any(self._collect(error)), "CHECKPOINT_INCOMPLETE")
        return {"directory": str(target), "manifestSha256": sha(target / "complete.json"), "step": progress["step"]}

    def restore(self, directory, expected_sha256, optimizer, scheduler):
        require(not self.active, "CHECKPOINT_PHASE")
        target = Path(directory)
        require(sha(target / "complete.json") == expected_sha256, "CHECKPOINT_MANIFEST_CHANGED")
        manifest = json.loads((target / "complete.json").read_bytes())
        require(manifest["format"] == FORMAT and manifest["binding"] == self.binding and
                manifest["world"] == self.world and len(manifest["ranks"]) == self.world, "CHECKPOINT_BINDING")
        for rank, entry in enumerate(manifest["ranks"]):
            require(entry["rank"] == rank and entry["file"] == f"rank-{rank:05d}.pt" and
                    entry["step"] == manifest["step"] and sha(target / entry["file"]) == entry["sha256"], "CHECKPOINT_RANK_CHANGED")
        state = torch.load(target / manifest["ranks"][self.rank]["file"], map_location="cpu", weights_only=True)
        require(state["format"] == FORMAT and state["binding"] == self.binding and state["rank"] == self.rank and
                state["progress"]["step"] == manifest["step"], "CHECKPOINT_STATE")
        cuda = state["rng"]["cuda"]
        require((cuda is not None) == next(iter(self.params.values())).is_cuda, "CHECKPOINT_DEVICE")
        for kind in ("student", "teacher"):
            require(set(state[kind]) == set(self.params), "CHECKPOINT_TENSORS")
            for name, tensor in state[kind].items():
                require(tensor.dtype == torch.float32 and tensor.shape == self.params[name].shape and
                        bool(torch.isfinite(tensor).all()), "CHECKPOINT_TENSOR")
        with torch.no_grad():
            for name, param in self.params.items():
                param.copy_(state["student"][name])
                self.reference[name] = state["teacher"][name].to(param.device).clone()
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        random.setstate(state["rng"]["python"])
        torch.set_rng_state(state["rng"]["cpu"])
        if cuda is not None:
            torch.cuda.set_rng_state(cuda)
        self.counts = state["counts"]
        return state["progress"]
