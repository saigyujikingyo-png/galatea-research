"""CPU-only actual-patch integration, mathematical and cold-resume oracles.

No Triton/NVFP4 or real tokenizer/model is loaded. Selected unmodified engine
AST nodes and the entire patched trainer execute against a tiny synthetic LM.
"""
import argparse
import ast
from contextlib import ExitStack, contextmanager, redirect_stdout
import copy
import importlib.util
import io
import itertools
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import socket
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from safetensors.torch import save_file

import kl_checkpoint as K

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
COMMIT = "78b1bdedcbd1919f66108c6824e0b7be3b391b0c"
PREFIX = "docs/evidence/exp27-nightchain-draft-20261110/deps/trainer/"
ENGINE_NODES = {"_LoRAMixin", "lora_parameters", "save_lora", "embed_inputs", "forward_hidden", "lm_loss_sum"}


@contextmanager
def installed_modules(values):
    # Restore only these two import slots, never remove Torch's lazy imports.
    sentinel = object()
    previous = {name: sys.modules.get(name, sentinel) for name in values}
    sys.modules.update(values)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is sentinel:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value


def python_child(arguments):
    env = os.environ.copy()
    exe = sys.executable
    if os.name == "nt":
        exe = sys._base_executable
        env["__PYVENV_LAUNCHER__"] = sys.executable
    return [exe, "-B", str(__file__), *arguments], env


def extract(root):
    original, fixed = root / "original", root / "fixed"
    original.mkdir()
    fixed.mkdir()
    for name, digest in K.UPSTREAM.items():
        supplied = os.environ.get("NATIVE_NIGHT_UPSTREAM_ROOT")
        upstream = Path(supplied) if supplied else HERE / "upstream"
        raw = (upstream / name).read_bytes()
        (original / name).write_bytes(raw)
        assert K.sha(original / name) == digest
        (fixed / name).write_bytes(raw)
    command = ["git", "-c", "gc.auto=0", "-c", "maintenance.auto=false", "-c", "core.hooksPath=NUL", "apply"]
    # Directory is outside a repository. Explicit --unsafe-paths is NOT used.
    for extra in (["--check"], []):
        subprocess.run(command + extra + [str(HERE / "trainer-night-kl.patch")], cwd=fixed, check=True,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return original, fixed


def engine_from(path):
    tree = ast.parse((path / "nvfp4_qlora.py").read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in ENGINE_NODES]
    assert {n.name for n in nodes} == ENGINE_NODES
    engine = types.ModuleType("nvfp4_qlora")
    engine.__file__ = str(path / "nvfp4_qlora.py")
    engine.__dict__.update(torch=torch, nn=nn, F=F, math=math, os=os, json=json, save_file=save_file)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), engine.__file__, "exec"), engine.__dict__)
    return engine


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Tokenizer:
    """Finite synthetic vocabulary; real tools_encode still owns masks/template slicing."""
    pad_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        result = "".join(m["role"] + ":" + m["content"] + ("<|im_end|>\n" if m["role"] == "assistant" else "\n")
                         for m in messages)
        if kwargs.get("add_generation_prompt"):
            result += "assistant:"
        return result

    def __call__(self, text, **kwargs):
        return {"input_ids": [1 + ord(c) % 16 for c in text]}


def tiny(engine, dropout=.2):
    class Block(engine._LoRAMixin, nn.Module):
        def __init__(self):
            super().__init__()
            self.in_features = self.out_features = 5
            self.register_buffer("weight", torch.randn(5, 5) * .1)
            self._init_lora(2, 4, dropout, "cpu")
            with torch.no_grad():
                self.lora_B.fill_(.17)  # Nonzero starting self: not base-only teacher.

        def forward(self, x):
            return torch.tanh(self._lora(x, x + F.linear(x, self.weight)))

    model = nn.Module()
    model.language_model = nn.Module()
    model.language_model.model = nn.Module()
    model.language_model.model.embeddings = nn.Embedding(17, 5)
    model.language_model.model.layers = nn.ModuleList([Block(), Block()])
    model.language_model.model.norm_f = nn.Identity()
    model.language_model.lm_head = nn.Linear(5, 17, bias=False)
    for name, param in model.named_parameters():
        param.requires_grad_("lora_" in name)
    return model


def arguments(root):
    return argparse.Namespace(model_dir=str(root / "base"), train_data=str(root / "train.jsonl"),
                              eval_data=str(root / "eval.jsonl"), init_adapter=str(root / "initial"),
                              seed=13, micro_batch=2, epochs=1., warmup=2, lr=.01, schedule="constant")


def fixture_files(root, engine):
    (root / "base").mkdir()
    (root / "base" / "synthetic.bin").write_bytes(b"CPU fixture, not model weights")
    rows = [{"id": str(i), "messages": [{"role": "user", "content": "u" * (1 + i % 3)},
             {"role": "assistant", "content": "a" * (1 + i % 2)}]} for i in range(8)]
    for name in ("train.jsonl", "eval.jsonl"):
        (root / name).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    torch.manual_seed(13)
    engine.save_lora(tiny(engine), str(root / "initial"), 2, 4, "synthetic/base")
    recipe = {"version": 1, "kl": {"direction": "PRE_SLEEP_TO_CANDIDATE", "referenceModelVersion": "a" * 64,
                                   "temperature": 1.7, "beta": .4},
              "baseFiles": {p.name: K.sha(p) for p in (root / "base").iterdir()},
              "initialAdapter": {p.name: K.sha(p) for p in (root / "initial").iterdir()}}
    (root / "recipe.json").write_bytes(K.canonical(recipe))
    return recipe


def pair(root, path, rank=0, world=1):
    engine = engine_from(path)
    torch.manual_seed(13)
    model = tiny(engine)
    args = arguments(root)
    recipe = K.prepare_recipe(root / "recipe.json", args)
    # Exercise the original adapter import (saved BF16, FP32 masters).
    engine.load_model = engine.generate = lambda *a, **kw: None
    with installed_modules({"nvfp4_qlora": engine, "tools_encode": load_module("tools_encode", path / "tools_encode.py")}):
        trainer = load_module("fixture_trainer", path / "train_chat_qlora_sleep.py")
    trainer.init_from_adapter(model, args.init_adapter, 2, 4, lambda *a: None)
    night = K.NightTraining(model, engine, recipe, args, rank, world)
    opt = torch.optim.AdamW(list(night.params.values()), lr=.01, betas=(.9, .99), weight_decay=0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1., (s + 1) / 2))
    return night, opt, scheduler


def one_step(night, opt, scheduler):
    # Data choice consumes Python RNG; dropout consumes torch RNG.
    index = random.randrange(3)
    ids = torch.tensor([[1, 2 + index, 5, 8], [2, 3, 4, 0]])
    labels = ids.clone()
    labels[:, 0] = -100
    labels[1, -1] = -100
    night.model.train()
    loss, n, report = night.loss(ids, labels)
    (loss / n).backward()
    if night.world > 1:
        for param in night.params.values():
            torch.distributed.all_reduce(param.grad)
            param.grad.div_(night.world)
    torch.nn.utils.clip_grad_norm_(list(night.params.values()), 1.)
    opt.step()
    scheduler.step()
    opt.zero_grad(set_to_none=True)
    night.record_step([4, 3], n)
    return {"index": index, "loss": loss.item(), "n": n, "components": report}


def state_result(night, opt, scheduler, report):
    return dict(student=K.cpu_copy(night.params), teacher=K.cpu_copy(night.reference),
                optimizer=K.cpu_copy(opt.state_dict()), scheduler=scheduler.state_dict(), counts=night.counts,
                report=report, nextPython=random.random(), nextTorch=torch.rand(3))


def run_main(root, path, output, options=(), stop_after=None):
    engine = engine_from(path)
    captured = []
    def loader(*args, **kwargs):
        m = tiny(engine, kwargs["lora_dropout"])
        captured.append(m)
        return m, types.SimpleNamespace(tokenizer=Tokenizer())
    engine.load_model = loader
    engine.generate = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("generation disabled"))
    with installed_modules({"nvfp4_qlora": engine, "tools_encode": load_module("tools_encode", path / "tools_encode.py")}):
        trainer = load_module("actual_trainer", path / "train_chat_qlora_sleep.py")
        argv = ["trainer", "--model-dir", str(root / "base"), "--train-data", str(root / "train.jsonl"),
                "--eval-data", str(root / "eval.jsonl"), "--out-dir", str(output), "--lora-r", "2", "--lora-alpha", "4",
                "--micro-batch", "2", "--epochs", "1", "--warmup", "2", "--seed", "13", "--lr", ".01",
                "--lora-dropout", ".2", "--eval-gen", "0", "--init-adapter", str(root / "initial"), *options]
        real_tensor, real_save = torch.tensor, K.NightTraining.save
        def cpu_tensor(*a, **kw):
            if kw.get("device") == "cuda":
                kw["device"] = "cpu"
            return real_tensor(*a, **kw)
        def save_then_stop(*a, **kw):
            result = real_save(*a, **kw)
            if stop_after is not None and result["step"] == stop_after:
                raise InterruptedError("fixture power cut after complete checkpoint")
            return result
        with ExitStack() as stack:
            clock = itertools.count()
            stack.enter_context(patch.object(trainer.time, "time", lambda: next(clock) / 1000))
            stack.enter_context(patch.object(sys, "argv", argv))
            stack.enter_context(patch.dict(os.environ, {"RANK": "0", "WORLD_SIZE": "1", "LOCAL_RANK": "0"}))
            for name in ("set_device", "synchronize", "reset_peak_memory_stats"):
                stack.enter_context(patch.object(torch.cuda, name, lambda *a, **kw: None))
            stack.enter_context(patch.object(torch.cuda, "max_memory_allocated", lambda: 0))
            stack.enter_context(patch.object(torch.Tensor, "cuda", lambda self, *a, **kw: self))
            stack.enter_context(patch.object(torch, "tensor", cpu_tensor))
            stack.enter_context(patch.object(K.NightTraining, "save", save_then_stop))
            stack.enter_context(redirect_stdout(io.StringIO()))
            trainer.main()
        return captured[0], json.loads((output / "metrics.json").read_text(encoding="utf-8"))


class PatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.temp = tempfile.TemporaryDirectory(prefix="night-kl-")
        cls.root = Path(cls.temp.name)
        cls.original, cls.fixed = extract(cls.root)
        cls.recipe = fixture_files(cls.root, engine_from(cls.fixed))

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def assert_state(self, a, b):
        if isinstance(a, torch.Tensor):
            self.assertTrue(torch.equal(a, b), (a, b))
        elif isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys())
            for k in a:
                self.assert_state(a[k], b[k])
        elif isinstance(a, (list, tuple)):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.assert_state(x, y)
        else:
            self.assertEqual(a, b)

    def test_01_default_original_main_unchanged(self):
        old, before = run_main(self.root, self.original, self.root / "old-default")
        new, after = run_main(self.root, self.fixed, self.root / "new-default")
        self.assert_state(old.state_dict(), new.state_dict())
        before["args"].pop("out_dir")
        after["args"].pop("out_dir")
        self.assertEqual(before["args"], after["args"])
        self.assertEqual(before.keys(), after.keys())
        for a, b in zip(before["history"], after["history"]):
            self.assertEqual(a.keys(), b.keys())
            for key in ("step", "loss", "lr", "grad_norm", "peak_gb"):
                self.assertEqual(a[key], b[key])
        self.assertEqual((self.root / "old-default/adapter_model.safetensors").read_bytes(),
                         (self.root / "new-default/adapter_model.safetensors").read_bytes())

    def test_02_forward_kl_independent_value_and_gradient(self):
        student = torch.tensor([[.6, -.2], [1., -.5]], dtype=torch.float64, requires_grad=True)
        teacher = torch.tensor([[1., -1.], [0., .7]], dtype=torch.float64, requires_grad=True)
        t, beta = 2.3, .4
        loss = K.forward_kl_sum(student, teacher, t, beta)
        expected, grad = 0., []
        for s, r in zip(student.detach().tolist(), teacher.detach().tolist()):
            p0 = 1 / (1 + math.exp((r[1] - r[0]) / t))
            q0 = 1 / (1 + math.exp((s[1] - s[0]) / t))
            expected += beta * t * t * (p0 * math.log(p0 / q0) + (1-p0) * math.log((1-p0)/(1-q0)))
            grad.append([beta * t * (q0-p0), beta * t * (p0-q0)])
        loss.backward()
        self.assertAlmostEqual(loss.item(), expected, places=14)
        torch.testing.assert_close(student.grad, torch.tensor(grad, dtype=torch.float64), atol=1e-14, rtol=0)
        self.assertIsNone(teacher.grad)

    def test_03_fixed_nonzero_teacher_mask_checkpoint_and_exception(self):
        night, opt, scheduler = pair(self.root, self.fixed)
        reference = K.cpu_copy(night.reference)
        ids, labels = torch.tensor([[1, 2, 3, 4]]), torch.tensor([[-100, 2, -100, 4]])
        night.model.train()
        with night.teacher():
            hidden = night.engine.forward_hidden(night.model, night.engine.embed_inputs(night.model, ids), False)
            teacher_before = night.model.language_model.lm_head(hidden).clone()
        with torch.no_grad():
            for name, p in night.params.items():
                if name.endswith("lora_B"):
                    p.zero_()
        night.model.eval()
        base_hidden = night.engine.forward_hidden(night.model, night.engine.embed_inputs(night.model, ids), False)
        self.assertFalse(torch.equal(teacher_before, night.model.language_model.lm_head(base_hidden)))
        loss, n, report = night.loss(ids, labels)
        self.assertEqual(n, 2)
        self.assertEqual(report["klPositions"], 2)
        loss.backward()  # original checkpoint recomputation after teacher context
        self.assertTrue(all(p.grad is not None for p in night.params.values()))
        opt.step()
        with night.teacher():
            h = night.engine.forward_hidden(night.model, night.engine.embed_inputs(night.model, ids), False)
            self.assertTrue(torch.equal(teacher_before, night.model.language_model.lm_head(h)))
        self.assert_state(reference, night.reference)
        modes = [m.training for m in night.model.modules()]
        with self.assertRaisesRegex(RuntimeError, "fixture"):
            with night.teacher():
                raise RuntimeError("fixture")
        self.assertEqual(modes, [m.training for m in night.model.modules()])
        self.assertTrue(all(not hasattr(m, "_night_reference") for m in night.modules.values()))
        with self.assertRaisesRegex(ValueError, "NO_TARGET"):
            night.loss(ids, torch.full_like(labels, -100))

    def test_04_cold_checkpoint_exact_next_step(self):
        night, opt, scheduler = pair(self.root, self.fixed)
        random.seed(29)
        one_step(night, opt, scheduler)
        saved = night.save(self.root / "checkpoint", "one", opt, scheduler,
                           {"step": 1, "epoch": 0, "nextOffset": 2, "history": []})
        expected = state_result(night, opt, scheduler, one_step(night, opt, scheduler))
        output = self.root / "cold.pt"
        argv, env = python_child(["--cold", str(self.root), saved["directory"], saved["manifestSha256"], str(output)])
        child = subprocess.run(argv, capture_output=True, timeout=45, env=env)
        self.assertEqual(child.returncode, 0, child.stderr.decode(errors="replace"))
        actual = torch.load(output, weights_only=True)
        self.assertNotEqual(actual.pop("pid"), os.getpid())
        self.assert_state(expected, actual)
        with self.assertRaisesRegex(ValueError, "CHECKPOINT_CREATE"):
            night.save(self.root / "checkpoint", "one", opt, scheduler, {"step": 2})

    def test_05_actual_main_resume_cursor_scheduler_and_exposure(self):
        common = ["--teacher-kl-recipe", str(self.root / "recipe.json"), "--save-at-rows", "4"]
        full, metrics = run_main(self.root, self.fixed, self.root / "whole", common +
                                ["--full-checkpoint-dir", str(self.root / "whole-checkpoints")])
        with self.assertRaises(InterruptedError):
            run_main(self.root, self.fixed, self.root / "interrupted", common +
                     ["--full-checkpoint-dir", str(self.root / "interrupted-checkpoints")], stop_after=2)
        ck = self.root / "interrupted-checkpoints/at-4"
        resumed, result = run_main(self.root, self.fixed, self.root / "resumed", common +
                                  ["--full-checkpoint-dir", str(self.root / "resumed-checkpoints"),
                                   "--resume-full-checkpoint", str(ck), "--resume-checkpoint-sha256", K.sha(ck / "complete.json")])
        self.assert_state(full.state_dict(), resumed.state_dict())
        self.assertEqual(result["train"]["steps"], 4)
        self.assertEqual(metrics["night"]["runUpdates"], 4)
        self.assertEqual(result["night"]["runUpdates"], 2)
        self.assertEqual(metrics["night"]["rankLocalExposure"], result["night"]["rankLocalExposure"])
        self.assertEqual(result["night"]["rankLocalExposure"]["rows"], 8)
        for a, b in zip(metrics["history"], result["history"]):
            for key in ("loss", "lr", "grad_norm", "rankLocalTeacherKL"):
                self.assertEqual(a[key], b[key])

    def test_06_reject_changed_recipe_checkpoint_and_nonfinite(self):
        night, opt, scheduler = pair(self.root, self.fixed)
        saved = night.save(self.root / "reject", "one", opt, scheduler, {"step": 0})
        changed, other_opt, other_sched = pair(self.root, self.fixed)
        changed.binding = copy.deepcopy(changed.binding)
        changed.binding["world"] = 2
        with self.assertRaisesRegex(ValueError, "CHECKPOINT_BINDING"):
            changed.restore(saved["directory"], saved["manifestSha256"], other_opt, other_sched)
        rank_file = Path(saved["directory"]) / "rank-00000.pt"
        with rank_file.open("ab") as f:
            f.write(b"changed")
        with self.assertRaisesRegex(ValueError, "CHECKPOINT_RANK_CHANGED"):
            night.restore(saved["directory"], saved["manifestSha256"], opt, scheduler)
        with self.assertRaisesRegex(ValueError, "KL_NONFINITE"):
            K.forward_kl_sum(torch.tensor([[float("nan"), 1.]]), torch.ones(1, 2), 1, 1)
        bad = copy.deepcopy(self.recipe)
        bad["kl"]["direction"] = "CANDIDATE_TO_PRE_SLEEP"
        path = self.root / "bad-recipe.json"
        path.write_bytes(K.canonical(bad))
        with self.assertRaisesRegex(ValueError, "KL_DIRECTION"):
            K.prepare_recipe(path, arguments(self.root))

    @unittest.skipUnless(torch.distributed.is_available() and torch.distributed.is_gloo_available(), "CPU Gloo unavailable")
    def test_07_two_rank_rng_and_full_checkpoint(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        children = []
        try:
            for rank in range(2):
                argv, env = python_child(["--rank", str(self.root), str(rank), str(port)])
                child = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
                children.append(child)
            for child in children:
                out, err = child.communicate(timeout=60)
                self.assertEqual(child.returncode, 0, (out + err).decode(errors="replace"))
            results = [json.loads((self.root / f"rank-{r}-result.json").read_text()) for r in range(2)]
            self.assertEqual([x["rank"] for x in results], [0, 1])
            self.assertNotEqual(results[0]["rngHash"], results[1]["rngHash"])
            self.assertTrue(all(x["exact"] for x in results))
            self.assertEqual([x["pid"] for x in results], [c.pid for c in children])
        finally:
            for child in children:
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait(timeout=5)

    def test_08_explicit_adapter_rank_binding_and_incomplete_checkpoint(self):
        args = arguments(self.root)
        args.init_adapter = ""
        with self.assertRaisesRegex(ValueError, "INITIAL_ADAPTER_REQUIRED"):
            K.prepare_recipe(self.root / "recipe.json", args)
        with patch.object(K.NightTraining, "_collect", lambda self, digest: [digest, "different"]):
            with self.assertRaisesRegex(ValueError, "RANK_BINDING_MISMATCH"):
                pair(self.root, self.fixed)
        night, opt, scheduler = pair(self.root, self.fixed)
        with patch.object(torch, "save", side_effect=OSError("fixture disk failure")):
            with self.assertRaisesRegex(ValueError, "CHECKPOINT_INCOMPLETE"):
                night.save(self.root / "partial", "broken", opt, scheduler, {"step": 0})
        self.assertFalse((self.root / "partial/broken/complete.json").exists())
        self.assertTrue((self.root / "partial/broken/rank-00000.pt").exists())

    def test_09_chunked_vocabulary_graph_matches_dense_math_and_gradients(self):
        night, _, _ = pair(self.root, self.fixed)
        # Nonzero fixed teacher and a different candidate; dropout disabled for an
        # independent dense reference. Three chunks: 64, 64, 17 random target slots.
        with torch.no_grad():
            for param in night.params.values():
                param.add_(.07)
        for module in night.model.modules():
            if isinstance(module, nn.Dropout):
                module.p = 0
        night.model.train()
        generator = torch.Generator().manual_seed(771)
        ids = torch.randint(1, 17, (3, 57), generator=generator)
        selected = torch.zeros(168, dtype=torch.bool)
        selected[torch.randperm(168, generator=generator)[:145]] = True
        selected = selected.reshape(3, 56)
        labels = torch.full_like(ids, -100)
        labels[:, 1:] = torch.where(selected, ids[:, 1:], -100)
        targets = labels[:, 1:][selected]
        def dense_logits():
            h = night.engine.forward_hidden(night.model, night.engine.embed_inputs(night.model, ids), False)
            return night.model.language_model.lm_head(h[:, :-1][selected]).float()
        with night.teacher():
            teacher = dense_logits()
        candidate = dense_logits()
        t, beta = night.kl["temperature"], night.kl["beta"]
        p = torch.softmax(teacher / t, -1)
        dense_ce = F.cross_entropy(candidate, targets, reduction="sum")
        dense_kl = beta * t*t * (p * (p.log() - F.log_softmax(candidate / t, -1))).sum()
        dense = dense_ce + dense_kl
        (dense / 145).backward()
        expected_grads = {name: param.grad.clone() for name, param in night.params.items()}
        night.model.zero_grad(set_to_none=True)
        rows, saved_shapes = [], []
        handle = night.model.language_model.lm_head.register_forward_pre_hook(
            lambda module, args: rows.append(args[0].shape[0]))
        def packed(tensor):
            saved_shapes.append(tuple(tensor.shape))
            return tensor
        try:
            with torch.autograd.graph.saved_tensors_hooks(packed, lambda tensor: tensor):
                loss, count, metrics = night.loss(ids, labels)
            self.assertEqual(count, 145)
            self.assertEqual(rows, [64, 64, 64, 64, 17, 17])
            # Checkpoint must remove vocabulary-sized saved graphs, not just split
            # the forward into a loop retaining every block for backward.
            self.assertFalse(any(len(shape) == 2 and shape[-1] == 17 and shape[0] > 1 for shape in saved_shapes), saved_shapes)
            torch.testing.assert_close(loss, dense.detach(), atol=5e-5, rtol=2e-7)
            self.assertAlmostEqual(metrics["ceSum"], dense_ce.item(), delta=5e-5)
            self.assertAlmostEqual(metrics["weightedKlSum"], dense_kl.item(), delta=5e-6)
            (loss / count).backward()
            self.assertTrue(all(n <= 64 for n in rows))
            for name, param in night.params.items():
                torch.testing.assert_close(param.grad, expected_grads[name], atol=2e-7, rtol=2e-6)
        finally:
            handle.remove()


def rank_worker():
    import datetime
    root, rank, port = Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    torch.set_num_threads(1)
    torch.distributed.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank,
                                        world_size=2, timeout=datetime.timedelta(seconds=40))
    try:
        night, opt, scheduler = pair(root, root / "fixed", rank, 2)
        random.seed(31 + rank)
        torch.manual_seed(41 + rank)
        one_step(night, opt, scheduler)
        saved = night.save(root / "distributed", "step1", opt, scheduler,
                           {"step": 1, "epoch": 0, "nextOffset": 2})
        state = torch.load(Path(saved["directory"]) / f"rank-{rank:05d}.pt", weights_only=True)
        rng_hash = __import__("hashlib").sha256(bytes(state["rng"]["cpu"].tolist())).hexdigest()
        expected = state_result(night, opt, scheduler, one_step(night, opt, scheduler))
        resumed, opt2, scheduler2 = pair(root, root / "fixed", rank, 2)
        resumed.restore(saved["directory"], saved["manifestSha256"], opt2, scheduler2)
        actual = state_result(resumed, opt2, scheduler2, one_step(resumed, opt2, scheduler2))
        PatchTests().assert_state(expected, actual)
        (root / f"rank-{rank}-result.json").write_bytes(K.canonical({
            "rank": rank, "pid": os.getpid(), "rngHash": rng_hash, "exact": True}))
    finally:
        torch.distributed.destroy_process_group()


def cold_worker():
    root, directory, digest, output = sys.argv[2:]
    torch.set_num_threads(1)
    night, opt, scheduler = pair(Path(root), Path(root) / "fixed")
    restored = night.restore(directory, digest, opt, scheduler)
    assert restored["step"] == 1 and restored["nextOffset"] == 2
    result = state_result(night, opt, scheduler, one_step(night, opt, scheduler))
    result["pid"] = os.getpid()
    torch.save(result, output)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--cold":
        cold_worker()
    elif len(sys.argv) > 1 and sys.argv[1] == "--rank":
        rank_worker()
    else:
        unittest.main(verbosity=2)
