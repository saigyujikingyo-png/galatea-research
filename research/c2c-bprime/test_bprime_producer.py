"""Synthetic CPU checks using the pinned alpha Transformers and the real upstream collator."""
import json
import os
import subprocess
import sys
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import bprime_run
from prefix_model import (ARM, CONDITIONS, PREFIX_SLOTS, PrefixBridge, generate, ids_sha,
                          insertion_point, parameter_budget, tensor_sha, training_inputs)
from prefix_training import fit, load_fit


def synthetic_tokenizer():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    words = ("[PAD] [UNK] [EOS] user assistant : . A B C D red blue green yellow color longer "
             "Question Choices The correct answer is Choose only letter which mark number").split()
    inner = Tokenizer(WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    inner.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=inner, pad_token="[PAD]", unk_token="[UNK]", eos_token="[EOS]")
    tok.chat_template = ("{% for m in messages %}{{m.role}} : {{m.content}} "
                         "{% if m.role == 'assistant' %}[EOS] {% endif %}{% endfor %}"
                         "{% if add_generation_prompt %}assistant : {% endif %}")
    return tok


def model(tokenizer, depth):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg = Qwen3Config(vocab_size=len(tokenizer), hidden_size=16, num_hidden_layers=depth, num_attention_heads=2,
                      num_key_value_heads=1, head_dim=8, intermediate_size=24, max_position_embeddings=1200,
                      pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id, bos_token_id=None)
    return Qwen3ForCausalLM(cfg).to(torch.bfloat16).eval().requires_grad_(False)


class Chats:
    def __init__(self, rows):
        self.dataset = rows

    def _build_chat_messages(self, source):
        from rosetta.train.dataset_adapters import MMLUChatDataset
        return MMLUChatDataset._build_chat_messages(self, source)

    def __getitem__(self, idx):
        return self._build_chat_messages(self.dataset[idx])

    def __len__(self):
        return len(self.dataset)


class ProducerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        default = Path(__file__).resolve().parents[2]
        bprime_run.configure_operator(os.environ.get("C2C_BPRIME_OPERATOR", default))
        from provenance import verify_upstream
        verify_upstream(os.environ["C2C_BPRIME_UPSTREAM"])
        torch.manual_seed(1129)
        torch.set_num_threads(1)
        cls.tok = synthetic_tokenizer()
        cls.rx = model(cls.tok, 2)
        cls.tx = model(cls.tok, 36)

    def chats(self, questions):
        return Chats([{"question": q, "choices": ["red", "green", "blue", "yellow"], "answer": n % 4}
                      for n, q in enumerate(questions)])

    def data(self, chats):
        from rosetta.train.dataset_adapters import ChatDataset, RosettaDataCollator
        return ChatDataset(chats, self.tok), RosettaDataCollator(self.tok, self.tok, max_length=1024)

    def test_official_parameter_budget_and_initialization(self):
        from bridge import ProxyBridge, Recipe
        original = ProxyBridge((9, 14, 19), 42, Recipe.from_name("B1"), receiver=1024, sender=2560)
        b = PrefixBridge(42, 1024, 2560)
        self.assertEqual(sum(v.numel() for v in original.parameters()), 5505027)
        self.assertEqual(sum(v.numel() for v in b.parameters()), 5521409)
        self.assertEqual(b.budget, parameter_budget(1024, 2560))
        self.assertEqual(b.bridge.alpha.item(), 0)
        self.assertGreater(torch.count_nonzero(b.bridge.o.weight).item(), 0)

    def test_signed_tokenizer_and_no_false_content_boundary(self):
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(os.environ["C2C_BPRIME_RX_TOKENIZER"], local_files_only=True)
        content = "Question: example. Literal <|im_start|>user\n inside the question"
        def render(messages):
            return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        user = [{"role": "user", "content": content}]
        ids = tok(render(user), add_special_tokens=False)["input_ids"]
        self.assertEqual(ids[:3], [151644, 872, 198])
        self.assertEqual(insertion_point(tok, content, ids), 3)
        history = [{"role": "user", "content": "past"}, {"role": "assistant", "content": "reply"}, *user]
        with self.assertRaisesRegex(ValueError, "physical prompt"):
            insertion_point(tok, content, tok(render(history), add_special_tokens=False)["input_ids"])
        with self.assertRaisesRegex(ValueError, "physical prompt"):
            insertion_point(tok, content, ids[:-1])

    def test_normal_cli_stops_on_original_a1_decision_before_model_or_data_access(self):
        import hashlib
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            decision = root / "selection.json"
            decision.write_text(json.dumps({"schema": "galatea.c2c.a1.selection.v2", "status": "assessed",
                                            "permit_B": False, "selected_seed": 42}), encoding="utf-8")
            missing = str(root / "unissued")
            cmd = [sys.executable, "-B", str(Path(bprime_run.__file__)), "fit", "--operator",
                   os.environ["C2C_BPRIME_OPERATOR"], "--upstream", os.environ["C2C_BPRIME_UPSTREAM"],
                   "--receiver", missing, "--sender", missing, "--a0", missing, "--a0-sha256", "0"*64,
                   "--alpha-sha256", "0"*64, "--a0-evaluations", missing, missing, "--decision", str(decision),
                   hashlib.sha256(decision.read_bytes()).hexdigest(), "--seed", "42", "--parquet", missing,
                   "--a1-fit", missing, "--a1-fit-sha256", "0"*64, "--out", str(root / "attempt")]
            run = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("original A1 selection has not opened B", run.stderr)
            self.assertFalse((root / "attempt").exists())

    def test_original_collator_mixed_padding_targets_and_truncated_tail(self):
        from b_run import training_batch
        chats = self.chats(["color", "longer " * 6])
        ds, collator = self.data(chats)
        batch, positions, ids = training_batch(ds, chats, collator, [0, 1], self.tok)
        self.assertFalse(batch["attention_mask"][0].bool().all())
        at = [insertion_point(self.tok, chats[j][0]["content"], row) for j, row in enumerate(ids)]
        pref = [torch.rand(PREFIX_SLOTS, 16, dtype=torch.bfloat16) for _ in ids]
        phys, places = training_inputs(self.rx, batch, positions, at, pref)
        for j, seam in enumerate(places):
            keep = list(range(seam)) + list(range(seam+16, phys["labels"].shape[1]))
            torch.testing.assert_close(phys["labels"][j, keep], batch["labels"][j])
            torch.testing.assert_close(phys["attention_mask"][j, keep], batch["attention_mask"][j])
            expected = batch["position_ids"][j].clone()
            expected[seam:] += batch["attention_mask"][j, seam:].long() * 16
            torch.testing.assert_close(phys["position_ids"][j, keep], expected)
            self.assertTrue((phys["labels"][j, seam:seam+16] == -100).all())
            self.assertEqual(phys["position_ids"][j, seam:seam+16].tolist(), list(range(at[j], at[j]+16)))
            self.assertEqual(phys["labels"][j, phys["attention_mask"][j].bool()][-1].item(), self.tok.eos_token_id)
        # Place the old 1024-token cut inside the original target, retaining its same final supervised token.
        for n in range(970, 1025):
            tail = self.chats(["longer " * n])
            ds, collator = self.data(tail)
            item = ds[0]
            ins = sum(label == -100 for label in item["labels"])
            if ins < 1024 < len(item["input_ids"]):
                break
        else:
            self.fail("no synthetic sequence straddled the original cap")
        batch, positions, ids = training_batch(ds, tail, collator, [0], self.tok)
        at = [insertion_point(self.tok, tail[0][0]["content"], ids[0])]
        phys, places = training_inputs(self.rx, batch, positions, at, pref[:1])
        self.assertEqual(tuple(phys["labels"].shape), (1, 1040))
        self.assertEqual(batch["labels"][0, -1].item(), phys["labels"][0, -1].item())
        self.assertNotEqual(phys["labels"][0, -1].item(), -100)
        self.assertEqual(batch["labels"][batch["labels"] != -100].tolist(),
                         phys["labels"][phys["labels"] != -100].tolist())

    def test_generation_prefill_once_and_native_greedy_history(self):
        from b_run import prompt_ids
        from inputs import b_packet
        chats = self.chats(["color"])
        user = chats[0][0]["content"]
        ids = prompt_ids(self.tok, chats[0])
        inp = {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}
        b = PrefixBridge(42, 16, 16)
        with torch.no_grad():
            b.bridge.alpha.fill_(.5)
        own = b_packet(self.tx, inp["input_ids"][0])
        other = b_packet(self.tx, torch.tensor(ids[::-1]))
        prior = self.rx.generation_config.eos_token_id
        self.rx.generation_config.eos_token_id = None
        try:
            for cond, packet in zip(CONDITIONS, (None, own, other, None), strict=True):
                bars = []
                def logits(_module, _args, result):
                    bars.append(result.logits[0, -1].detach().clone())
                hook = self.rx.register_forward_hook(logits)
                try:
                    _, proof, layout = generate(self.rx, self.tok, inp, user, b, cond, packet)
                finally:
                    hook.remove()
                actual = proof["generated_token_ids"]
                self.assertEqual(64, len(actual))
                n = len(ids) + (0 if cond == "base" else 16)
                self.assertEqual(layout["cache_positions"], list(range(n)))
                self.assertEqual(layout["decode_input_ids"], actual[:-1])
                self.assertEqual(layout["decode_cache_positions"], list(range(n, n+63)))
                self.assertEqual(layout["consumed_prefixes"], int(cond != "base"))
                self.assertEqual(layout["decoder_input_ids_sha256"], ids_sha(ids))
                if cond in ("matched", "swapped"):
                    self.assertGreater(layout["prefix_nonzero"], 0)
                    self.assertEqual(layout["prefix_bf16_sha256"], tensor_sha(b(packet)))
                if cond == "neutral":
                    self.assertEqual(layout["prefix_bf16_sha256"], tensor_sha(torch.zeros(16, 16, dtype=torch.bfloat16)))
                if cond == "base":
                    observed = list(bars)
                    bars.clear()
                    hook = self.rx.register_forward_hook(logits)
                    try:
                        naked = self.rx.generate(**inp, do_sample=False, max_new_tokens=64)
                    finally:
                        hook.remove()
                    self.assertEqual(naked[0, len(ids):].tolist(), actual)
                    self.assertEqual(len(observed), len(bars))
                    self.assertTrue(all(torch.equal(a, b) for a, b in zip(observed, bars, strict=True)))
            with self.assertRaisesRegex(ValueError, "sender"):
                generate(self.rx, self.tok, inp, user, b, "swapped", None)
        finally:
            self.rx.generation_config.eos_token_id = prior

    def test_actual_fit_short_macro_reopen_and_four_condition_evaluate(self):
        from ab_inputs import evaluator_config, make_panel
        from execution import write_json
        from inputs import digest
        from script.evaluation.unified_evaluator import UnifiedEvaluator
        # Models and messages are synthetic. The HF training, collator, evaluator, generation and optimizer are real.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            tr, ev = root / "fit", root / "eval"
            tr.mkdir()
            ev.mkdir()
            data_file = root / "fixture"
            data_file.write_bytes(b"synthetic training source")
            chats = self.chats(["color", "color longer"] * 65)
            ds, collator = self.data(chats)
            train, held = list(range(129)), [129]
            split = {"a1_fit_receipt_sha256": "fixture-fit-receipt", "a1_fit_sha256": "fixture-fit",
                     "a1_split_file_sha256": "fixture-split", "a1_selected_seed": 42,
                     "filtered_to_parquet_sha256": ids_sha(range(130))}
            source = {"split": split}
            a = SimpleNamespace(seed=42, microbatch=32, device="cpu", timing=False, parquet=data_file,
                                a0_sha256="fixture-a0", alpha_sha256="fixture-alpha", selection_sha256="fixture-selected",
                                model_loads={"synthetic": True}, panel=root, plan_sha256="fixture-plan", receiver=root)
            common = {"stage": "Bprime", "arm": "prefix16", "seed": 42, "run_id": "fixture-fit-call",
                      "operator_sha256": bprime_run.OPERATOR_SHA, "sources": bprime_run.sources()}
            models = (self.rx, self.tx, self.tok, self.tok)
            with patch("b_run.load_models", return_value=models), patch("b_run.data_train",
                       return_value=(chats, ds, train, held, collator, source)):
                proof = fit(a, tr, common)
            history = [json.loads(x) for x in (tr / "training.jsonl").read_bytes().splitlines()]
            self.assertEqual([len(row["source_ids"]) for row in history], [128, 1])
            self.assertEqual([len(row["micros_preclip_grad_norm"]) for row in history], [4, 1])
            self.assertEqual(sorted(history[0]["source_ids"] + history[1]["source_ids"]), train)
            self.assertGreater(history[0]["parameter_updates"]["bridge.alpha"]["grad_norm"], 0)
            for name, update in history[0]["parameter_updates"].items():
                if name != "bridge.alpha":
                    self.assertEqual(update["grad_norm"], 0)
            for update in history[1]["parameter_updates"].values():
                self.assertGreater(update["grad_norm"], 0)
                self.assertGreater(update["changed_bf16"], 0)
            for n, row in enumerate(history):
                b = row["training_budget"]
                self.assertEqual(b["logical_tokens"] + b["virtual_tokens"], b["physical_nonpadding_tokens"])
                self.assertGreater(b["supervised_tokens"], 0)
                self.assertEqual(b["virtual_tokens"], b["examples"] * 16)
                self.assertTrue(all((r["write_nonzero"] > 0) == (n == 1) for r in row["observations"]))
            a.fit, a.fit_sha256 = tr, proof["fit_sha256"]
            with self.assertRaisesRegex(ValueError, "seed"):
                load_fit(tr, proof["fit_sha256"], seed=44, device="cpu", sources=common["sources"],
                         operator_sha=bprime_run.OPERATOR_SHA)
            judge = UnifiedEvaluator(evaluator_config(root, root))
            subject = {"synthetic": [{"question": "color", "choices": ["red", "green", "blue", "yellow"],
                                      "answer": 1, "error_type": "ok"}]}
            panel = make_panel(subject, judge, self.tok, {"synthetic": [1]})
            plan = {"N0": 1, "N_eq": 1, "shifts_sha256": "fixture-map", "revision": "fixture-revision"}
            prior = self.rx.generation_config.eos_token_id
            self.rx.generation_config.eos_token_id = list(range(len(self.tok)))
            try:
                with patch("ab_inputs.open_panel", return_value=(plan, panel)), patch("b_run.load_models", return_value=models):
                    self.assertEqual(bprime_run.evaluate(a, ev, dict(common, run_id="fixture-eval-call")), 8)
            finally:
                self.rx.generation_config.eos_token_id = prior
            rows = [json.loads(x) for x in (ev / "rows.jsonl").read_bytes().splitlines()]
            terminal = json.loads((ev / "complete.json").read_bytes())
            self.assertEqual(terminal["condition_counts"], dict.fromkeys(CONDITIONS, 2))
            self.assertEqual(terminal["rows_sha256"], digest(ev / "rows.jsonl"))
            by_key = {(r["member"], r["condition"]): r for r in rows}
            for mem in (0, 1):
                matched = by_key[mem, "matched"]
                swapped = by_key[1-mem, "swapped"]
                self.assertEqual(matched["prefix_layout"]["prefix_bf16_sha256"], swapped["prefix_layout"]["prefix_bf16_sha256"])
                self.assertEqual(matched["sender_token_sha256"], swapped["sender_token_sha256"])
            for r in rows:
                self.assertEqual(r["calls_sha256"], digest(ev / "calls.json"))
                self.assertEqual(r["finish"], "eos")
            archive = os.environ.get("C2C_BPRIME_SYNTHETIC_RECEIPT")
            if archive:
                from shutil import copytree
                copytree(root, archive)
                write_json(Path(archive) / "test-scope.json",
                           {"synthetic": True, "device": "cpu", "train_indices": train, "held_indices": held,
                            "N0": 1, "N_eq": 1, "panel": panel})


if __name__ == "__main__":
    unittest.main()
