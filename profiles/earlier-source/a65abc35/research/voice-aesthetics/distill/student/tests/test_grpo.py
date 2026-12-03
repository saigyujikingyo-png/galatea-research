# coding=utf-8
"""CPU tests for grpo_12hz.py on the tiny stand-in model (tests/fakes.py); no model download, no network.

The init checkpoint is a real G6 checkpoint of the tiny model (sft_12hz.py, one epoch).  A teacher-forced
autoregressive sampler stands in for generate(): it draws codec 0 through a plain loop implementation of the
deployment's logits processors and records each token's log-probability, so the vectorised take_logprobs is checked
against an independent implementation on the very tokens it sampled."""
import contextlib
import io
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fakes  # noqa: E402  (also puts the G6 folder on sys.path)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

G6_DS = G6_SFT = GRPO = None
TARGETS = "q,k,v,o,ff1,ff2"
VOCAB, EOS = 3072, 2150


def setUpModule():
    global G6_DS, G6_SFT, GRPO
    G6_DS, G6_SFT = fakes.load_g6()
    GRPO = fakes.load_module("g6_grpo_12hz", fakes.G6_DIR / "grpo_12hz.py", {"dataset": G6_DS})


def make_ckpt(root):
    base = fakes.make_model_dir(root)
    corpus = fakes.write_jsonl(os.path.join(root, "train.jsonl"), fakes.make_lines(fakes.CLEAN_CASES))
    argv = ["--init_model_path", base, "--output_model_path", os.path.join(root, "sft"), "--train_jsonl", corpus,
            "--batch_size", "3", "--lr", "1e-3", "--num_epochs", "1", "--speaker_name", "speaker_test"]
    with contextlib.redirect_stdout(io.StringIO()):
        fakes.run_train(G6_SFT, argv)
    return os.path.join(root, "sft", "checkpoint-epoch-0")


def load_tts(ckpt):
    tts = fakes.FakeQwen3TTSModel.from_pretrained(ckpt, torch_dtype=torch.float32)
    state = {k: v.to(torch.float32) for k, v in load_file(os.path.join(ckpt, "model.safetensors")).items()}
    missing, unexpected = tts.model.load_state_dict(state, strict=False)
    assert not unexpected and all(k.startswith("speaker_encoder.") for k in missing)
    tts.model.config = SimpleNamespace(talker_config=SimpleNamespace(vocab_size=VOCAB, codec_eos_token_id=EOS))
    return tts


def ref_processed_logp(logits, prev, step, cfg, token):
    """Plain loop implementation of transformers' processors for one codec-0 position (reference for the tests)."""
    s = logits.double().clone()
    p = cfg["repetition_penalty"]
    for t in set(prev):
        s[t] = s[t] / p if s[t] > 0 else s[t] * p
    for t in range(cfg["suppress"][0], cfg["suppress"][1]):
        if t != cfg["eos"]:
            s[t] = -math.inf
    if step < cfg["min_new_tokens"]:
        s[cfg["eos"]] = -math.inf
    s = s / cfg["temperature"]
    kth = sorted(s.tolist(), reverse=True)[cfg["top_k"] - 1]
    s = torch.where(s >= kth, s, torch.full_like(s, -math.inf))
    return torch.log_softmax(s, -1), float(torch.log_softmax(s, -1)[token])


class TFSampler:
    """Autoregressive sampling of the tiny model through its teacher-forced forward (O(T^2), fine at this size)."""

    def __init__(self, tts, trainer_ref, max_frames=5):
        self.tts, self.trainer_ref, self.max_frames = tts, trainer_ref, max_frames
        self.cfg = None
        self.records = []

    def _next(self, text, frames):
        tr = self.trainer_ref[0]
        codes = torch.tensor(frames, dtype=torch.long).reshape(-1, 16) if frames else torch.zeros((0, 16), dtype=torch.long)
        items = GRPO.take_items([text], [codes])
        ds = tr.dataset(items)
        batch = ds.collate_fn([ds[0]])
        model = tr.model
        spk = tr.speaker_row.unsqueeze(0)
        sty = tr.style_zero.unsqueeze(0)
        input_ids = batch["input_ids"]
        emb = model.talker.text_projection(model.talker.model.text_embedding(input_ids[:, :, 0])) * batch["text_embedding_mask"]
        cemb = model.talker.model.codec_embedding(input_ids[:, :, 1]) * batch["codec_embedding_mask"]
        cemb[:, 6, :] = spk + sty
        x = emb + cemb
        for i in range(1, 16):
            x = x + model.talker.code_predictor.get_input_embeddings()[i - 1](batch["codec_ids"][:, :, i]) * batch["codec_mask"].unsqueeze(-1)
        out = model.talker(inputs_embeds=x[:, :-1], attention_mask=batch["attention_mask"][:, :-1], output_hidden_states=True)
        lab = batch["codec_0_labels"][0, 1:]
        q = int((lab != -100).nonzero()[-1])            # the end-label slot: the next-token position
        return out.logits[0, q], out.hidden_states[0][-1][0, q]

    def sample(self, texts, seed):
        g = torch.Generator().manual_seed(seed)
        cfg = self.cfg
        out = []
        with torch.no_grad():
            for text in texts:
                frames, c0s, lps = [], [], []
                capped = True
                for step in range(self.max_frames):
                    logits, h = self._next(text, frames)
                    dist, _ = ref_processed_logp(logits, c0s, step, cfg, 0)
                    tok = int(torch.multinomial(dist.exp().float(), 1, generator=g))
                    lps.append(float(dist[tok]))
                    if tok == cfg["eos"]:
                        capped = False
                        break
                    frame = [tok] + [0] * 15
                    for j in range(1, 16):
                        sub, _ = self.tts.model.talker.forward_sub_talker_finetune(torch.tensor([frame]), h.unsqueeze(0))
                        s = sub[0, j - 1].double() / cfg["sub_temperature"]
                        kth = sorted(s.tolist(), reverse=True)[cfg["sub_top_k"] - 1]
                        s = torch.where(s >= kth, s, torch.full_like(s, -math.inf))
                        frame[j] = int(torch.multinomial(torch.softmax(s, -1).float(), 1, generator=g))
                    frames.append(frame)
                    c0s.append(tok)
                codes = torch.tensor(frames, dtype=torch.long).reshape(-1, 16)
                self.records.append({"text": text, "codes": codes, "capped": capped, "c0_logp": lps})
                out.append((codes, capped))
        return out

    def decode(self, codes):
        sr = 24000
        wavs = [0.3 * np.sin(2 * np.pi * 180 * np.arange(max(1, c.shape[0]) * 1920) / sr).astype(np.float32) for c in codes]
        return wavs, sr


class CodeScorer:
    """Reward from the codes alone: the share of codec-0 tokens below 512 (an arbitrary learnable target); no
    guards, no audio."""

    def __init__(self):
        self.info = {"scorer": "codes"}
        self.closed = False

    def score(self, items, ref_stats, tag=None):
        rows = []
        for n, it in enumerate(items):
            c = it["codes"]
            share = float((c[:, 0] < 512).float().mean()) if c.shape[0] else 0.0
            ter = round(1.0 - share, 6)
            p = it["prompt"]
            rows.append({"prompt": p["id"], "lang": p["lang"], "split": p["split"], "kind": p.get("kind"),
                         "hint": bool(it.get("hint")), "key": "%s-%d" % (tag, n), "frames": int(c.shape[0]), "ter": ter,
                         "edits": None, "units": p["units"], "engine": "codes", "transcripts": {}, "poly_margins": [],
                         "poly_decisions": [], "spk": 0.9, "seconds": 0.08 * max(1, c.shape[0]),
                         "speech_s": 1.0, "head_s": 0.0, "tail_s": 0.0, "level_db": -20.0,
                         "f0_range_st": 3.0, "failed": [], "reward": -ter})
        return rows

    def close(self):
        self.closed = True


def write_prompts(root, n_train=6, n_eval=2):
    rows = [{"id": "T%02d" % i, "lang": "zh", "text": "line %d hello" % i, "split": "train", "units": 5, "kind": "general"}
            for i in range(n_train)]
    rows += [{"id": "E%02d" % i, "lang": "zh", "text": "eval %d hi" % i, "split": "eval", "units": 4, "kind": "general"}
             for i in range(n_eval)]
    return fakes.write_jsonl(os.path.join(root, "prompts.jsonl"), rows)


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.ckpt = make_ckpt(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_grpo(self, out, *extra, max_frames=5):
        prompts = write_prompts(self.tmp.name)
        tts = load_tts(self.ckpt)
        holder = []
        sampler = TFSampler(tts, holder, max_frames=max_frames)
        scorer = CodeScorer()
        orig = GRPO.Trainer.__init__

        def init(this, *a, **kw):
            orig(this, *a, **kw)
            holder.append(this)
        argv = ["--init_model_path", self.ckpt, "--prompts", prompts, "--output_model_path", os.path.join(self.tmp.name, out),
                "--device", "cpu", "--lora_targets", TARGETS, "--k", "4", "--prompts_per_step", "3", "--ref_takes", "2",
                "--micro_batch", "5", "--gen_chunk", "8", "--max_new_tokens", "5", "--eval_every", "2",
                "--no_gain_steps", "1000", *extra]
        GRPO.Trainer.__init__ = init
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                res = GRPO.train(argv, tts=tts, sampler=sampler, scorer=scorer)
        finally:
            GRPO.Trainer.__init__ = orig
        return res, sampler, scorer


class SamplerDistribution(Base):
    def test_take_logprobs_match_the_sampler(self):
        res, sampler, _ = self.run_grpo("match", "--max_steps", "0", "--no_save")
        tr = res["trainer"]
        recs = [r for r in sampler.records if r["codes"].shape[0] > 0][:6]
        self.assertTrue(recs)
        GRPO.set_lora(tr.lora, False)   # the pre-pass and step-0 evaluation sampled with the adapters off
        lp = tr.logprobs([r["text"] for r in recs], [r["codes"] for r in recs], [r["capped"] for r in recs],
                         lora_on=False, grad=False)
        for i, r in enumerate(recs):
            got = lp["main"][i][lp["mask"][i]].tolist()
            self.assertEqual(len(got), len(r["c0_logp"]))
            for a, b in zip(got, r["c0_logp"]):
                self.assertAlmostEqual(a, b, places=4)
        self.assertEqual(lp["outside_main"], 0)
        self.assertEqual(lp["outside_sub"], 0)

    def test_capped_take_has_no_end_label(self):
        res, sampler, _ = self.run_grpo("capped", "--max_steps", "0", "--no_save")
        tr = res["trainer"]
        codes = torch.zeros((3, 16), dtype=torch.long)
        a = tr.logprobs(["x"], [codes], [True], lora_on=False, grad=False)
        b = tr.logprobs(["x"], [codes], [False], lora_on=False, grad=False)
        self.assertEqual(int(a["mask"].sum()), 3)
        self.assertEqual(int(b["mask"].sum()), 4)


class LoRA(unittest.TestCase):
    def test_zero_init_identity_switch_and_merge(self):
        model = fakes.build_tiny_model()
        x = torch.randn(2, 7, fakes.D_MODEL)
        mask = torch.ones(2, 7, dtype=torch.long)
        before = model.talker(inputs_embeds=x, attention_mask=mask).logits.detach()
        base_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        mods = GRPO.inject_lora(model, targets=("q", "k", "v", "o", "ff1", "ff2"), r=4, alpha=8, seed=3)
        self.assertEqual(len(mods), 6)
        self.assertTrue(torch.equal(model.talker(inputs_embeds=x, attention_mask=mask).logits, before))
        with torch.no_grad():
            for m in mods.values():
                m.lora_B.normal_(0, 0.05)
        on = model.talker(inputs_embeds=x, attention_mask=mask).logits.detach()
        self.assertFalse(torch.allclose(on, before))
        GRPO.set_lora(mods, False)
        self.assertTrue(torch.equal(model.talker(inputs_embeds=x, attention_mask=mask).logits, before))
        GRPO.set_lora(mods, True)
        merged = GRPO.merged_state({k: v for k, v in base_state.items() if v.is_floating_point()}, mods)
        fresh = fakes.build_tiny_model()
        fresh.load_state_dict(merged, strict=False)
        self.assertTrue(torch.allclose(fresh.talker(inputs_embeds=x, attention_mask=mask).logits, on, atol=1e-5))
        st = GRPO.lora_state(mods)
        with torch.no_grad():
            for m in mods.values():
                m.lora_B.zero_()
        GRPO.load_lora_state(mods, st)
        self.assertTrue(torch.allclose(model.talker(inputs_embeds=x, attention_mask=mask).logits, on))


class SubTalker(unittest.TestCase):
    def test_logits_without_loss_equal_the_finetune_path(self):
        model = fakes.build_tiny_model()
        codes = torch.randint(0, fakes.CP_VOCAB, (5, 16))
        hidden = torch.randn(5, fakes.D_MODEL)
        ref, _ = model.talker.forward_sub_talker_finetune(codes, hidden)
        got = GRPO.sub_talker_logits_of(model.talker, codes, hidden)
        self.assertTrue(torch.equal(ref, got))


class Processors(unittest.TestCase):
    def test_vectorised_codec0_matches_the_loop(self):
        torch.manual_seed(0)
        cfg = {"repetition_penalty": 1.05, "suppress": [2048, VOCAB], "eos": EOS, "min_new_tokens": 2,
               "temperature": 0.9, "top_k": 50, "top_p": 1.0}
        logits = torch.randn(2, 9, VOCAB) * 3
        labels = torch.full((2, 9), -100, dtype=torch.long)
        seqs = [[5, 9, 5, 77, EOS], [3, 3, 3]]
        for i, seq in enumerate(seqs):
            pos = [1, 2, 4, 5, 8][:len(seq)]
            for p, t in zip(pos, seq):
                labels[i, p] = t
                logits[i, p, t] += 15.0         # sampled tokens are likely ones (inside the top 50)
        lp, outside = GRPO.codec0_logprobs(logits, labels, cfg)
        for i, seq in enumerate(seqs):
            pos = (labels[i] != -100).nonzero(as_tuple=True)[0].tolist()
            for j, (p, t) in enumerate(zip(pos, seq)):
                _, ref = ref_processed_logp(logits[i, p], seq[:j], j, cfg, t)
                self.assertAlmostEqual(float(lp[i, p]), ref, places=5)
        self.assertFalse(bool(outside.any()))

    def test_label_outside_top_k_is_kept_and_counted(self):
        cfg = {"repetition_penalty": 1.0, "suppress": [2048, VOCAB], "eos": EOS, "min_new_tokens": 0,
               "temperature": 1.0, "top_k": 2, "top_p": 1.0}
        logits = torch.zeros(1, 1, VOCAB)
        logits[0, 0, 0], logits[0, 0, 1] = 5.0, 4.0
        labels = torch.tensor([[7]])
        lp, outside = GRPO.codec0_logprobs(logits, labels, cfg)
        self.assertTrue(bool(outside[0, 0]))
        self.assertTrue(math.isfinite(float(lp[0, 0])))

    def test_top_p_matches_transformers_rule(self):
        s = torch.tensor([[2.0, 1.0, 0.5, -1.0]])
        keep, _ = GRPO._keep_mask(s, 0, 0.7, torch.tensor([0]))
        probs = torch.softmax(s, -1)[0]
        order = torch.argsort(probs, descending=True)
        cum, expect = 0.0, set()
        for i in order.tolist():          # keep the smallest set reaching top_p
            expect.add(i)
            cum += float(probs[i])
            if cum >= 0.7:
                break
        self.assertEqual({i for i in range(4) if keep[0, i]}, expect)


class Loop(Base):
    def test_reward_rises_and_receipt(self):
        res, _, scorer = self.run_grpo("loop", "--max_steps", "8", "--lr", "3e-2", "--beta", "0.0", "--seed", "5",
                                       "--kl_stop", "1000")
        rec = res["receipt"].data
        self.assertEqual(rec["outcome"], "completed")
        self.assertTrue(scorer.closed)
        rewards = [s["reward"] for s in rec["steps"]]
        self.assertGreater(sum(rewards[-3:]) / 3, sum(rewards[:3]) / 3, rewards)
        self.assertEqual(len(rec["evals"]), 5, rec["stop"])
        self.assertEqual(rec["stop"]["reason"], "max_steps")
        self.assertIsNotNone(rec["prepass"])
        for s in rec["steps"]:
            self.assertEqual(s["outside_main"], 0)
            self.assertTrue(math.isfinite(s["kl"]))
        ck = rec["checkpoint"]
        if res["best"]["step"] > 0:
            d = os.path.join(self.tmp.name, "loop", ck["dir"])
            for n in ("model.safetensors", "model.fp32.safetensors", "style_adapter.json", "rl_lora.safetensors"):
                self.assertTrue(os.path.isfile(os.path.join(d, n)), n)
            init = load_file(os.path.join(self.ckpt, "model.safetensors"))
            new = load_file(os.path.join(d, "model.safetensors"))
            key = "talker.model.codec_embedding.weight"
            self.assertTrue(torch.equal(new[key][3000], init[key][3000]))
            self.assertTrue(torch.equal(new["talker.code_predictor.mix.weight"], init["talker.code_predictor.mix.weight"]))
            self.assertIsNotNone(ck["merged_eval"])                 # the deployed bf16 weights were evaluated
            self.assertIn("merged_minus_adapter_score", ck)

    def test_worker_failure_mid_run_salvages_the_best(self):
        import rl_reward

        class Failing(CodeScorer):
            calls = 0

            def score(self, items, ref_stats, tag=None):
                Failing.calls += 1
                if Failing.calls == 7:            # step 3: after the prepass (2), eval 0, steps 1-2 and eval 2
                    raise rl_reward.WorkerError("worker exited (code 1)")
                return CodeScorer.score(self, items, ref_stats, tag)
        prompts = write_prompts(self.tmp.name)
        tts = load_tts(self.ckpt)
        holder = []
        sampler = TFSampler(tts, holder, max_frames=5)
        orig = GRPO.Trainer.__init__

        def init(this, *a, **kw):
            orig(this, *a, **kw)
            holder.append(this)
        out = os.path.join(self.tmp.name, "failing")
        argv = ["--init_model_path", self.ckpt, "--prompts", prompts, "--output_model_path", out, "--device", "cpu",
                "--lora_targets", TARGETS, "--k", "4", "--prompts_per_step", "3", "--ref_takes", "2", "--micro_batch", "5",
                "--gen_chunk", "8", "--max_new_tokens", "5", "--eval_every", "2", "--max_steps", "6", "--lr", "3e-2",
                "--beta", "0.0", "--seed", "5", "--kl_stop", "1000", "--no_gain_steps", "1000"]
        GRPO.Trainer.__init__ = init
        try:
            with self.assertLogs("g6.style.grpo", level="ERROR"):
                with self.assertRaises(SystemExit) as cm:
                    GRPO.train(argv, tts=tts, sampler=sampler, scorer=Failing())
        finally:
            GRPO.Trainer.__init__ = orig
        self.assertEqual(cm.exception.code, GRPO.EXIT_WORKER)
        with open(os.path.join(out, GRPO.RECEIPT_FILE), encoding="utf-8") as f:
            rec = json.load(f)
        self.assertEqual(rec["outcome"], "worker_failed")
        self.assertEqual(rec["stop"]["reason"], "error")
        self.assertEqual(rec["checkpoint"] is not None, rec["stop"]["best_step"] > 0)
        if rec["checkpoint"]:
            self.assertIsNone(rec["checkpoint"]["merged_eval"])    # no scorer left to evaluate it with

    def test_refusals(self):
        bad = os.path.join(self.tmp.name, "bad.jsonl")
        fakes.write_jsonl(bad, [{"id": "A", "lang": "zh", "text": "x", "split": "train", "units": 1}])
        argv = ["--init_model_path", self.ckpt, "--prompts", bad, "--output_model_path", os.path.join(self.tmp.name, "r1"),
                "--device", "cpu"]
        with self.assertLogs("g6.style.grpo", level="ERROR"):
            with self.assertRaises(SystemExit) as cm:
                GRPO.train(argv, tts=load_tts(self.ckpt), sampler=TFSampler(None, []), scorer=CodeScorer())
        self.assertEqual(cm.exception.code, GRPO.EXIT_PROMPTS)
        with self.assertLogs("g6.style.grpo", level="ERROR"):
            with self.assertRaises(SystemExit) as cm:
                GRPO.train(argv, tts=load_tts(self.ckpt), sampler=TFSampler(None, []), scorer=CodeScorer())
        self.assertEqual(cm.exception.code, GRPO.EXIT_OUTPUT_EXISTS)


class Drawer(unittest.TestCase):
    def test_shares_and_no_repeats(self):
        train = [{"id": "P%02d" % i} for i in range(10)]
        d = GRPO.PromptDrawer(train, {"P00", "P01", "P02"}, seed=1, hard_share=0.75)
        for _ in range(5):
            got = d.draw(4)
            self.assertEqual(len({r["id"] for r in got}), 4)
            self.assertEqual(sum(1 for r in got if r["id"] in {"P00", "P01", "P02"}), 3)
        small = GRPO.PromptDrawer(train[:2], {"P00"}, seed=1, hard_share=0.75)
        self.assertEqual(len(small.draw(4)), 2)


class StopRules(unittest.TestCase):
    def ev(self, step, spk=0.85, ter=0.1, score=-0.1, rate=1.0):
        return {"step": step, "spk_median": spk, "ter": ter, "score": score, "rate": {"a": 5.0 * rate}}

    def test_rules(self):
        args = SimpleNamespace(kl_stop=0.05, no_gain_steps=100, budget_min=1e9)
        t0 = __import__("time").time()
        base = self.ev(0)
        self.assertEqual(GRPO.stop_reason([base, self.ev(25, spk=0.83)], [], 25, args, t0), "S1_spk")
        self.assertEqual(GRPO.stop_reason([base, self.ev(25, rate=1.08)], [], 25, args, t0), "S2_pace")
        self.assertEqual(GRPO.stop_reason([base, self.ev(25)], [{"kl": 0.2}] * 10, 25, args, t0), "S3_drift")
        self.assertEqual(GRPO.stop_reason([base, self.ev(25, ter=0.2), self.ev(50, ter=0.2)], [], 50, args, t0), "S4_regress")
        self.assertEqual(GRPO.stop_reason([base, self.ev(100, score=-0.095)], [], 100, args, t0), "S5_no_gain")
        self.assertIsNone(GRPO.stop_reason([base, self.ev(25, score=0.0)], [], 25, args, t0))
        self.assertFalse(GRPO.eligible(self.ev(25, spk=0.80), base))
        self.assertTrue(GRPO.eligible(self.ev(25), base))

    def test_terms_mismatch(self):
        info = {"dsp_worker": {"info": {"ja": {"terms_sha256": "b" * 64}}}}
        self.assertIsNotNone(GRPO.terms_mismatch({"terms_sha256": "a" * 64}, info, {"zh", "ja"}))
        self.assertIsNone(GRPO.terms_mismatch({"terms_sha256": "a" * 64}, info, {"zh"}))      # Japanese not served
        self.assertIsNone(GRPO.terms_mismatch({"terms_sha256": "b" * 64}, info, {"ja"}))
        self.assertIsNone(GRPO.terms_mismatch({}, info, {"ja"}))                              # unknown: no claim

    def test_pooled_rate_and_faulty(self):
        rows = [{"edits": 1, "units": 10}, {"edits": 30, "units": 5}, {"edits": None, "units": 3, "ter": 0.5}]
        self.assertEqual(GRPO.pooled_rate(rows), round((1 + 5) / 15, 6))       # a run-on line counts up to its units
        self.assertFalse(GRPO.faulty({"edits": 1, "failed": [], "poly_decisions": [1]}))   # one edit: noise
        self.assertTrue(GRPO.faulty({"edits": 2, "failed": [], "poly_decisions": [1]}))
        self.assertTrue(GRPO.faulty({"edits": 0, "failed": ["rate"]}))
        self.assertTrue(GRPO.faulty({"edits": 0, "failed": [], "poly_decisions": [-1]}))
        self.assertEqual(GRPO.error_of({"pooled": 0.02, "ter": 0.3}), 0.02)
        self.assertEqual(GRPO.error_of({"pooled": None, "ter": 0.3}), 0.3)


if __name__ == "__main__":
    unittest.main()
