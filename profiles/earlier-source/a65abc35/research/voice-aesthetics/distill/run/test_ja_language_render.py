"""CPU synthetic regression for the paired Japanese renderer; no checkpoint or reference audio is needed.

python -B test_ja_language_render.py
python -B test_ja_language_render.py --example NEW_DIR
"""
import functools
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel
from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSTalkerConfig
from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSForConditionalGeneration, Qwen3TTSTalkerForConditionalGeneration
from qwen_tts.inference.qwen3_tts_model import VoiceClonePromptItem

import ja_language_render as m
from style_adapter import build_style_adapter, load_style_adapter, save_style_adapter, tensor_sha256
from style_infer import generate_with_style


class SyntheticProcessor:
    def __call__(self, *, text, **_kw):
        return {"input_ids": torch.tensor([[1, 2, 3, *[4 + ord(c) % 80 for c in text], 4, 5, 6, 7, 8]])}


class SyntheticDecoder:
    def __init__(self):
        self.model = SimpleNamespace(dtype=torch.bfloat16, config=SimpleNamespace(_attn_implementation="sdpa"))

    def encode(self, audio, sr):
        return SimpleNamespace(audio_codes=[torch.zeros((1, 16), dtype=torch.long) for _ in audio])

    def decode(self, items):
        # Fixed digital stand-in for the neural decoder; only the sampled codes differ.
        wave = np.repeat(items[0]["audio_codes"][:, 0].float().cpu().numpy() / 1024, 1920)
        return [wave.astype(np.float32)], m.RATE


class TinyCore(torch.nn.Module):
    generate = Qwen3TTSForConditionalGeneration.generate

    def __init__(self, model):
        super().__init__()
        cfg = Qwen3TTSTalkerConfig(
            code_predictor_config=dict(vocab_size=64, hidden_size=32, intermediate_size=64,
                                       num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                       head_dim=16, num_code_groups=16, layer_types=["full_attention"]),
            vocab_size=3072, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
            num_key_value_heads=1, head_dim=16, num_code_groups=16, text_hidden_size=32, text_vocab_size=100,
            rope_scaling=dict(mrope_section=[4, 2, 2], interleaved=True, rope_type="default"),
            codec_eos_token_id=2048, codec_think_id=2049, codec_nothink_id=2050, codec_think_bos_id=2051,
            codec_think_eos_id=2052, codec_pad_id=2053, codec_bos_id=2054, codec_language_id={"japanese": 2055},
            spk_id={m.SPEAKER: 3000}, spk_is_dialect={m.SPEAKER: False})
        cfg._attn_implementation = cfg.code_predictor_config._attn_implementation = "sdpa"
        self.talker = Qwen3TTSTalkerForConditionalGeneration(cfg).eval().to(torch.bfloat16)
        self.config = SimpleNamespace(talker_config=cfg, tts_bos_token_id=1, tts_eos_token_id=2, tts_pad_token_id=3)
        self.tts_model_type = {"base": "base", "epoch8": "custom_voice"}[model]
        self.tts_model_size = "tiny-cpu"
        self.speech_tokenizer = SyntheticDecoder()
        self.device = torch.device("cpu")
        self.force_eos = True
        self.talker.codec_head.register_forward_hook(self.force_short)

    def force_short(self, _module, _args, logits):
        # The real HF sampler enforces min_new_tokens. Make EOS win as soon as it is allowed.
        logits[..., self.config.talker_config.codec_eos_token_id] = 100 if self.force_eos else -100
        return logits

    speaker_encoder_sample_rate = m.RATE

    def extract_speaker_embedding(self, audio, sr):
        return torch.from_numpy(audio[:2048].copy()).bfloat16()

    def generate_speaker_prompt(self, prompt):
        # Project the synthetic x-vector to this miniature talker's 32 features.
        return [prompt["ref_spk_embedding"][0][:32]]


def tiny_loader(model, directory, master, files):
    torch.set_num_threads(1)
    torch.manual_seed(777)
    core = TinyCore(model)
    tts = Qwen3TTSModel(core, SyntheticProcessor(), {"temperature": 0.4 if model == "epoch8" else 0.99})
    if model == "base":
        # Deliberately synthetic. The operator's CUDA path extracts its vector from the frozen WAV.
        vec = torch.linspace(-1, 1, 2048).bfloat16()
        prompt = [VoiceClonePromptItem(ref_code=None, ref_spk_embedding=vec, x_vector_only_mode=True, icl_mode=False, ref_text=None)]
        speaker = dict(mode="x_vector_only", master_sha256=m.sha256_file(master), master_sample_rate=m.RATE, master_channels=1, dimension=2048,
                       xvector_dtype=str(vec.dtype), xvector_sha256=m.as_hash(vec))
        call = functools.partial(tts.generate_voice_clone, voice_clone_prompt=prompt)
    else:
        adapter = build_style_adapter(32)
        digest = tensor_sha256(core.talker.get_input_embeddings().weight[3000])
        sidecar = {"speaker_row": {"sha256": {"bfloat16": digest}}, "alignment": "inference"}
        speaker = dict(mode="custom_voice", name=m.SPEAKER, row=3000, row_sha256=digest,
                       style=[0., 0., 0., 0.], effective_origin_sha256=digest)
        call = functools.partial(generate_with_style, tts, adapter, speaker["style"], tts.generate_custom_voice,
                                 sidecar=sidecar, speaker=m.SPEAKER)
    info = dict(device="cpu-synthetic", cuda=None, dtype="bfloat16", attention="sdpa", model_type=core.tts_model_type,
                model_size=core.tts_model_size, speaker=speaker, qwen_version=None,
                codec_prefills={lang: m.prefill_ids(core.talker.config, lang) for lang in m.LANGUAGES},
                codec_decoder=dict(dtype="synthetic", attention="synthetic"),
                qwen_python_sources_sha256=m.sha256_file(sys.modules[Qwen3TTSModel.__module__].__file__),
                sdk_sources={"wrapper": m.sha256_file(sys.modules[Qwen3TTSModel.__module__].__file__)},
                versions={k: m.version(k) for k in ("torch", "transformers", "safetensors", "numpy", "soundfile")},
                generate_defaults=tts._merge_generate_kwargs(),
                sdk_non_streaming_defaults={"generate_voice_clone": False, "generate_custom_voice": True},
                synthetic=True)
    return info, functools.partial(m.generate_observed, core, model, call)


WHISPER = ("config.json", "generation_config.json", "preprocessor_config.json", "tokenizer.json",
           "tokenizer_config.json", "model.safetensors")


def inputs(root):
    root.mkdir(parents=True, exist_ok=False)
    panel = {"schema": "galatea.ja-language-panel.v1", "items": [
        {"id": "syn-ja-01", "seed": 307, "text": "青い積み木を3個並べよう。"},
        {"id": "syn-ja-02", "seed": 901, "text": "Pythonで星の図を描こう。"},
        {"id": "syn-ja-03", "seed": 85, "text": "庭の小さな風車が回った。"}]}
    assets = {"schema": "galatea.ja-language-assets.v1", "terms_sha256": m.sha256_file(m.VA / "tools/ja_terms.json")}
    sf.write(root / "master.wav", np.linspace(-0.05, 0.05, 2400), m.RATE, subtype="PCM_16")
    assets["master_sha256"] = m.sha256_file(root / "master.wav")
    for model in ("base", "epoch8", "whisper"):
        names = list(WHISPER) if model == "whisper" else ["model.safetensors", "config.json", "generation_config.json",
                                                            "speech_tokenizer/config.json", "speech_tokenizer/model.safetensors"]
        if model == "epoch8":
            names.extend(("style_adapter.safetensors", "style_adapter.json"))
        files = {}
        for rel in names:
            path = root / model / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(f"SYNTHETIC FILE FOR {model}/{rel}\n".encode())
            files[rel] = m.sha256_file(path)
        assets[model] = {"files": files}
    for name, obj in (("panel", panel), ("assets", assets)):
        (root / (name + ".json")).write_bytes(m.canonical(obj) + b"\n")


def run_cli(root, model, loader=tiny_loader):
    argv = ["--panel", str(root / "panel.json"), "--assets", str(root / "assets.json"), "--model", model,
            "--model-dir", str(root / model), "--out", str(root / "renders")]
    if model == "base":
        argv.extend(["--master", str(root / "master.wav")])
    with patch.object(m, "render", functools.partial(m.render, loader=loader)):
        m.main(argv)


def doc(root, arm):
    return json.loads((root / "renders" / arm / "render.json").read_bytes())


class PairedRender(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "experiment"
        inputs(self.root)

    def test_joint(self):
        loads = []
        order = []
        def counting(model, *args):
            loads.append(model)
            info, generate = tiny_loader(model, *args)
            def observe(**kw):
                order.append((model, kw["language"], kw["seed"]))
                return generate(**kw)
            return info, observe
        for model in ("base", "epoch8"):
            run_cli(self.root, model, counting)
        self.assertEqual(loads, ["base", "epoch8"])
        self.assertEqual([(l, s) for _, l, s in order[:6]], [("Auto", 307), ("Japanese", 307),
                         ("Japanese", 901), ("Auto", 901), ("Auto", 85), ("Japanese", 85)])
        self.assertEqual([i[1] for i in order[6:]], ["Japanese", "Auto", "Auto", "Japanese", "Japanese", "Auto"])
        rows = {}
        for model in ("base", "epoch8"):
            for lang in m.LANGUAGES:
                arm = model + "-" + lang.lower()
                d = doc(self.root, arm)
                self.assertTrue(d["complete"])
                self.assertEqual(d["sampling"]["temperature"], 0.9)
                self.assertEqual(len(d["rows"]), 3)
                items = [json.loads(line) for line in (self.root / "renders" / arm / "items-ja.jsonl").read_bytes().splitlines()]
                for r, item in zip(d["rows"], items, strict=True):
                    self.assertEqual(r["talker_steps"], 3)
                    self.assertTrue(r["natural_eos"])
                    self.assertFalse(r["cap_hit"])
                    self.assertEqual(r["codec_frames"], 2)
                    self.assertEqual(r["codec_language_prefill"], [2050, 2051, 2052] if lang == "Auto" else [2049, 2051, 2055, 2052])
                    self.assertEqual(m.sha256_file(item["path"]), r["wav_sha256"])
                    self.assertEqual(sf.info(item["path"]).subtype, "PCM_16")
                    self.assertEqual((item["text"], item["seconds"]), (r["normalized_text"], r["samples"]/24000))
                    self.assertEqual(d["sources"]["distill/run/ja_language_render.py"], m.sha256_file(m.__file__))
                rows[arm] = d["rows"]
        for arm_rows in rows.values():
            for ref, row in zip(rows["base-auto"], arm_rows, strict=True):
                for key in ("cap", "seed", "input_ids_sha256", "talker_hf", "subtalker_hf"):
                    self.assertEqual(ref[key], row[key])
        self.assertNotEqual(rows["base-auto"][0]["text_sha256"], rows["base-auto"][0]["normalized_text_sha256"])
        run_cli(self.root, "base", counting)
        self.assertEqual(len(order), 12)

    def test_cap_and_seeds(self):
        _, generate = tiny_loader("base", self.root/"base", self.root/"master.wav", {})
        sampling = json.loads((m.VA/"candidates.json").read_bytes())["sampling"]["qwen_default"]
        kw = dict(text="二枚。", language="Japanese", seed=7, cap=3, sampling={k:sampling[k] for k in m.SAMPLING})
        _audio, r = generate(**kw)
        self.assertTrue(r["natural_eos"] and r["cap_hit"])  # EOS exactly at cap
        generate.args[0].force_eos = False
        with patch.object(torch.cuda, "manual_seed_all", wraps=torch.cuda.manual_seed_all) as gpu_seed:
            a, r1 = generate(**kw)
            np.random.rand(25)
            torch.rand(50)
            b, r2 = generate(**kw)
        gpu_seed.assert_any_call(7)
        self.assertTrue(np.array_equal(a, b))
        self.assertTrue(r2["cap_hit"] and not r2["natural_eos"])
        self.assertEqual(r1, r2)

    def test_resume_and_reject(self):
        count = 0
        def stop(model, *args):
            info, generate = tiny_loader(model, *args)
            def halted(**kw):
                nonlocal count
                count += 1
                if count == 3:
                    raise RuntimeError("synthetic interruption")
                return generate(**kw)
            return info, halted
        with self.assertRaisesRegex(RuntimeError, "synthetic interruption"):
            run_cli(self.root, "epoch8", stop)
        old = doc(self.root, "epoch8-japanese")["rows"][0]
        run_cli(self.root, "epoch8", stop)
        self.assertEqual(count, 7)
        self.assertEqual(doc(self.root, "epoch8-japanese")["rows"][0], old)
        path = self.root/"renders/epoch8-japanese"/old["file"]
        original = path.read_bytes()
        path.write_bytes(original + b"X")
        with self.assertRaisesRegex(ValueError, "missing or altered"):
            run_cli(self.root, "epoch8")
        path.unlink()
        with self.assertRaisesRegex(ValueError, "missing or altered"):
            run_cli(self.root, "epoch8")
        path.write_bytes(original)
        extra = path.with_name("unclaimed.wav")
        extra.write_bytes(original)
        with self.assertRaisesRegex(ValueError, "orphan"):
            run_cli(self.root, "epoch8")
        extra.unlink()
        panel = self.root / "panel.json"
        panel.write_bytes(panel.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "changed source, settings, assets or runtime"):
            run_cli(self.root, "epoch8")

    def test_seed_resets_each_generator(self):
        draws = []
        with patch.object(torch.cuda, "manual_seed_all", wraps=torch.cuda.manual_seed_all) as seed_cuda:
            for seed in (4, 401, 4):
                m.reset_seed(seed)
                draws.append((m.random.random(), np.random.random(), torch.rand(()).item()))
                seed_cuda.assert_called_with(seed)
        self.assertEqual(draws[0], draws[2])
        self.assertTrue(all(x != y for x, y in zip(draws[0], draws[1])))

    def test_runtime_observer_rejects_drift(self):
        _, generate = tiny_loader("epoch8", self.root / "epoch8", None, {})
        core, model, call = generate.args
        sampling = json.loads((m.VA / "candidates.json").read_bytes())["sampling"]["qwen_default"]
        kw = dict(text="紙。", language="Auto", seed=9, cap=3, sampling={k: sampling[k] for k in m.SAMPLING})
        before = tensor_sha256(core.talker.get_input_embeddings().weight[3000])
        def streaming(**kwargs):
            kwargs["non_streaming_mode"] = False
            return call(**kwargs)
        with self.assertRaisesRegex(ValueError, "wrong model input"):
            m.generate_observed(core, model, streaming, **kw)
        old_sub = core.talker.code_predictor.generate
        def greedy(**kwargs):
            kwargs["do_sample"] = False
            return old_sub(**kwargs)
        with patch.object(core.talker.code_predictor, "generate", greedy):
            with self.assertRaisesRegex(ValueError, "subtalker_hf: rejected active setting do_sample"):
                generate(**kw)
        self.assertEqual(before, tensor_sha256(core.talker.get_input_embeddings().weight[3000]))

    def test_production_loader_with_synthetic_storage(self):
        torch.set_num_threads(1)
        for model in ("base", "epoch8"):
            directory = self.root / model
            core = TinyCore(model)
            core.tts_model_size = "1b7"  # metadata readback control, tensors remain tiny
            tts = Qwen3TTSModel(core, SyntheticProcessor(), {})
            if model == "epoch8":
                ck = {"model_file": "model.safetensors", "model_sha256": m.sha256_file(directory / "model.safetensors")}
                save_style_adapter(build_style_adapter(32), str(directory), checkpoint=ck, alignment="inference",
                                   speaker_row=core.talker.get_input_embeddings().weight[3000])
            files = {p.relative_to(directory).as_posix(): m.sha256_file(p) for p in directory.rglob("*") if p.is_file()}
            # Substitute disk/CUDA placement only. Use the real clone-prompt preparation and sidecar loader.
            with (patch.object(Qwen3TTSModel, "from_pretrained", return_value=tts) as load,
                  patch.object(type(core.talker), "device", new_callable=PropertyMock, return_value=torch.device("cuda:0")),
                  patch.object(type(core.talker.code_predictor), "device", new_callable=PropertyMock,
                               return_value=torch.device("cuda:0")),
                  patch.object(torch.cuda, "get_device_name", return_value="synthetic GPU identity"),
                  patch("style_adapter.load_style_adapter", side_effect=lambda p, map_location: load_style_adapter(p, "cpu"))):
                info, generate = m.load_model(model, directory, self.root / "master.wav", files)
            self.assertEqual(load.call_args.kwargs, dict(device_map="cuda:0", dtype=torch.bfloat16,
                             attn_implementation="sdpa", local_files_only=True, use_safetensors=True))
            sampling = {k: info["generate_defaults"][k] for k in m.SAMPLING}
            for lang in m.LANGUAGES:
                _, row = generate(text="島。", language=lang, cap=3, seed=73, sampling=sampling)
                speaker_key = "xvector_sha256" if model == "base" else "effective_origin_sha256"
                self.assertEqual(info["speaker"][speaker_key], row["effective_speaker_sha256"])
            self.assertEqual(info["sdk_non_streaming_defaults"], dict(generate_custom_voice=True, generate_voice_clone=False))

    def test_asset_mismatch_before_load(self):
        (self.root/"base"/"config.json").write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            run_cli(self.root, "base", lambda *_: self.fail("loader reached"))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--example"]:
        output = Path(sys.argv[2]).resolve()
        inputs(output)
        for selected in ("base", "epoch8"):
            run_cli(output, selected)
        print("SYNTHETIC CPU ONLY", output)
    else:
        unittest.main(verbosity=2)
