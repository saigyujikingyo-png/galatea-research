"""Paired Japanese SFT experiment on the registered multilingual speaker."""
import hashlib
from collections import Counter

import torch

from dataset import TTSDataset


class ConditioningDataset(TTSDataset):
    """Start from the production Auto batch and add the native explicit-language position."""

    def __init__(self, *args, explicit_japanese, **kwargs):
        super().__init__(*args, **kwargs)
        self.explicit_japanese = explicit_japanese
        self.languages = [item["lang"] for item in self.data_list]
        self.keys = [item["job_id"] for item in self.data_list]
        if any(lang not in ("zh", "zh-en", "en", "ja") for lang in self.languages):
            raise ValueError("unregistered training language")
        if len(set(self.keys)) != len(self.keys):
            raise ValueError("repeated training ID")

    def __getitem__(self, index):
        return super().__getitem__(index) | {"trial_key": self.keys[index], "trial_lang": self.languages[index]}

    def collate_fn(self, batch):
        original = super().collate_fn(batch)
        use_tag = [self.explicit_japanese and row["trial_lang"] == "ja" for row in batch]
        result = insert_japanese(original, use_tag, self.config.talker_config)
        result["trial_keys"] = [row["trial_key"] for row in batch]
        result["trial_langs"] = [row["trial_lang"] for row in batch]
        return result


def insert_japanese(original, use_tag, config):
    """The explicit prefix is THINK, THINK_BOS, JA, THINK_EOS, speaker. Move every aligned column."""
    if len(use_tag) != original["input_ids"].shape[0]:
        raise ValueError("one conditioning decision per physical batch row required")
    result = dict(original)
    result["speaker_position"] = torch.tensor([7 if tagged else 6 for tagged in use_tag], dtype=torch.long)
    if not any(use_tag):
        return result
    ja = config.codec_language_id["japanese"]
    for name in ("input_ids", "codec_ids", "attention_mask", "text_embedding_mask",
                 "codec_embedding_mask", "codec_mask", "codec_0_labels"):
        src = original[name]
        dst = src.new_full((src.shape[0], src.shape[1] + 1, *src.shape[2:]), -100 if name == "codec_0_labels" else 0)
        for row, tagged in enumerate(use_tag):
            if tagged:
                dst[row, :5] = src[row, :5]
                dst[row, 5] = src[row, 4]  # copy the unsupervised prefix column in every physical channel
                dst[row, 6:] = src[row, 5:]
            else:
                dst[row, :-1] = src[row]
        result[name] = dst
    result["input_ids"][use_tag, 3, 1] = config.codec_think_id
    result["input_ids"][use_tag, 5, 1] = ja
    return result


class TrialReadback:
    def __init__(self):
        self.order = hashlib.sha256()
        self.prefixes = Counter()
        self.steps = 0
        self.items = 0

    def observe(self, batch, config):
        raw = batch["input_ids"][:, 3:7, 1].detach().cpu().tolist()
        speaker = batch["speaker_position"].detach().cpu().tolist()
        for key, lang, prefix, pos in zip(batch["trial_keys"], batch["trial_langs"], raw, speaker, strict=True):
            expected = ([config.codec_think_id, config.codec_think_bos_id, config.codec_language_id["japanese"],
                         config.codec_think_eos_id] if pos == 7 else
                        [config.codec_nothink_id, config.codec_think_bos_id, config.codec_think_eos_id, 0])
            if pos not in (6, 7) or (pos == 7 and lang != "ja") or prefix != expected:
                raise ValueError("training prefix differs from the registered native layout")
            self.order.update(key.encode("utf-8") + b"\n")
            self.prefixes[f"{lang}/{'Japanese' if pos == 7 else 'Auto'}"] += 1
            self.items += 1

    def summary(self):
        return {"actual_examples": self.items, "optimizer_steps": self.steps, "order_sha256": self.order.hexdigest(),
                "physical_prefixes": dict(sorted(self.prefixes.items()))}


def injected_weights(model, rank):
    from grpo_12hz import inject_lora
    model.requires_grad_(False)
    modules = inject_lora(model, targets=("q_proj", "v_proj"), r=rank, alpha=rank, seed=17)
    required = {f"talker.model.layers.{i}.self_attn.{target}" for i in range(len(model.talker.model.layers))
                for target in ("q_proj", "v_proj")}
    if set(modules) != required:
        raise ValueError("registered talker q/v projections differ from the loaded model")
    return modules


def export_state(model, modules, dtype):
    state = {key: value.detach().to(device="cpu", dtype=dtype if value.is_floating_point() else value.dtype, copy=True)
             for key, value in model.state_dict().items() if not key.startswith("speaker_encoder")}
    for name, module in modules.items():
        # Merge in FP32 before reducing once to the on-disk dtype. Preserve optional linear biases.
        weight = (module.base.weight.detach().float() + module.delta().to(module.base.weight.device))
        state[name + ".weight"] = weight.to(device="cpu", dtype=dtype, copy=True)
        del state[name + ".base.weight"], state[name + ".lora_A"], state[name + ".lora_B"]
        if module.base.bias is not None:
            state[name + ".bias"] = state.pop(name + ".base.bias")
    return state
