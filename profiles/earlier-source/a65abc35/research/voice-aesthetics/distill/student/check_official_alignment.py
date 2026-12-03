# coding=utf-8
# Galatea G6: CPU diagnostic for the official fine-tuning recipe (QwenLM/Qwen3-TTS finetuning/ at 022e286b).
# Run it with the Python environment that will train (qwen-tts + transformers installed); no download, no GPU:
#     python -B check_official_alignment.py
"""Measure which logits position the two official losses supervise, using a tiny randomly initialised
copy of the installed qwen_tts talker (same classes and loss_function as the real model).

The official step feeds inputs_embeds[:, :-1] with labels codec_0_labels[:, 1:] (labels already shifted
by one) and the sub-talker hidden states hidden_states[codec_mask[:, :-1]]; generation pairs the hidden
state at position t with codec-0 token t + 1.  If the installed loss_function shifts labels once more,
the official main loss trains position t on the token at t + 2.
"""
import inspect
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import transformers  # noqa: E402
from qwen_tts.core.models import modeling_qwen3_tts as modeling  # noqa: E402
from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSTalkerConfig  # noqa: E402


def supervised_position(logits, loss, target):
    """Index j whose CE(logits[j], target) equals the loss when exactly one label is supervised."""
    ce = [F.cross_entropy(logits[j : j + 1].float(), torch.tensor([target])).item() for j in range(logits.shape[0])]
    return min(range(len(ce)), key=lambda j: abs(ce[j] - loss))


def main():
    torch.manual_seed(0)
    cfg = Qwen3TTSTalkerConfig(
        code_predictor_config=dict(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
            num_key_value_heads=1, head_dim=16, num_code_groups=16, layer_types=["full_attention"],
        ),
        vocab_size=3072, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
        num_key_value_heads=1, head_dim=16, num_code_groups=16, text_hidden_size=32, text_vocab_size=100,
        rope_scaling={"mrope_section": [4, 2, 2], "interleaved": True, "rope_type": "default"},
        spk_id={}, spk_is_dialect={}, codec_language_id={},
    )
    cfg._attn_implementation = "eager"
    cfg.code_predictor_config._attn_implementation = "eager"
    talker = modeling.Qwen3TTSTalkerForConditionalGeneration(cfg).eval()
    print("transformers", transformers.__version__, "| torch", torch.__version__, "| qwen_tts", modeling.__file__)
    print("talker loss_type:", talker.loss_type, "->", talker.loss_function.__name__)
    print("code predictor loss_type:", talker.code_predictor.loss_type, "->", talker.code_predictor.loss_function.__name__)

    with torch.no_grad():
        # Main talker: one supervised label at index m of the labels passed to talker(...).
        t, m, target = 12, 7, 5
        labels = torch.full((1, t), -100)
        labels[0, m] = target
        out = talker(inputs_embeds=torch.randn(1, t, 32), attention_mask=torch.ones(1, t, dtype=torch.long), labels=labels)
        j = supervised_position(out.logits[0], out.loss.item(), target)
        print("talker: label index %d is scored against logits index %d (internal shift %d)" % (m, j, m - j))
        print(
            "  official step passes labels=codec_0_labels[:, 1:] with inputs_embeds[:, :-1]: input position t is "
            "trained on codec-0 token t + %d (next-token generation needs t + 1)" % (1 + m - j)
        )

        # Sub-talker: forward_finetune with one supervised label at index k of labels = codec_ids[:, 1:].
        k, target = 4, 7
        labels = torch.full((1, 15), -100)
        labels[0, k] = target
        sub = talker.code_predictor.forward_finetune(inputs_embeds=torch.randn(1, 16, 32), labels=labels)
        j = supervised_position(sub.logits[0], sub.loss.item(), target)
        print(
            "sub-talker: group %d (labels index %d) is scored against lm_head[%d] (generation uses lm_head[%d] for "
            "group %d)" % (k + 1, k, j, k, k + 1)
        )

    step_src = inspect.getsource(modeling.Qwen3TTSForConditionalGeneration.generate)
    print("generate() uses talker.text_projection on text embeddings:", "text_projection" in step_src)
    print("official sft_12hz.py feeds model.talker.model.text_embedding(...) without text_projection (line 89)")
    print("official sft_12hz.py pairs hidden_states[codec_mask[:, :-1]] with codec_ids[codec_mask] (lines 108-109);")
    print("  generate() pairs past_hidden (the position that predicted codec-0 of frame f) with frame f.")


if __name__ == "__main__":
    main()
