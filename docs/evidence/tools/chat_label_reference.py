#!/usr/bin/env python3
"""Reference for the experiment trainer's token IDs and loss labels (R2 appendix "实验训练器的标签规则").

The encoding below is copied from the experimenter's text trainer (train_chat_qlora.py, sha256
12dd2d37c1077bc3a4925f3001ec46dcd95737c7cccea2b96b28c2b1082f1d3c, JsonlChat.encode_messages); on the same cases the two
produce identical IDs and labels. Tokenizer only, CPU only: no model weights are loaded.

Input: JSONL, one case per line: {"id": "...", "messages": [{"role": "system"|"user"|"assistant", "content": "..."}]};
the last message is an assistant turn, and only that one may carry "reasoning" (thinking-on form).
Output: a header line with the versions used, then one line per case:
{"id", "input_ids", "labels", "n_tokens", "n_loss_tokens"}; labels are -100 where no loss is taken.

usage: python chat_label_reference.py --model-dir DIR_WITH_OFFICIAL_TOKENIZER --cases CASES.jsonl --out OUT.jsonl
Pinned for the Student: nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4 @ da5b2650a835292c678994a1fa3fb653250fb508
(chat_template.jinja git blob 4ff5d8f17312a12dacef8ef522c9635c0f308835, tokenizer_config.json 7ba490ca61e32559b802be4f7b3ad2ae5132c54a,
tokenizer.json LFS sha256 d0432ad8b1c2984a2e2dca82e1933e3fd5628df6e95c51fba4c3ee9950dce299); checked with transformers 5.8.1 and
tokenizers 0.22.2.
"""
import argparse
import hashlib
import json
import os


def encode_messages(tok, msgs):
    """Each assistant turn: the template's generation prompt up to that turn (no loss), then the turn's target (loss).
    Thinking off: prompt ends in "<think></think>", target = reply + "<|im_end|>". Thinking on (last turn only): prompt
    ends in "<think>\\n", target = reasoning + "\\n</think>" + reply + "<|im_end|>". Every assistant turn takes loss."""
    ids, labels, done = [], [], ""
    last = max(k for k, m in enumerate(msgs) if m["role"] == "assistant")
    for k, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        think = m.get("reasoning")
        assert think is None or k == last, "reasoning is only supported on the last assistant turn"
        prompt = tok.apply_chat_template(msgs[:k], tokenize=False, add_generation_prompt=True,
                                         enable_thinking=think is not None)
        assert prompt.startswith(done), "chat template does not extend the previous turns"
        target = (think.strip() + "\n</think>" if think is not None else "") + m["content"] + "<|im_end|>"
        seg = tok(prompt[len(done):], add_special_tokens=False)["input_ids"]
        ans = tok(target, add_special_tokens=False)["input_ids"]
        ids += seg + ans
        labels += [-100] * len(seg) + ans
        done = prompt + target
    return ids, labels


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest() if os.path.exists(path) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import tokenizers
    import transformers
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=False)  # the plain tokenizer; no repo code
    rows = [json.loads(line) for line in open(args.cases, encoding="utf-8") if line.strip()]
    header = {"chat_template_sha256": sha256(os.path.join(args.model_dir, "chat_template.jinja")),
              "tokenizer_config_sha256": sha256(os.path.join(args.model_dir, "tokenizer_config.json")),
              "tokenizer_json_sha256": sha256(os.path.join(args.model_dir, "tokenizer.json")),
              "transformers": transformers.__version__, "tokenizers": tokenizers.__version__,
              "cases": len(rows), "rule": "R2 appendix: label and loss-mask rules of the experiment trainers"}
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(json.dumps({"header": header}, ensure_ascii=False) + "\n")
        for r in rows:
            ids, labels = encode_messages(tok, r["messages"])
            f.write(json.dumps({"id": r["id"], "input_ids": ids, "labels": labels, "n_tokens": len(ids),
                                "n_loss_tokens": sum(x != -100 for x in labels)}, ensure_ascii=False) + "\n")
    print(json.dumps(header, ensure_ascii=False))


if __name__ == "__main__":
    main()
