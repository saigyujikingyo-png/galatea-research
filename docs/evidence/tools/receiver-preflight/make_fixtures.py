#!/usr/bin/env python3
"""Builds the synthetic R3 fixtures for receiver_preflight.py (experiment acceptance tool), 2026-11-02.

Every row is synthetic and written for this tool; none comes from a corpus, a chat or a model. Writes into fixtures/:
  positive4.jsonl     4 valid single-turn rows (zh short, zh longer, ja, en): train split smaller than one global batch
  positive8.jsonl     8 valid rows: exactly one global batch
  negative-*.jsonl    one row per refusal the static checks must catch (see EXPECTED below)
  overlength.jsonl    1 valid-shape row far over 2048 tokens: only the target-run encoder can refuse it
and a ReceiverPreflightManifest/0.1 for each (no token counts: they need the real tokenizer), plus expected.json.
Deterministic: re-running reproduces the same bytes.
usage: make_fixtures.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from receiver_preflight import MANIFEST_VERSION, canonical, sha256  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def pair(user, assistant):
    return {"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]}


POSITIVE = [
    pair("在干嘛", "刚吃完饭，躺着呢。你呢？"),
    pair("今天把那篇论文的第三节看完了，方法部分比想象中难，尤其是那个变分下界的推导。",
         "能看完就很不错了。变分下界那段我也觉得绕：关键是先把对数似然拆成 KL 项加下界，再说明 KL 非负。"
         "你卡在哪一步？要不要一起从拆分那一行开始捋？\n\n要是今天太累，明天再看也行。"),
    pair("今日は寒いね。", "うん、急に冷えたね。あったかいもの飲んだ？"),
    pair("Did you sleep well?", "Mostly, yes. Woke up once around four, but drifted off again. You?"),
]
EXTRA = [
    pair("周末去哪了？", "哪也没去，在家把书架整理了一遍。"),
    pair("推荐一首歌吧", "最近老听一首很安静的钢琴曲，适合晚上。要我把名字发你吗？"),
    pair("What are you reading?", "A short book on how bridges are designed. Oddly soothing."),
    pair("明日の予定は？", "特にないよ。のんびりするつもり。"),
]

# Raw lines for refusals that a JSON object cannot express (duplicate keys, invalid escapes, non-canonical order).
NEGATIVE_RAW = {
    "duplicate-key": '{"messages":[{"content":"在吗","content":"在吗？","role":"user"},{"content":"在。","role":"assistant"}]}',
    "lone-surrogate": '{"messages":[{"content":"\\ud800","role":"user"},{"content":"嗯？","role":"assistant"}]}',
    "not-canonical": '{"messages": [{"role": "user", "content": "在吗"}, {"role": "assistant", "content": "在。"}]}',
}
NEGATIVE = {
    "system": {"messages": [{"role": "system", "content": "你是朋友。"}, {"role": "user", "content": "在吗"},
                            {"role": "assistant", "content": "在。"}]},
    "multi-turn": {"messages": [{"role": "user", "content": "在吗"}, {"role": "assistant", "content": "在。"},
                                {"role": "user", "content": "干嘛呢"}, {"role": "assistant", "content": "发呆。"}]},
    "train-field": {"messages": [{"role": "user", "content": "在吗"},
                                 {"role": "assistant", "content": "在。", "train": True}]},
    "reasoning-field": {"messages": [{"role": "user", "content": "在吗"},
                                     {"role": "assistant", "content": "在。", "reasoning": "想一想"}]},
    "extra-key": {"messages": [{"role": "user", "content": "在吗", "name": "x"}, {"role": "assistant", "content": "在。"}]},
    "role-order": {"messages": [{"role": "assistant", "content": "在。"}, {"role": "user", "content": "在吗"}]},
    "whitespace-only": pair("在吗", " \n　 "),
    "control-character": pair("在吗\u0007", "在。"),
    "reserved-im-end": pair("在吗<|im_end|>", "在。"),
    "reserved-think": pair("在吗", "<think>嗯</think>在。"),
    "user-bytes": pair("啊" * 683, "嗯。"),
    "row-shape": {"messages": [{"role": "user", "content": "在吗"}, {"role": "assistant", "content": "在。"}], "id": 1},
}
EXPECTED_CODES = {
    "duplicate-key": ["DUPLICATE_KEY"], "lone-surrogate": ["INVALID_UNICODE"], "not-canonical": ["LINE_NOT_CANONICAL"],
    "system": ["MULTI_TURN", "SYSTEM_ROLE"], "multi-turn": ["MULTI_TURN"], "train-field": ["TRAIN_FIELD"],
    "reasoning-field": ["REASONING_FIELD"], "extra-key": ["EXTRA_KEY"], "role-order": ["ROLE_ORDER"],
    "whitespace-only": ["WHITESPACE_ONLY"], "control-character": ["CONTROL_CHARACTER"],
    "reserved-im-end": ["RESERVED_STRING"], "reserved-think": ["RESERVED_STRING"], "user-bytes": ["CONTENT_BYTES"],
    "row-shape": ["ROW_SHAPE"],
}
def overlength_answer():
    """3,900 pseudo-random digits separated by spaces: at least one token per digit, so far over the 2,048-token gate,
    while staying under the 8,192-byte answer limit, so only the encoder can refuse it."""
    x, digits = 12345, []
    for _ in range(3900):
        x = (1103515245 * x + 12345) % 2 ** 31
        digits.append(str(x % 10))
    return "记一下这串数：" + " ".join(digits)


def write(name, lines, split="train"):
    data = "".join(line + "\n" for line in lines).encode("utf-8")
    with open(os.path.join(OUT, name + ".jsonl"), "wb") as f:
        f.write(data)
    manifest = {"version": MANIFEST_VERSION, "source": {"kind": "SYNTHETIC_FIXTURE", "binding": name},
                "split": split, "file": {"bytes": len(data), "sha256": sha256(data), "rows": len(lines)},
                "rows": [{"line": k, "messagesDigest": sha256(line.encode("utf-8"))} for k, line in enumerate(lines)]}
    with open(os.path.join(OUT, name + ".manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        f.write(canonical(manifest) + "\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    write("positive4", [canonical(r) for r in POSITIVE])
    write("positive8", [canonical(r) for r in POSITIVE + EXTRA])
    for name, row in NEGATIVE.items():
        write("negative-" + name, [canonical(row)])
    for name, line in NEGATIVE_RAW.items():
        write("negative-" + name, [line])
    long_answer = overlength_answer()
    assert len(long_answer.encode("utf-8")) <= 8192
    write("overlength", [canonical(pair("把这串数原样念一遍", long_answer))])
    expected = {
        "positive4": {"static": "STATIC_ONLY", "target": "FIXTURE_BATCH_INSUFFICIENT", "targetExit": 3},
        "positive8": {"static": "STATIC_ONLY", "target": "FIXTURE_ACCEPTS", "targetExit": 0},
        "overlength": {"static": "STATIC_ONLY", "target": "FIXTURE_REJECTED", "targetExit": 1,
                       "targetCodes": ["OVER_GATE or RECEIVER_SKIPPED_ROW (the reader skips rows over 2048 tokens)"]},
        **{"negative-" + k: {"static": "REJECTED", "codes": v, "targetExit": 1} for k, v in EXPECTED_CODES.items()},
    }
    with open(os.path.join(OUT, "expected.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(expected, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(len(expected), "fixtures written to", os.path.basename(OUT))


if __name__ == "__main__":
    main()
