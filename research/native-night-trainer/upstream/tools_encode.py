"""Experiment harness (not project code): experiment 10 encoding of tool-use trajectories for the experimenter's QLoRA
trainer (2026-11-03).

Steps: every assistant message of an exported trajectory becomes one training row whose last message is the target and
whose history is what the student saw when it produced that message during collection: earlier assistant messages carry
their tool calls and text but no reasoning (the runner did not send reasoning back), tool results stay as observations.
Encoding: prompt = chat template of the history with the record's tools and a generation prompt (thinking on when the
target has reasoning); target = what the template appends for the target message (reasoning_content for D-full), cut
after "<|im_end|>". Tool-call arguments are parsed from JSON strings into dicts first, as vLLM does for chat templates.
Only target tokens carry labels.
"""
import copy
import json


def _clean(m, keep_reasoning):
    m2 = {k: v for k, v in m.items() if k not in ("loss", "train", "reasoning", "_reasoning")}
    if m.get("tool_calls"):
        calls = []
        for c in m["tool_calls"]:
            c2 = copy.deepcopy(c)
            fn = c2.get("function", c2)
            if isinstance(fn.get("arguments"), str):
                fn["arguments"] = json.loads(fn["arguments"])
            calls.append(c2)
        m2["tool_calls"] = calls
    if keep_reasoning and m.get("reasoning"):
        m2["reasoning_content"] = m["reasoning"].strip() + "\n"
    return m2


def step_rows(rec):
    """One row per assistant message: history (no reasoning) + that message (reasoning kept if present)."""
    msgs = rec["messages"]
    rows = []
    for k, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        hist = [{kk: vv for kk, vv in x.items() if kk != "reasoning"} for x in msgs[:k]]
        rows.append({"id": f"{rec['id']}-a{k}", "src": rec["id"], "tool": rec.get("tool"), "type": rec.get("type"),
                     "lang": rec.get("lang"), "tools": rec.get("tools"), "messages": hist + [m]})
    return rows


def encode_text(tok, row):
    """Returns (prompt_text, target_text). Raises AssertionError when the template does not extend the prompt."""
    msgs, tools = row["messages"], row.get("tools") or None
    tgt = msgs[-1]
    assert tgt["role"] == "assistant"
    think = bool(tgt.get("reasoning"))
    hist = [_clean(m, False) for m in msgs[:-1]]
    prompt = tok.apply_chat_template(hist, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=think)
    full = tok.apply_chat_template(hist + [_clean(tgt, True)], tools=tools, tokenize=False, add_generation_prompt=False,
                                   enable_thinking=think)
    assert full.startswith(prompt), "template does not extend the prompt"
    target = full[len(prompt):]
    assert target.endswith("<|im_end|>\n"), "target does not end with <|im_end|>"
    return prompt, target[:-1]


def encode_ids(tok, row):
    prompt, target = encode_text(tok, row)
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    t = tok(target, add_special_tokens=False)["input_ids"]
    return p + t, [-100] * len(p) + t
