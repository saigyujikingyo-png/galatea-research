"""Build the ordered prospective panel with the frozen Gemma renderer and tokenizer."""
import argparse
import hashlib
import io
import json
import struct
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PANEL = "ordinary-k20-prospective-01"
REVISION = "a19cfe00be84568a6867111c9a68c9c44fdcffe6"
TOKENIZER = "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f"
TEMPLATE = "94899c0f917d93f6fe81c95744d1e8ddab2d21d39228d2e4aec1fb2a25bff413"
PARENT = "b55d69cb14d0ef61c8d6dfaa0a9e88cbf45223fdbae40b86e108cbbfa79d6fce"
ARMS = ("native_1", "native_2", "ring_0", "ring_1", "ring_16")
SOURCES = ("CAPSULE.md", "CONTRACT.md", "prompts.jsonl", "ring.jsonl", "register.py",
           "read.py", "check_sources.py", "exclusions.json")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def digest(data):
    return {"bytes": len(data), "sha256": sha(data)}


def jsonl(rows):
    return b"".join(canonical(row) for row in rows)


def records(name):
    return [json.loads(line) for line in (ROOT / name).read_bytes().splitlines()]


def archive(members):
    memory = io.BytesIO()
    with zipfile.ZipFile(memory, "w") as z:
        for name, data in sorted(members.items()):
            item = zipfile.ZipInfo(name, (2026, 12, 2, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            z.writestr(item, data, compresslevel=9)
    return memory.getvalue()


def prepare(assets):
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerFast

    tokenizer_path = assets / "tokenizer.json"
    template_path = assets / "chat_template.jinja"
    if sha(tokenizer_path.read_bytes()) != TOKENIZER or sha(template_path.read_bytes()) != TEMPLATE:
        raise ValueError("different Gemma tokenizer or chat template")
    template_text = template_path.read_text(encoding="utf8")
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=["jinja2.ext.loopcontrols"])
    template = env.from_string(template_text)
    native = Tokenizer.from_file(str(tokenizer_path))
    fast = PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_path), bos_token="<bos>",
                                  chat_template=template_text)
    if native.get_vocab_size() != 262144 or native.token_to_id("<bos>") != 2:
        raise ValueError("unexpected tokenizer vocabulary")

    words = records("prompts.jsonl")
    if ([r["index"] for r in words] != list(range(1, 21))
            or len({r["name"] for r in words}) != 20 or len({r["prompt"] for r in words}) != 20
            or Counter(r["language"] for r in words) != {"zh":8, "ja":6, "en":6}):
        raise ValueError("panel inventory mismatch")
    inputs = []
    for row in words:
        qid = f"prospective-k20-{row['index']:02d}"
        if row["qid"] != qid or set(row) != {"qid", "index", "name", "language", "prompt"}:
            raise ValueError("different source record")
        messages = [{"role":"user", "content":row["prompt"]}]
        options = dict(add_generation_prompt=True, enable_thinking=False)
        rendered = template.render(messages=messages, bos_token="<bos>", **options)
        ids = native.encode(rendered, add_special_tokens=False).ids
        hf_ids = fast.apply_chat_template(messages, tokenize=True, return_dict=False, **options)
        if rendered != fast.apply_chat_template(messages, tokenize=False, **options) or ids != list(hf_ids):
            raise ValueError("native renderer and tokenizer replay disagree")
        if ids.count(2) != 1 or ids[0] != 2:
            raise ValueError("unexpected BOS placement")
        inputs.append(dict(qid=qid, index=row["index"], prompt_sha256=sha(row["prompt"].encode()),
                           rendered=rendered, rendered_sha256=sha(rendered.encode()), tokens=len(ids),
                           input_ids=ids, input_ids_sha256=sha(struct.pack(f"<{len(ids)}I", *ids))))

    ring = records("ring.jsonl")
    if ([r["index"] for r in ring] != list(range(1, 17)) or len({r["source_id"] for r in ring}) != 16
            or len({r["content"] for r in ring}) != 16 or any(r["version"] != 1 for r in ring)):
        raise ValueError("wrong neutral ring membership")
    return words, inputs, [dict(**r, content_sha256=sha(r["content"].encode())) for r in ring]


def build(assets, dest):
    if sha((ROOT.parent / "REGISTRATION.json").read_bytes()) != PARENT:
        raise ValueError("historical registration changed")
    source_sha = sha((ROOT / "prompts.jsonl").read_bytes())
    exclusions = json.loads((ROOT / "exclusions.json").read_bytes())
    if exclusions["panel_source_sha256"] != source_sha:
        raise ValueError("source screen belongs to different prompts")
    words, inputs, ring = prepare(assets)
    roster = []
    for word, physical in zip(words, inputs):
        item = {k:word[k] for k in ("qid", "index", "language", "name")}
        item.update({k:physical[k] for k in ("prompt_sha256", "rendered_sha256", "tokens", "input_ids_sha256")})
        roster.append(item)
    input_bytes = jsonl(inputs)
    ring_bytes = jsonl(ring)
    identity = dict(panel=PANEL, revision=REVISION, tokenizer_sha256=TOKENIZER, template_sha256=TEMPLATE,
                    prompt_order_sha256=sha(canonical([r["qid"] for r in roster])),
                    ordered_inputs_sha256=sha(input_bytes), ring_sources_sha256=sha(ring_bytes),
                    ring_source_order=[r["source_id"] for r in ring], arms=list(ARMS))
    device = archive({"INPUT.json":canonical(identity), "inputs.jsonl":input_bytes, "ring.jsonl":ring_bytes})
    capsule = archive({name:(ROOT/name).read_bytes() for name in ("CAPSULE.md", "prompts.jsonl")})
    artifacts = {"a5-prospective-01-device.zip":device, "a5-prospective-01-source-capsule.zip":capsule}
    reg = dict(**identity, registered=roster, prompts_source_sha256=source_sha,
               historical_registration_sha256=PARENT,
               historical_board_commit="5a68cc07ea03b8fe594eca7cee4d850082d34c2d",
               reader_base_commit="31e22cfa5ed206b2e156fd2f28e98d3526336757", governance_comment=7334115414,
               scope="prospective only; one independent unit per prompt, 20 per arm",
               archive_files={k:digest(v) for k,v in artifacts.items()},
               files={name:digest((ROOT/name).read_bytes()) for name in SOURCES},
               shared_reader={name:digest((ROOT.parent/"offline"/name).read_bytes())
                              for name in ("drift.py", "latency.py")})
    dest.mkdir(exist_ok=False)
    for name, data in {**artifacts, "REGISTRATION.json":canonical(reg)}.items():
        (dest / name).write_bytes(data)
    return reg


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.assets, args.out)
    print(json.dumps(result["archive_files"], sort_keys=True))
