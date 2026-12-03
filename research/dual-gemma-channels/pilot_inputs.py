"""Pinned six-pair pilot and the causal input contract used by both backends."""
import hashlib
import io
import json
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

REV = "a19cfe00be84568a6867111c9a68c9c44fdcffe6"
TRAIN = "948668c09c4cf91d3b14fbf76ea20a81f61b1e09e4788526a61ae2833948c59f"
PILOT = "d9bf9bfa46e5835e303c530fd76880c138626af66bc9e47690bb529421cc3ca4"
CHOICES = (236776, 236799)
IMAGE, BOI, EOI = 258880, 255999, 258882
ASSETS = {
    "config.json":"4e379cc809c617a49179a49140f553a2d6a5ec538ed480832b0c54f6ace43d98",
    "chat_template.jinja":"94899c0f917d93f6fe81c95744d1e8ddab2d21d39228d2e4aec1fb2a25bff413",
    "processor_config.json":"32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c",
    "tokenizer.json":"cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f",
    "tokenizer_config.json":"90c3a3ba5bf53818383a58e1a776cbcacd2a038d4812eaa373e1522f2d06f3df",
    "generation_config.json":"d4226bbe3117d2d253ba4609720ba82c6c4ce4627a9a6ae05387c78983ac03de",
    "hf_quant_config.json":"fca2ea21cded31e6cff2c56ee83a162dcd5d3ff292cbf2f6083702e9fc324454",
}
SHARDS = {
    "model-00001-of-00002.safetensors": "b5df31122600666617b05f9be2015552cd2edff401e86b1d99b9127efdc6d819",
    "model-00002-of-00002.safetensors": "ff11061ebf57327af4f1993ff758b0859d7746b0c03ca1b17ded7dec30410962",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def ids_sha(ids):
    return sha(struct.pack(f"<{len(ids)}I", *ids))


def inputs_identity(root, *, weights):
    root = Path(root).resolve(strict=True)
    expected = ASSETS | (SHARDS if weights else {})
    result = {}
    for name, expected_hash in expected.items():
        result[name] = file_sha(root / name)
        require(result[name] == expected_hash, f"incorrect official bytes in {name}")
    if weights:
        index = (root / "model.safetensors.index.json").read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(index)).encode() + b"\0" + index).hexdigest()
        require(blob == "00f1ef75fa9f4867a0cbd14a8c14f836b4c55b23", "incorrect shard index")
        require(set(json.loads(index)["weight_map"].values()) == set(SHARDS), "unexpected shard layout")
        result["model.safetensors.index.json"] = sha(index)
    # from_pretrained may prefer an added local template or tokenizer sidecar.
    relevant = {p.name for p in root.iterdir() if p.suffix in (".json",".jinja",".model",".safetensors",
                ".tiktoken",".py",".bin") or p.name in ("merges.txt","vocab.txt","additional_chat_templates","chat_templates")}
    relevant.discard("galatea-full-manifest-verified.json")  # owner inventory, outside the model loader ABI
    require(not relevant - set(result), f"unbound loader inputs: {sorted(relevant - set(result))}")
    return result


@dataclass
class Prompt:
    key: str
    kind: str
    pair: str | None
    event: str | None
    target: int | None
    rendered: str
    lexical: list
    image: Image.Image | None = None
    png_sha256: str | None = None
    rgb_sha256: str | None = None


def prepared(tokenizer, train, pilot):
    require(file_sha(train) == TRAIN and file_sha(pilot) == PILOT, "wrong public input or plan")
    plan = json.loads(Path(pilot).read_bytes())
    require(plan["revision"] == REV and plan["inputs_sha256"] == TRAIN, "pilot provenance")
    records = []
    def make(kind, key, content, generation, expected, *, pair=None, event=None, target=None,
             image=None, png=None, rgb=None):
        text = tokenizer.apply_chat_template([{"role":"user","content":content}], tokenize=False,
                                            enable_thinking=False, add_generation_prompt=generation)
        lex = tokenizer(text, add_special_tokens=False)["input_ids"]
        require(ids_sha(lex) == expected, f"{kind} render changed: {key}")
        require(lex.count(IMAGE) == int(image is not None), "lexical image marker")
        if kind in ("donor","question"):
            for choice, token in zip(("A","B"), CHOICES):
                require(tokenizer(text + choice, add_special_tokens=False)["input_ids"] == lex + [token],
                        f"contextual choice changed: {key}")
        records.append(Prompt(key,kind,pair,event,target,text,lex,image,png,rgb))
    with zipfile.ZipFile(train) as z:
        pairs = {p["pair"]:p for p in json.loads(z.read("pairs.json"))}
        anchors = {a["anchor"]:a for a in json.loads(z.read("anchors.json"))}
        for item in plan["rows"]:
            pid = item["pair"]
            pair = pairs[pid]
            require(tuple(item["choice_ids"]) == CHOICES and len(pair["members"]) == 2, "pair choices")
            require(sorted(m["target"] for m in pair["members"]) == [0,1], "member targets")
            question = f"{pair['left']}\nA. {pair['options'][0]}\nB. {pair['options'][1]}\n请只答 A 或 B。"
            make("question",pid,question,True,item["question_lexical_ids_sha256"],pair=pid)
            for original, signed in zip(pair["members"],item["members"],strict=True):
                eid, digest = original["event"], original["png_sha256"]
                require((eid,digest) == (signed["event"],signed["png_sha256"]), "event origin")
                png = z.read(original["image_file"])
                image = Image.open(io.BytesIO(png)).convert("RGB")
                require(sha(png) == digest and sha(image.tobytes()) == original["pixel_sha256"], "image provenance")
                for kind, generation, body in (("right",False,original["history"]),
                                               ("donor",True,original["history"]+"\n"+question)):
                    make(kind,eid,[{"type":"image"},{"type":"text","text":body}],generation,
                         signed[kind+"_lexical_ids_sha256"],pair=pid,event=eid,target=original["target"],
                         image=image,png=digest,rgb=original["pixel_sha256"])
        for signed in plan["anchors"]:
            key = signed["anchor"]
            make("anchor",key,anchors[key]["prompt"],True,signed["prompt_ids_sha256"])
    return records


def check_expansion(prompt, actual_ids):
    """Compare preserved surrounding text against the physically observed contiguous soft-image interval."""
    if prompt.image is None:
        require(actual_ids == prompt.lexical, f"blind text changed: {prompt.key}")
        return []
    ix = prompt.lexical.index(IMAGE)
    locations = [j for j,t in enumerate(actual_ids) if t == IMAGE]
    require(len(locations) > 1 and locations == list(range(ix+1,ix+1+len(locations))), "soft image rows")
    expected = prompt.lexical[:ix] + [BOI] + [IMAGE]*len(locations) + [EOI] + prompt.lexical[ix+1:]
    require(expected == actual_ids, "actual physical expansion changed non-image text or boundaries")
    return locations
