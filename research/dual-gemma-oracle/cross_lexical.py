"""Rebuild the prospective token hashes from the official template and the twelve original public receiver records."""
import argparse
import json
import struct
import hashlib
from pathlib import Path
from zipfile import ZipFile

from cross_panel import FIT12, TEACHERS, TRAIN, donor_text, question
from fixed_o300_records import require, sha, verified, write
from receiver_order_data import utf8_sha

PROVENANCE = "a3650849bcbde612dd1e25a29da56a0de700a0b14ca3b72daf81a083ddd43856"
A, B, IMAGE, BOI, EOI = 236776, 236799, 258880, 255999, 258882


def ids_hash(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def rebuild(assets, train, registration):
    import torch
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from tokenizers import Tokenizer
    provenance = verified(assets / "cache-provenance.json", PROVENANCE)
    transfer = verified(assets / "original-transfer.json", provenance["transfer_sha256"])
    keys = verified(registration, FIT12)["pairs"]
    require(provenance["selection_sha256"] == FIT12 and transfer["pairs"] == keys and sha(train) == TRAIN,
            "different original fit return or archive")
    for name, digest in provenance["tokenizer_assets"].items():
        require(sha(assets / "tokenizer" / name) == digest, "different official tokenizer asset")
    tokenizer = Tokenizer.from_file(str(assets / "tokenizer/tokenizer.json"))
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    template = env.from_string((assets / "tokenizer/chat_template.jinja").read_text(encoding="utf-8"))
    def render_ids(text, image):
        parts = ([{"type": "image"}] if image else []) + [{"type": "text", "text": text}]
        rendered = template.render(messages=[{"role": "user", "content": parts}], bos_token="<bos>",
                                   enable_thinking=False, add_generation_prompt=True)
        ids = tokenizer.encode(rendered, add_special_tokens=False).ids
        require(ids.count(IMAGE) == int(image), "wrong image marker count")
        for ch, letter in (("A", A), ("B", B)):
            require(tokenizer.encode(rendered + ch, add_special_tokens=False).ids == ids + [letter],
                    "contextual A/B candidate changed")
        return ids, utf8_sha(rendered)
    with ZipFile(train) as z:
        raw = {r["pair"]: r for r in json.loads(z.read("pairs.json"))}
    result = {}
    for key in keys:
        path = assets / "receiver" / (key + ".pt")
        require(sha(path) == transfer["files"]["materials/receiver/" + path.name][1] == provenance["receiver"][key],
                "different enrolled physical input record")
        case = torch.load(path, weights_only=True, map_location="cpu")
        row = raw[key]
        require(case["pair"] == key and case["events"] == [m["event"] for m in row["members"]]
                and case["targets"] == [m["target"] for m in row["members"]], "registered members changed")
        receiver = {}
        for mode in ("original", "reversed"):
            ids, rendered = render_ids(question(row, mode), False)
            if mode == "original":
                require(case["ids"].tolist() == [ids] and ids_hash(ids) == case["question_trace"]["expanded_ids_sha256"]
                        == case["question_trace"]["lexical_sha256"], "different original blind input")
            receiver[mode] = {"lexical_sha256": ids_hash(ids), "rendered_sha256": rendered}
        teachers = []
        for member, old in zip(row["members"], case["donor_trace"], strict=True):
            modes = {}
            for mode in TEACHERS:
                ids, rendered = render_ids(donor_text(row, member, mode), True)
                pos = ids.index(IMAGE)
                expanded = ids[:pos] + [BOI] + [IMAGE] * len(old["image_rows"]) + [EOI] + ids[pos + 1:]
                if mode == "original":
                    require(ids_hash(ids) == old["lexical_sha256"] and ids_hash(expanded) == old["expanded_ids_sha256"],
                            "different original native teacher tokens")
                modes[mode] = {"lexical_sha256": ids_hash(ids), "rendered_sha256": rendered,
                               "expanded_ids_sha256": ids_hash(expanded)}
            teachers.append(modes)
        result[key] = {"receiver": receiver, "teachers": teachers}
    return {"format": "galatea.o300.fit12.expected-tokens.v1", "fit12_sha256": FIT12,
            "provenance_sha256": PROVENANCE, "tokenizer_assets": provenance["tokenizer_assets"], "pairs": result}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("assets", "train", "registration", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    write(args.out, rebuild(args.assets, args.train, args.registration))
