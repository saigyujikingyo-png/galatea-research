"""Rebuild event boundaries and transport sizes from the signed public CPU material."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import torch
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from pilot02 import build, digest, encoded

CONFIG = "4e379cc809c617a49179a49140f553a2d6a5ec538ed480832b0c54f6ace43d98"
FREEZE = "41a53f1af45bc351f47ff5b2ab83c3662b951d6af2e702dc9a86535baac5a987"
OLD_BOOK = "145e2fe176ec718bb99177397a0781f7e7ed874f2c9fc35b34e2a22fbbe4a7de"
NEW_BOOK = "8728f3c99f473066b0613ef0601d6354ff9877254fb0a105c78a3f5d0fddec6e"


def checked(path, sha):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"unexpected source {path.name}")
    return raw


def prefix_len(left, right):
    return next((i for i, (a,b) in enumerate(zip(left,right)) if a != b), min(len(left),len(right)))


def sizes(c, lengths):
    full = [i for i,v in enumerate(c["layer_types"],1) if v=="full_attention"]
    slide = [i for i,v in enumerate(c["layer_types"],1) if v=="sliding_attention"]
    if (full != [6,12,18,24,30] or len(slide)!=25 or not c["attention_k_eq_v"]
        or c["num_kv_shared_layers"]!=0 or c["sliding_window"]!=1024):
        raise ValueError("different Gemma geometry")
    g=c["num_global_key_value_heads"]*c["global_head_dim"]
    s=c["num_key_value_heads"]*c["head_dim"]
    units = dict(global_shared=len(full)*g, global_native_pair=2*len(full)*g,
                 all_native_pairs=2*(len(full)*g+len(slide)*s),
                 all_wire_global_factored=len(full)*g+2*len(slide)*s,
                 two_residuals=2*c["hidden_size"])
    return {n:{key:2*n*v for key,v in units.items()} for n in sorted(lengths)}


def read(config, base, freeze, builder, previous_book):
    cfg=json.loads(checked(config,CONFIG))["text_config"]
    old=json.loads(checked(base/"run-book.json",OLD_BOOK))["tokens"]
    frozen=json.loads(checked(freeze/"complete.json",FREEZE))
    new=build(builder,base,previous_book)
    if digest(encoded(new))!=NEW_BOOK:
        raise ValueError("different next pilot inputs")
    tok=Tokenizer.from_buffer(checked(base/"tokenizer/tokenizer.json",new["source_sha256"]["tokenizer.json"]))
    jinja=ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True,extensions=["jinja2.ext.loopcontrols"])
    template=jinja.from_string(checked(base/"tokenizer/chat_template.jinja",new["source_sha256"]["chat_template.jinja"]).decode())
    histories={}
    for row in new["rows"]:
        body="\n".join(row["body"].splitlines()[:8])
        event=(row["event"],row["order"])
        if event in histories:
            if histories[event][0]!=body:
                raise ValueError("history differs between displays")
            continue
        msg=[{"role":"user","content":[{"type":"image"},{"type":"text","text":body}]}]
        rendered=template.render(messages=msg,bos_token="<bos>",enable_thinking=False,add_generation_prompt=False)
        ids=tok.encode(rendered,add_special_tokens=False).ids
        if ids.count(258880)!=1: raise ValueError("one image marker required")
        i=ids.index(258880)
        ids[i:i+1]=[255999]+[258880]*256+[258882]
        histories[event]=(body,ids)
    result={}
    lengths=set()
    def record(row_id, rhs, joint):
        n=prefix_len(rhs,joint)
        start=rhs.index(255999)
        if len(rhs)!=391 or start!=4 or n<=rhs.index(258882) or n==len(rhs):
            raise ValueError("inspect changed boundary")
        usable=n-start
        lengths.update([len(rhs),n,usable])
        result[row_id]={"blind_n":len(rhs),"common_n":n,"preserve_self_n":start,"external_n":usable,
                        "end_exclusive":n,"suffix_n":len(joint)-n,
                        "equal_prefix_sha256":digest(encoded(rhs[:n]))}
    raw_keys={}
    for event,version in histories:
        if version!="original": continue
        data=frozen["events"][event]
        blob=checked(freeze/data["file"],data["sha256"])
        sample=torch.load(io.BytesIO(blob),map_location="cpu",weights_only=True)
        native=sample["native"]
        blind=histories[event,version][1]
        if native["embed_ids"].reshape(-1).tolist()!=blind or old["events"][event]["expanded_ids"]!=blind:
            raise ValueError("old Spark input IDs differ")
        raw_keys[event]=sorted(k for k in native if k.startswith("raw_kv_"))
        for k,row in old["direct"][event].items():
            record("r02/"+event+"/"+k,blind,row["expanded_ids"])
    for row in new["rows"]:
        record("pilot02/"+row["id"],histories[row["event"],row["order"]][1],row["expanded_ids"])
    if len(result)!=64 or len(raw_keys)!=4: raise ValueError("incomplete register")
    return {"schema":"galatea.nativekv.cpu-evidence.1","config_sha256":CONFIG,"r02_book_sha256":OLD_BOOK,
            "pilot02_book_sha256":NEW_BOOK,"r02_saved_global_raw_fields":raw_keys,
            "per_event_bf16_bytes":sizes(cfg,lengths),"case_count":len(result),"rows":result}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("config","base","freeze","builder","previous-book","out"):
        p.add_argument("--"+x,type=Path,required=True)
    a=p.parse_args()
    result=read(a.config,a.base,a.freeze,a.builder,a.previous_book)
    with a.out.open("xb") as f: f.write(encoded(result))
