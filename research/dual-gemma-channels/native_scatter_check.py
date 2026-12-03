"""Reconstruct the model input from checkpoint word rows and the exact returned image embedding."""
import argparse
import json
from pathlib import Path

import torch

from native_pair_cache import NativePair, common, save_json
from pilot_inputs import IMAGE, SHARDS, file_sha, require
from pilot_worker import tensor_sha


def load_words(manifest_path, expected):
    require(file_sha(manifest_path) == expected, "changed word selection")
    meta = json.loads(manifest_path.read_bytes())
    ids = meta["sorted_token_ids"]
    require(meta["tensor"] == "model.language_model.embed_tokens.weight" and meta["dtype"] == "BF16"
            and meta["tensor_shape"] == [262144,2816] and meta["slice_shape"] == [len(ids),2816]
            and ids == sorted(set(ids)) and meta["shard_sha256_from_actual_native_load"] == SHARDS[meta["shard"]],
            "wrong checkpoint word tensor, datatype or selection")
    name=meta["file"]
    require(Path(name).name == name, "unexpected nested word archive")
    path=manifest_path.parent/name
    require(file_sha(path) == meta["sha256"] and path.stat().st_size==len(ids)*2816*2,"wrong word bytes")
    values=torch.frombuffer(bytearray(path.read_bytes()),dtype=torch.bfloat16).reshape(len(ids),2816)
    require([tensor_sha(row) for row in values] == meta["per_row_sha256"],"word row order changed")
    return dict(zip(ids,values,strict=True))


def reconstruct(words, ids, encoded, width=2816):
    image=ids==IMAGE
    base=torch.empty((ids.numel(),width),dtype=torch.bfloat16)
    if (~image).any():
        # vLLM Gemma4Model.normalizer is constructed in the model dtype.
        base[~image]=torch.stack([words[i] for i in ids[~image].tolist()])*torch.tensor(width**.5,dtype=torch.bfloat16)
    if image.any():
        require(encoded is not None and encoded.shape == (int(image.sum()),width) and encoded.dtype==base.dtype,
                "wrong projected native image")
        base[image]=encoded
    else:
        require(encoded is None,"image supplied on the blind question")
    return base.contiguous()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    common(ap)
    ap.add_argument("--words",type=Path,required=True)
    ap.add_argument("--words-sha256",required=True)
    args=ap.parse_args()
    torch.set_num_threads(1)
    pair=NativePair(args)
    words=load_words(args.words,args.words_sha256)
    args.out.mkdir(parents=True,exist_ok=False)
    actual_keys={v for obj in pair.rows.values() for v in obj["actual"]["embed_ids"].tolist() if v!=IMAGE}
    require(actual_keys==words.keys(),"different actual word denominator")
    rows=[]
    for key,obj in pair.rows.items():
        a=obj["actual"]
        ids=a["embed_ids"]
        digest=tensor_sha(reconstruct(words,ids,a.get("encoded_image")))
        row=dict(kind=key[0],key=key[1],uid=pair.origins[key]["uid"],origin_sha256=pair.origins[key]["file_sha256"],
                 physical_tokens=len(ids),image_tokens=int((ids==IMAGE).sum()),
                 computed=digest,returned=a["embeddings_sha256"],equal=digest==a["embeddings_sha256"])
        if key[0]!="question":
            other=pair.events[1-pair.events.index(key[1])]
            other_image=pair.rows[key[0],other]["actual"]["encoded_image"]
            row["other_event_matches"]=tensor_sha(reconstruct(words,ids,other_image))==row["returned"]
        rows.append(row)
    ok=all(r["equal"] and not r.get("other_event_matches",False) for r in rows)
    save_json(args.out/"complete.json",dict(passed=ok,run=pair.run,pair=args.pair,word_manifest_sha256=args.words_sha256,
              unique_checkpoint_rows=len(words),rows=rows,original_model_calls=0))
    if not ok:
        raise SystemExit(1)


if __name__=="__main__":
    main()
