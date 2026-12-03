"""Replay the public fit12 experiment only. Hashes refer to its already returned physical sample."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import sys

import torch

from target_readout import O300, TRAIN_CODE, canonical, digest, require, signed_json, tensor_hash


RIGHTS = "134d714e339fb788be0377143331c38ade822fbf00e1b5417e0fe016d6c5c63c"
NATIVE = "bdbef30f54d16465b18605b34852bc8ff99bc9583c95fdbda695ba93a0b16177"
SHADOW = "4ca71c2c853e584599645b0707aaad93831e8d97153d819b7ac8f41364054801"
CHECKPOINTS = {"task":"3ec1529e513e6d2b996af71b94e8ed968b859e93471824f11e657f0445fee048",
               "task_dense":"7b19730050d2774953cc1ddf38e77b76c9ee6cad553220a53c1eed0f98c44b84"}


def read_tensor(path, expected):
    contents = path.read_bytes()
    require(digest(contents) == expected, "different physical array")
    return torch.load(io.BytesIO(contents), map_location="cpu", weights_only=True)


def audit(args):
    from sender_module import EventSender, RightEvent, SenderOptions
    from sender_warmup import SharedSender

    captures = signed_json((args.native/"complete.json").read_bytes(), NATIVE)
    rights = signed_json((args.rights/"complete.json").read_bytes(), RIGHTS)
    shadow = signed_json(args.shadow.read_bytes(), SHADOW)
    by_event = {row["event"]:row for row in captures["rows"]}
    require(captures["role"] == "source" and captures["backend"] == "vllm-modelopt" and
            captures["run"] == rights["run"] and rights["import_sha256"] == NATIVE and
            rights["split"] == "fit" and rights["fixture"] is False and
            len(by_event) == len(captures["rows"]) == 24 and set(by_event) == set(rights["events"]),
            "wrong native sample")
    models, refs, wires, rows = {}, {}, {}, {}
    for arm, expected in CHECKPOINTS.items():
        train_sha = shadow["sources"][arm]
        cold_sha = shadow["sources"]["task_cold" if arm == "task" else "dense_cold"]
        tr = signed_json((args.results/arm/"complete.json").read_bytes(), train_sha)
        cold = signed_json((args.results/(arm+"-cold")/"complete.json").read_bytes(), cold_sha)
        cp = read_tensor(args.results/arm/"step-000002.pt", expected)
        state = cp["sender"]
        require(tr["checkpoint_sha256"] == expected and tr["condition"] == arm and tr["panel"] == "twelve"
                and tr["last_step"] == cp["step"] == 2 and tr["status"] == cp["status"] == "SEGMENT_COMPLETE"
                and cp["binding"] == tr["binding"] and tr["source_id"] == TRAIN_CODE and
                tr["o_sha256"] == O300 and tr["receiver_updates"] == tr["backbone_updates"] == 0,
                "different two-step shadow")
        actual = {k:tensor_hash(v) for k,v in state.items()}
        require(actual == cp["parameter_sha256"] and canonical(actual) == tr["sender_sha256"] and
                cp["step_receipts"] == tr["steps"] and cold["all_bitwise"] is True and cold["step"] == 2 and
                cold["parent_sha256"] == train_sha and cold["run"] == tr["run"] and
                cold["condition"] == arm and cold["expected"] == cold["observed"] == cp["witness"],
                "original cold or state differs")
        model = EventSender(SharedSender(state["base.center"],state["base.queries"].shape[1]),
                            SenderOptions(),trainable=False).eval()
        model.load_state_dict(state,strict=True)
        models[arm], refs[arm], wires[arm] = model, cold["observed"], {}

    members, uids = {}, set()
    for event, meta in rights["events"].items():
        physical = by_event[event]
        original = read_tensor(args.native/physical["file"], physical["sha256"])
        reduced = read_tensor(args.rights/("event-"+event+".pt"), meta["sha256"])
        require(original["row"] == {k:v for k,v in physical.items() if k not in ("file","sha256")}
                and physical["sha256"] == meta["source_sha256"] == reduced["source_sha256"]
                and physical["physical_uid"] == reduced["uid"] == meta["uid"]
                and reduced["uid"] not in uids and physical["pair"] == reduced["pair"] == meta["pair"]
                and reduced["member"] == meta["member"] and meta["member"] in (0,1)
                and reduced["event"] == physical["event"] == event
                and reduced["png_sha256"] == physical["png_sha256"]
                and reduced["rgb_sha256"] == physical["rgb_sha256"]
                and reduced["lexical_sha256"] == physical["lexical_ids_sha256"]
                and reduced["expanded_sha256"] == physical["expanded_ids_sha256"], "event / image / physical mapping")
        h, a, n = reduced["hidden"], original["actual"], physical["length"]
        require(h.shape == (n,2,2816) and h.dtype == torch.bfloat16 and torch.isfinite(h).all().item()
                and a["batch"]["uid"] == reduced["uid"] and a["batch"]["bounds"] == [0,n] and a["batch"]["computed"] == 0
                and physical["last_position"] == n-1 and torch.equal(a["position_ids"], torch.arange(n))
                and all(torch.equal(a["positions_"+str(layer)],a["position_ids"]) and
                        tensor_hash(a["layer_"+str(layer)]) == reduced["layers"][j] == meta["new_layers"][j] == tensor_hash(h[:,j])
                        for j,layer in enumerate((24,30))), "different native positions or arrays")
        uids.add(reduced["uid"])
        pair_members = members.setdefault(reduced["pair"],set())
        require(meta["member"] not in pair_members, "duplicate physical member")
        pair_members.add(meta["member"])
        right = RightEvent(event,physical["pair"],reduced["run"],reduced["uid"],reduced["source_sha256"],captures["revision"],h)
        for arm, model in models.items():
            wire, extra = model.encode(right)
            require(wire.shape == (8,2816) and wire.dtype == torch.bfloat16 and torch.isfinite(wire).all().item()
                    and extra is None, "sender wire")
            wires[arm][event]=wire.contiguous()
        rows[event] = {"tokens":n,"uid":physical["physical_uid"],"pair":physical["pair"],"member":meta["member"],
                       "png_sha256":physical["png_sha256"],"source_sha256":physical["sha256"],"layer_sha256":reduced["layers"],
                       "wire_sha256":{a:tensor_hash(w[event]) for a,w in wires.items()}}
    require(len(members)==12 and all(values == {0,1} for values in members.values()), "wrong physical pair count")
    summaries={}
    for arm, witness in refs.items():
        ids = witness["events"]
        w = torch.stack([wires[arm][e] for e in ids])
        summaries[arm]={"checkpoint_sha256":CHECKPOINTS[arm],"sender_state_sha256":canonical(
            {k:tensor_hash(v) for k,v in models[arm].state_dict().items()}),
            "encoded_events":len(wires[arm]),"wire_shape_per_event":[8,2816],"wire_dtype":"torch.bfloat16",
            "cold_events":len(ids),"cpu_pair_packed_wire_sha256":tensor_hash(w),
            "device_pair_packed_wire_sha256":witness["wires"]["sha256"],
            "cpu_packed_matches_device":tensor_hash(w)==witness["wires"]["sha256"],
            "cpu_member_wire_matches_backend_hashes":sum(tensor_hash(w[j])==x["wire_sha256"]
                    for j,x in enumerate(witness["matched"]["physical"])),
            "device_cold_logit_rows":{k:witness[k]["logits"] for k in ("matched","swapped","off","unrelated","zero")},
            "device_cold_has_logits_arrays":False}
    return {"schema":"galatea.public-panel.fit12-shadow-cpu.v1","status":"SENDER_BYTES_REPLAYED",
            "scope":"public fit only; two-step segment checkpoints","new_26b_model_requests":0,
            "native_events":len(rows),"native_pairs":len(members),"tokens":sum(r["tokens"] for r in rows.values()),
            "distinct_uids":len(uids),"native_stage1_model_revision":captures["revision"],"native_layers":[24,30],
            "native_rights_sha256":RIGHTS,"native_manifest_sha256":NATIVE,"paired_shadow_sha256":SHADOW,
            "o300_sha256":O300,"arms":summaries,
            "different_wires_between_arms":sum(r["wire_sha256"]["task"]!=r["wire_sha256"]["task_dense"] for r in rows.values()),
            "candidate_bound_receiver_calls_here":0,"full_vocab_matched_swapped_scoring_here":0,
            "full_vocab_anchor_kl_here":0,"events":rows,"torch":str(torch.__version__)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("channels","native","rights","shadow","results","out"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    sys.path.insert(0,str(args.channels.resolve(strict=True)))
    torch.set_num_threads(1)
    with torch.inference_mode():
        report=audit(args)
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(report,f,sort_keys=True,ensure_ascii=True,allow_nan=False,indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
