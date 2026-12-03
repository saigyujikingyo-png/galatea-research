"""Use a signed native same-pair capture as the sender and teacher for a blind differentiable receiver."""
import argparse
import json
from pathlib import Path

import torch

from campaign_cache import read_sender
from campaign_plan import REAL_SENDER, TRAIN, raw_index
from native_alignment import panel, read_manifest, read_row, rows_by_case
from pilot_inputs import ASSETS, CHOICES, PILOT, REV, SHARDS, file_sha, require
from pilot_worker import tensor_sha


def save_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


class NativePair:
    def __init__(self, args):
        require(file_sha(args.pilot) == PILOT, "unsigned pilot")
        plan = json.loads(args.pilot.read_bytes())
        selected = next(p for p in plan["rows"] if p["pair"] == args.pair)
        self.pair = raw_index(args.train, TRAIN)[0][args.pair]
        require([m["event"] for m in self.pair["members"]] == [m["event"] for m in selected["members"]], "physical member order differs")
        self.rows, self.origins = {}, {}
        self.run = None
        for role, folder, signature in (
            ("source", args.source, args.source_sha256),
            ("receiver", args.receiver, args.receiver_sha256),
        ):
            m = read_manifest(folder, signature)
            require(m["status"] == "COMPLETE" and m["role"] == role and m["backend"] == "vllm-modelopt",
                    "requires an actual completed native role")
            require(all(m["verified_model_files"].get(k) == v for k, v in (ASSETS | SHARDS).items()),
                    "incompatible frozen model or tokenizer")
            require(self.run is None or self.run == m["run"], "native roles are from different runs")
            self.run = m["run"]
            expected = panel(plan, role)
            index = rows_by_case(m, expected)
            chosen = [(("right" if role == "source" else "donor"), x["event"]) for x in self.pair["members"]]
            if role == "receiver":
                chosen.append(("question", self.pair["pair"]))
            for kind, key in chosen:
                desc = index[kind, key]
                obj = read_row(folder, desc, expected[kind, key], m["backend"], width=2816)
                member = next((x for x in self.pair["members"] if x["event"] == key), None)
                expected_target = member["target"] if member is not None else None
                require(obj["row"]["target"] == expected_target and obj["row"]["pair"] == args.pair,
                        "native physical member or target differs")
                if member:
                    require(obj["row"]["rgb_sha256"] == member["pixel_sha256"] and obj["row"]["png_sha256"] == member["png_sha256"], "native RGB/PNG identity differs")
                self.rows[kind, key] = obj
                self.origins[kind, key] = dict(role=role,manifest_sha256=signature,file_sha256=desc["sha256"],
                                               uid=obj["row"]["physical_uid"],file=desc["file"])
        self.events = [m["event"] for m in self.pair["members"]]
        for e in self.events:
            right, donor = (self.rows[k,e] for k in ("right","donor"))
            require(right["row"]["rgb_sha256"] == donor["row"]["rgb_sha256"] and
                    right["actual"]["pixels"] == donor["actual"]["pixels"] and
                    torch.equal(right["actual"]["patch_positions"],donor["actual"]["patch_positions"]),
                    "same event has different physical pixels")


def common(p):
    p.add_argument("--pilot",type=Path,required=True)
    p.add_argument("--train",type=Path,required=True)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--source-sha256",required=True)
    p.add_argument("--receiver",type=Path,required=True)
    p.add_argument("--receiver-sha256",required=True)
    p.add_argument("--pair",required=True)
    p.add_argument("--out",type=Path,required=True)


def canonical_payload(pair, sender_path, sender_sha):
    require(sender_sha == REAL_SENDER, "expected the registered common sender")
    sender, scale = read_sender(sender_path, {"sender_sha256":sender_sha})
    art = torch.load(sender_path, weights_only=True, map_location="cpu")
    require(art["input_backend"]=="vllm-modelopt" and len(art["capture_hashes"])==2,
            "common sender lacks native training provenance")
    wires, teachers, scores, donors = [], [], [], []
    for event in pair.events:
        r, d = (pair.rows[k,event]["actual"] for k in ("right","donor"))
        # The common sender pools across every original token. Teachers contribute only their last logical question row.
        all_tokens = torch.stack([r["layer_24"],r["layer_30"]], dim=1)
        wires.append(sender(all_tokens))
        teachers.append(torch.stack([d["layer_24"][-1],d["layer_30"][-1]]))
        donors.append(d["native_logits"][0].detach().clone())
        scores.append(donors[-1][list(CHOICES)])
    q = pair.rows["question",pair.pair["pair"]]
    return {"native_run":pair.run,"pair":pair.pair["pair"],"events":pair.events,
            "targets":[x["target"] for x in pair.pair["members"]],"wire":torch.stack(wires).detach().contiguous(),
            "teacher_h":torch.stack(teachers).detach().contiguous(),"donor_logits":torch.stack(donors),
            "donor_scores":torch.stack(scores),"question_logits":q["actual"]["native_logits"],
            "question_ids":q["actual"]["embed_ids"].long()[None],"question_rendered":q["rendered"],
            "sender_fit_sha256":sender_sha,"sender_fit_native_manifests":art["capture_hashes"],
            "teacher_layer_scale":scale,"origins":[{"kind":k,"key":e,**v} for (k,e),v in pair.origins.items()]}


def materialize(args):
    torch.set_num_threads(1)
    pair = NativePair(args)
    with torch.inference_mode():
        payload=canonical_payload(pair,args.sender,args.sender_sha256)
    args.out.mkdir(parents=True,exist_ok=False)
    out=args.out/"native-cache.pt"
    with out.open("xb") as f:
        torch.save(payload,f)
    report={k:v for k,v in payload.items() if not isinstance(v,torch.Tensor) and k!="question_rendered"}
    report.update(revision=REV,native_cache_sha256=file_sha(out),shape=list(payload["wire"].shape),
                  target_logits=payload["donor_scores"].float().tolist(),
                  wire_sha256=[tensor_sha(x) for x in payload["wire"]],
                  teacher_h_sha256=[tensor_sha(x) for x in payload["teacher_h"]],
                  answer_ids=list(CHOICES),question_input_sha256=tensor_sha(payload["question_ids"]),
                  images={e:{"source":tensor_sha(pair.rows["right",e]["actual"]["encoded_image"]),
                               "donor":tensor_sha(pair.rows["donor",e]["actual"]["encoded_image"])}
                          for e in pair.events},actual_native_rows=5,model_forwards=0)
    save_json(args.out/"complete.json",report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    common(parser)
    parser.add_argument("--sender",type=Path,required=True)
    parser.add_argument("--sender-sha256",required=True)
    materialize(parser.parse_args())
