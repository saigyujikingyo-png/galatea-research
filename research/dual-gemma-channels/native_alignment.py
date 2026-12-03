"""Compare a native Gemma pilot with its unbridged training forward on the same physical inputs."""
import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from pilot_inputs import ASSETS, CHOICES, IMAGE, PILOT, REV, SHARDS, TRAIN, file_sha, ids_sha, require
from pilot_worker import same, tensor_sha


def read_manifest(root, digest):
    path = root / "complete.json"
    require(file_sha(path) == digest, f"wrong role manifest in {root}")
    data = json.loads(path.read_bytes())
    require(data["inputs_sha256"] == TRAIN and data["pilot_sha256"] == PILOT, "different input panel")
    require(data.get("revision", data.get("asset_revision")) == REV, "different model revision")
    return data


def panel(plan, role):
    keys = {}
    for pair in plan["rows"]:
        pid = pair["pair"]
        require(pair["choice_ids"] == list(CHOICES), "different candidate order")
        if role == "receiver":
            keys["question", pid] = (pid, None, pair["question_lexical_ids_sha256"], None)
        for member in pair["members"]:
            eid = member["event"]
            kind = "right" if role == "source" else "donor"
            keys[kind, eid] = (pid, eid, member[kind + "_lexical_ids_sha256"], member["png_sha256"])
    if role == "receiver":
        for item in plan["anchors"]:
            keys["anchor", item["anchor"]] = (None, None, item["prompt_ids_sha256"], None)
    return keys


def rows_by_case(manifest, expected):
    result = {(row["kind"], row["key"]): row for row in manifest["rows"]}
    require(len(result) == len(manifest["rows"]) and set(result) == set(expected), "incomplete or duplicate panel")
    require(len({r["physical_uid"] for r in result.values()}) == len(result), "reused physical UID")
    return result


def read_row(root, desc, identity, backend, width):
    kind, key = desc["kind"], desc["key"]
    name = f"{kind}-{key}.pt"
    require(desc["file"] == name and file_sha(root / name) == desc["sha256"], f"wrong file for {name}")
    raw = torch.load(root / name, map_location="cpu", weights_only=True)
    row, actual = raw["row"], raw["actual"]
    require(all(k in desc and desc[k] == v for k, v in row.items()), f"row/header differ in {name}")
    require(row["backend"] == backend and (row["kind"], row["key"]) == (kind, key), "wrong execution row")
    lexical = raw["lexical_ids"]
    expected = (row["pair"], row["event"], ids_sha(lexical), row["png_sha256"])
    require(expected == identity and ids_sha(lexical) == row["lexical_ids_sha256"], "wrong prompt or member")
    ids, pos = actual["embed_ids"], actual["position_ids"]
    n = row["length"]
    require(ids.dtype in (torch.int32, torch.int64) and pos.dtype in (torch.int32, torch.int64), "noninteger token or position")
    require(n > 0 and ids.shape == (n,) and pos.shape == (n,) and torch.equal(pos, torch.arange(n)), "position layout")
    require(ids_sha(ids.tolist()) == row["expanded_ids_sha256"] and row["last_index"] == row["last_position"] == n - 1
            and row["last_token"] == ids[-1].item(), "wrong expanded tokens")
    batch = actual["batch"]
    require(batch["uid"] == row["physical_uid"] and batch["computed"] == 0 and batch["bounds"] == [0, n], "physical batch")
    image_rows = (ids == IMAGE).nonzero().flatten().tolist()
    require(image_rows == row["image_rows"] and bool(image_rows) == (row["png_sha256"] is not None), "modality layout")
    visual = {"pixels", "patch_positions", "encoded_image"}
    require(visual.intersection(actual) == (visual if image_rows else set()), "missing or unexpected image input")
    if image_rows:
        require(actual["patch_positions"].ndim == 2 and actual["patch_positions"].shape[1] == 2, "wrong image patch layout")
        require(actual["encoded_image"].shape == (len(image_rows), width), "wrong encoded-image shape")
    length = n if kind == "right" else 1
    for depth in (24, 30):
        require(actual[f"layer_{depth}"].dtype == torch.bfloat16, "wrong hidden-state dtype")
        require(torch.equal(actual[f"positions_{depth}"], pos) and actual[f"layer_{depth}"].shape == (length, width),
                "hidden states at different positions")
    if kind == "right":
        for depth in (6, 12, 18, 24, 30):
            kv = actual[f"raw_kv_{depth}"]
            require(kv.dtype == torch.bfloat16 and kv.shape == (n, 1024 if width == 2816 else 8), "raw shared projection layout")
    require(actual["sampled_hidden"].shape == (1, width), "wrong selected hidden row")
    logits = actual["native_logits"]
    require(logits.shape == (1, 262144) and tensor_sha(logits) == row["logits_sha256"], "wrong raw vocabulary")
    require(str(logits.dtype) == row["logits_dtype"], "wrong native logits dtype in header")
    if backend == "vllm-modelopt":
        require(row["nonce"] in actual["external_uid"] and row["emitted"] == actual["sampler_argmax"],
                "native runner selection or physical request mismatch")
    if kind in ("question", "donor"):
        require(row["candidate_ids"] == list(CHOICES) and row["candidate_logits"] == logits[0, list(CHOICES)].tolist(),
                "wrong candidate columns")
    return raw


def tensor_metrics(left, right):
    require(left.shape == right.shape and left.numel() > 0 and left.is_floating_point() and right.is_floating_point(),
            "incompatible tensors")
    a, b = left.reshape(-1).double(), right.reshape(-1).double()
    require(torch.isfinite(a).all().item() and torch.isfinite(b).all().item(), "nonfinite activation or logit")
    difference = a - b
    la, lb = a.norm().item(), b.norm().item()
    return {"shape": list(left.shape), "native_dtype": str(left.dtype), "reference_dtype": str(right.dtype),
            "byte_equal": same(left, right), "different_values": int(torch.count_nonzero(difference)),
            "max_abs": difference.abs().max().item(), "relative_l2": difference.norm().item() / la if la else None,
            "cosine": torch.dot(a / la, b / lb).clamp(-1, 1).item() if la and lb else None}


def score_logits(native, reference, has_choices):
    a, b = native.flatten().double(), reference.flatten().double()
    metrics = tensor_metrics(native, reference)
    p, q = (torch.softmax(v.float(), dim=0).double() for v in (native.flatten(), reference.flatten()))
    metrics.update(tv=0.5 * torch.sum(torch.abs(p-q)).item(),
                   top1=[a.argmax().item(), b.argmax().item()],
                   top_ties=[int((a == a.max()).sum()), int((b == b.max()).sum())])
    if has_choices:
        i, j = CHOICES
        margins = [(v[i] - v[j]).item() for v in (a, b)]
        directions = [(m > 0) - (m < 0) for m in margins]
        metrics.update(candidate_ids=list(CHOICES), margin_a_minus_b=margins,
                       same_candidate_direction=directions[0] == directions[1])
    return metrics


def measure(raw_native, raw_ref):
    x, y = raw_native["row"], raw_ref["row"]
    a, b = raw_native["actual"], raw_ref["actual"]
    require(raw_native["rendered"] == raw_ref["rendered"] and raw_native["lexical_ids"] == raw_ref["lexical_ids"]
            and x["target"] == y["target"] and x["rgb_sha256"] == y["rgb_sha256"], "different rendered member inputs")
    for name in ("embed_ids", "position_ids"):
        require(torch.equal(a[name], b[name]), "different " + name)
    fields = ["layer_24", "layer_30", "sampled_hidden"]
    if x["kind"] == "right":
        fields.extend(f"raw_kv_{depth}" for depth in (6, 12, 18, 24, 30))
    if x["image_rows"]:
        require(a["pixels"] == b["pixels"] and torch.equal(a["patch_positions"], b["patch_positions"]),
                "different applied pixels or patch positions")
        fields.append("encoded_image")
    return {"kind": x["kind"], "key": x["key"], "pair": x["pair"], "target": x["target"],
            "position": x["last_position"], "image_positions": len(x["image_rows"]),
            "embeddings_byte_equal": a["embeddings_sha256"] == b["embeddings_sha256"],
            "emitted_by_native": x["emitted"],
            "activations": {name: tensor_metrics(a[name], b[name]) for name in fields},
            "logits": score_logits(a["native_logits"], b["native_logits"], x["kind"] in ("question", "donor"))}


def compare(args):
    native, ref = (read_manifest(root, sha) for root, sha in
                   ((args.native, args.native_sha256), (args.reference, args.reference_sha256)))
    role = native["role"]
    require(role == ref["role"] and role in ("source", "receiver"), "different roles")
    require(not (args.native / "complete.json").samefile(args.reference / "complete.json"),
            "need two distinct capture directories")
    if args.cpu_fixture:
        require(native["backend"] == "tiny-random-hf-cpu" and ref["backend"] in ("tiny-random-hf-cpu", "tiny-hf-reference"),
                "expected independent CPU fixture runs")
        width = 16
    else:
        require(native["backend"] == "vllm-modelopt" and ref["backend"] == "packed-hf-reference", "wrong execution backends")
        require(native["status"] == ref["status"] == "COMPLETE" and ref["native_manifest_sha256"] == args.native_sha256,
                "incomplete run or wrong native origin")
        files = native["verified_model_files"]
        require(files == ref["verified_model_files"] and all(files.get(k) == v for k, v in (ASSETS | SHARDS).items())
                and "model.safetensors.index.json" in files, "different checkpoint or processor")
        width = 2816
    linked_reference = ref["backend"] in ("packed-hf-reference", "tiny-hf-reference")
    if linked_reference:
        require(ref.get("native_manifest_sha256") == args.native_sha256, "wrong native manifest for reference run")
    require(file_sha(args.pilot) == PILOT, "different pilot plan")
    expected = panel(json.loads(args.pilot.read_bytes()), role)
    native_rows, ref_rows = (rows_by_case(m, expected) for m in (native, ref))
    rows = []
    for key, identity in expected.items():
        left, right = native_rows[key], ref_rows[key]
        if linked_reference:
            require(right["native_file_sha256"] == left["sha256"], "reference used a different native row")
        a = read_row(args.native, left, identity, native["backend"], width)
        b = read_row(args.reference, right, identity, ref["backend"], width)
        if linked_reference:
            require(b["actual"].get("native_file_sha256") == left["sha256"]
                    and b["actual"].get("native_manifest_sha256") == args.native_sha256
                    and b["actual"].get("native_physical_uid") == a["row"]["physical_uid"], "wrong reference execution origin")
        rows.append(measure(a, b) | {"native_file_sha256": left["sha256"], "reference_file_sha256": right["sha256"]})
    scope = {"tiny-random-hf-cpu": "tiny_cpu_repeat", "tiny-hf-reference": "tiny_cpu_training_forward",
             "packed-hf-reference": "native_vs_differentiable_forward"}[ref["backend"]]
    return {"status": "MEASURED", "scope": scope,
            "role": role, "native_manifest_sha256": args.native_sha256, "reference_manifest_sha256": args.reference_sha256,
            "worker": [{k: m.get("worker", {}).get(k) for k in ("gpu", "torch", "device_capability")} for m in (native, ref)],
            "counts": dict(Counter(r["kind"] for r in rows)), "logits_byte_equal": sum(r["logits"]["byte_equal"] for r in rows),
            "max_tv": max(r["logits"]["tv"] for r in rows), "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "reference", "pilot", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("native-sha256", "reference-sha256"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--cpu-fixture", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = compare(args)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: report[k] for k in ("status", "scope", "role", "counts", "logits_byte_equal", "max_tv")}))


if __name__ == "__main__":
    main()
