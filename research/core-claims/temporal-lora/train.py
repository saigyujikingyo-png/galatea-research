"""One frozen fit-only training run; all evaluation belongs to the caller."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time

SEED = 20261106
BASE_ID = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
BASE_REVISION = "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c"
BASE_ASSETS = "7f4e6f0fc0d034077ad09c4fc3a1d6b3eed3be2380037d20f49b2ae72798ad46"
POLICY = dict(version="CLAIM_TASK_TIMELINE/1", modelId=BASE_ID, revision=BASE_REVISION,
              assetsSha256=BASE_ASSETS, temperature=1, dtype="float32", maxLength=512,
              maxItems=217, semantics="JOINT_DATED_CONTEXT_NLI_NOT_WORLD_TRUTH")
CASES = ("direct-support", "direct-conflict", "future-unknown", "stale-state", "updated-support", "other-subject")
LABELS = ("entails", "contradicts", "neutral", "contradicts", "entails", "neutral")
HEADERS = {"zh": ("基准日期：", "。\n按记录日期列出的证据：\n", "记录日期："),
           "en": ("As of ", ".\nEvidence in recorded-date order:\n", "Recorded: "),
           "ja": ("基準日：", "。\n記録日順の証拠：\n", "記録日：")}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(value.encode("utf-8") if isinstance(value, str) else value).hexdigest()


def pinned(path, expected):
    require(isinstance(expected, str) and re.fullmatch("[0-9a-f]{64}", expected), "INVALID_FILE_PIN")
    source = Path(path)
    require(source.is_absolute() and source.stat().st_size <= 64 * 1024**2, "INPUT_FILE_LIMIT")
    raw = source.read_bytes()
    require(len(raw) <= 64 * 1024**2 and digest(raw) == expected, "INPUT_PIN_MISMATCH")
    return raw.decode("utf-8")


def expected_ids():
    return {f"TL1-F{family:02}-{case}-{lang}" for family in range(1, 61)
            for case in range(1, 7) for lang in ("zh", "en", "ja")}


def load_fit(prepared_files, label_file, label_sha, *, include_visible=False):
    """No dataset import or split discovery: open only explicitly pinned fit files."""
    require(len(prepared_files) == 5 and len({str(Path(p).resolve()) for p, _ in prepared_files}) == 5, "FIVE_DISTINCT_FIT_PREPARED_FILES")
    labels = {}
    for line in pinned(label_file, label_sha).splitlines():
        row = json.loads(line)
        require(type(row) is dict and set(row) == {"itemId", "familyId", "label", "split", "case"}, "FIT_LABEL_FIELDS")
        match = re.fullmatch(r"TL1-(F(?:0[1-9]|[1-5][0-9]|60))-([1-6])-(zh|en|ja)", row["itemId"])
        require(match is not None and row["itemId"] not in labels, "FIT_ID_REQUIRED")
        index = int(match[2]) - 1
        require(row["split"] == "fit" and row["familyId"] == match[1]
                and row["case"] == CASES[index] and row["label"] == LABELS[index], "FIT_LABEL_CONTRACT")
        labels[row["itemId"]] = row["label"]
    require(set(labels) == expected_ids(), "FIT_LABEL_COVERAGE")
    records, seen = [], set()
    for path, expected in prepared_files:
        prepared = json.loads(pinned(path, expected))
        require(type(prepared) is dict and set(prepared) == {"policy", "items", "requests", "bindings"}, "PREPARED_FIELDS")
        require(json.dumps(prepared["policy"], sort_keys=True) == json.dumps(POLICY, sort_keys=True)
                and all(type(prepared[k]) is list and len(prepared[k]) == 216
                for k in ("items", "requests", "bindings")), "FIT_PREPARED_POLICY_OR_COUNT")
        for item, request, binding in zip(prepared["items"], prepared["requests"], prepared["bindings"], strict=True):
            require(type(item) is dict and set(item) == {"itemId", "lang", "claim", "asOf", "evidence"}, "FIT_ITEM_FIELDS")
            item_id, lang = item["itemId"], item["lang"]
            require(item_id in labels and item_id not in seen and lang == item_id.rsplit("-", 1)[1], "FIT_ITEM_COVERAGE")
            seen.add(item_id)
            require(type(request) is dict and set(request) == {"id", "premise", "hypothesis"}
                    and request["hypothesis"] == item["claim"], "FIT_REQUEST_FIELDS")
            require(type(item["evidence"]) is list and 1 <= len(item["evidence"]) <= 128, "FIT_EVIDENCE")
            normalized = dict(itemId=item_id, lang=lang, claim=item["claim"], asOf=item["asOf"], evidence=[])
            for e in item["evidence"]:
                require(type(e) is dict and set(e) == {"memoryId", "recorded", "statement"}
                        and e["recorded"] <= item["asOf"], "FIT_EVIDENCE_FIELDS")
                normalized["evidence"].append(dict(memoryId=e["memoryId"], recorded=e["recorded"], statement=e["statement"]))
            require(len({e["memoryId"] for e in normalized["evidence"]}) == len(normalized["evidence"]), "DUPLICATE_MEMORY")
            head, middle, dated = HEADERS[lang]
            premise, members = head + item["asOf"] + middle, []
            for index, e in enumerate(sorted(normalized["evidence"], key=lambda e: (e["recorded"], e["memoryId"]))):
                premise += ("\n\n" if index else "") + dated + e["recorded"] + "\n"
                start = len(premise.encode("utf-8"))
                premise += e["statement"]
                members.append(dict(memoryId=e["memoryId"], recorded=e["recorded"], statementSha256=digest(e["statement"]),
                                    startInclusive=start, endExclusive=len(premise.encode("utf-8"))))
            input_sha, context_sha = digest(canonical(normalized)), digest(premise)
            request_id = "joint-" + digest(canonical([item_id, input_sha, context_sha]))
            expected_binding = dict(itemId=item_id, requestId=request_id, inputSha256=input_sha,
                                    claimSha256=digest(item["claim"]), contextSha256=context_sha,
                                    pairSha256=digest(canonical([premise, item["claim"]])), members=members)
            require(binding == expected_binding and request["id"] == request_id and request["premise"] == premise, "FIT_PREPARED_BINDING")
            record = dict(itemId=item_id, premise=premise, hypothesis=item["claim"], label=labels[item_id])
            if include_visible:
                record.update(visible=normalized, inputSha256=input_sha)
            records.append(record)
    require(seen == expected_ids() and len(records) == 1080, "FIT_TOTAL_COVERAGE")
    return sorted(records, key=lambda r: r["itemId"])


def fresh_directory(approved, output):
    root = Path(approved).resolve(strict=True)
    supplied = Path(output)
    require(supplied.is_absolute() and root.is_dir(), "ABSOLUTE_APPROVED_OUTPUT_REQUIRED")
    target = supplied.parent.resolve(strict=True) / supplied.name
    source = Path(__file__).resolve().parents[3]
    require(target != root and target.is_relative_to(root) and not target.exists()
            and not target.is_relative_to(source)
            and not any(p.lower().startswith("onedrive") for p in target.parts), "FRESH_EXTERNAL_TEST_OUTPUT_REQUIRED")
    require(os.name != "nt" or target.drive.upper() == "D:", "D_TEST_ROOT_REQUIRED")
    target.mkdir()
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--prepared", nargs=2, action="append", required=True, metavar=("FILE", "SHA256"))
    parser.add_argument("--labels", required=True)
    parser.add_argument("--labels-sha256", required=True)
    parser.add_argument("--approved-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--deadline-unix", type=float, required=True)
    parser.add_argument("--pair-index")
    parser.add_argument("--pair-index-sha256")
    args = parser.parse_args(argv)
    if (args.pair_index is None) != (args.pair_index_sha256 is None):
        parser.error("pair-index and pair-index-sha256 are required together")
    paired = args.pair_index is not None
    started, started_monotonic = time.time(), time.monotonic()
    require(math.isfinite(args.deadline_unix) and 0 < args.deadline_unix - started <= 1800, "SHARED_DEADLINE_REQUIRED")
    out = fresh_directory(args.approved_root, args.out)
    report = dict(status="STARTED", seed=SEED, updates=0, presentations=0, epochs=0,
                  actualTrainingTokens=0, deadlineUnix=args.deadline_unix, allocatorLimitBytes=6 * 1024**3)
    if paired:
        report.update(adapterVersion="TEMPORAL_NLI_QV_LORA/2", recipe="VISIBLE_TEMPORAL_PAIRS/1",
                      pairIndexSha256=args.pair_index_sha256,
                      accounting=dict(ceAnchors=0, anchorForwards=0, extraSubjectForwards=0,
                                      extraTimeForwards=0, totalForwards=0, anchorTokens=0,
                                      extraTokens=0, totalTokens=0, subjectPairTerms=0, timePairTerms=0))
    code, torch_module = 0, None

    def guard():
        require(time.time() < args.deadline_unix and time.monotonic() - started_monotonic < 1800, "SHARED_DEADLINE_EXCEEDED")
        if torch_module is not None:
            require(torch_module.cuda.memory_reserved(0) <= 6 * 1024**3, "CUDA_RESERVED_LIMIT")

    def completed_forward(tokens, kind=None):
        accounting = report["accounting"]
        if kind is None:
            accounting["anchorForwards"] += 1
            accounting["anchorTokens"] += tokens
        else:
            accounting["extraSubjectForwards" if kind == "subject" else "extraTimeForwards"] += 1
            accounting["extraTokens"] += tokens
        accounting["totalForwards"] += 1
        accounting["totalTokens"] += tokens
        report["actualTrainingTokens"] = accounting["totalTokens"]
        require(accounting["totalForwards"] <= 3360 and accounting["totalTokens"] <= 3360 * 512, "PAIR_FORWARD_BUDGET")

    try:
        guard()
        records = load_fit(args.prepared, args.labels, args.labels_sha256, include_visible=paired)
        pair_anchors = {}
        if paired:
            pair_path = Path(__file__).resolve().parents[1] / "temporal-pair" / "pairs.py"
            pair_spec = importlib.util.spec_from_file_location("temporal_lora_training_pairs", pair_path)
            require(pair_spec is not None and pair_spec.loader is not None, "LOCAL_PAIRS_SPEC_REQUIRED")
            pairs = importlib.util.module_from_spec(pair_spec)
            sys.modules[pair_spec.name] = pairs
            pair_spec.loader.exec_module(pairs)
            index, stats = pairs.verify_index(pinned(args.pair_index, args.pair_index_sha256), records,
                                             [pin for _, pin in args.prepared] + [args.labels_sha256])
            pair_anchors = pairs.anchor_map(index)
            report["pairStatistics"] = stats
        pinned(args.manifest, args.manifest_sha256)
        # Offline settings precede Torch/HF import. The generator/dev modules are never imported.
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                          TOKENIZERS_PARALLELISM="false", CUBLAS_WORKSPACE_CONFIG=":4096:8")
        import torch
        import transformers
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        adapter_spec = importlib.util.spec_from_file_location("temporal_lora_train_adapter", Path(__file__).resolve().with_name("adapter.py"))
        require(adapter_spec is not None and adapter_spec.loader is not None, "LOCAL_ADAPTER_SPEC_REQUIRED")
        adapter = importlib.util.module_from_spec(adapter_spec)
        sys.modules[adapter_spec.name] = adapter
        adapter_spec.loader.exec_module(adapter)
        if paired:
            report["objective"] = adapter.PAIR_OBJECTIVE
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
        require(torch.cuda.is_available(), "CUDA_UNAVAILABLE")
        torch.cuda.set_device(0)
        _, total = torch.cuda.mem_get_info(0)
        require(total >= adapter.ALLOCATOR_BYTES, "CUDA_CAPACITY")
        torch.cuda.set_per_process_memory_fraction(adapter.ALLOCATOR_BYTES / total, 0)
        torch.cuda.reset_peak_memory_stats(0)
        torch_module = torch
        random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed(SEED)
        worker_path = Path(__file__).resolve().parents[3] / "scripts" / "claim-nli-worker.py"
        spec = importlib.util.spec_from_file_location("temporal_base_worker", worker_path)
        worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(worker)
        guard()
        _, directory, assets_sha, weights = worker.load_manifest(Path(args.manifest))
        require(assets_sha == BASE_ASSETS, "FIXED_BASE_ASSETS_REQUIRED")
        tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True, trust_remote_code=False, use_fast=True)
        model = AutoModelForSequenceClassification.from_pretrained(str(directory), local_files_only=True,
                trust_remote_code=False, weights_only=True, use_safetensors=weights == "safetensors", dtype=torch.float32)
        require(model.config.model_type == "deberta-v2" and model.config.num_labels == 3, "BASE_CONFIGURATION")
        order = worker.label_order(model.config.id2label)
        label_index = dict(zip(("entails", "neutral", "contradicts"), order, strict=True))
        base_before = adapter.base_digest(model)
        adapter.install(model)
        initial_adapter = adapter.state_digest(adapter.state(model))
        model.to("cuda")
        model.eval()
        parameters = [p for p in model.parameters() if p.requires_grad]
        require(len(parameters) == 48 and sum(p.numel() for p in parameters) == 294912, "TRAINABLE_PARAMETER_BUDGET")
        optimizer = torch.optim.AdamW(parameters, lr=1e-4, betas=(.9, .999), eps=1e-8, weight_decay=.01, foreach=False, fused=False)
        encoded = []
        for row in records:
            guard()
            tokens = tokenizer(row["premise"], row["hypothesis"], truncation=False, return_attention_mask=True)
            require(1 <= len(tokens["input_ids"]) <= 512, "FIT_TRUNCATION_FORBIDDEN")
            encoded.append(tokens)
        optimizer.zero_grad(set_to_none=True)
        losses = []
        pair_losses, combined_losses = [], []
        by_id = {row["itemId"]: index for index, row in enumerate(records)} if paired else {}
        for epoch in range(2):
            sequence = list(range(1080))
            random.Random(SEED + epoch).shuffle(sequence)
            for index in sequence:
                guard()
                inputs = {key: torch.tensor([value], dtype=torch.long, device="cuda") for key, value in encoded[index].items()}
                target = torch.tensor([label_index[records[index]["label"]]], dtype=torch.long, device="cuda")
                if paired:
                    anchor_logits = model(**inputs).logits
                    completed_forward(len(encoded[index]["input_ids"]))
                    loss = torch.nn.functional.cross_entropy(anchor_logits, target)
                else:
                    loss = torch.nn.functional.cross_entropy(model(**inputs).logits, target)
                require(bool(torch.isfinite(loss)), "NONFINITE_LOSS")
                losses.append(float(loss.detach()))
                if paired:
                    descriptor = pair_anchors.get(records[index]["itemId"])
                    pair_term = None
                    if descriptor is not None:
                        guard()
                        counterpart = by_id[descriptor["counterpartId"]]
                        counterpart_inputs = {key: torch.tensor([value], dtype=torch.long, device="cuda")
                                              for key, value in encoded[counterpart].items()}
                        counterpart_logits = model(**counterpart_inputs).logits
                        completed_forward(len(encoded[counterpart]["input_ids"]), descriptor["kind"])
                        pair_term = adapter.relative_pair_loss(anchor_logits, counterpart_logits, descriptor["kind"],
                                                               descriptor["anchorIsA"], label_index)
                        require(bool(torch.isfinite(pair_term)), "NONFINITE_PAIR_LOSS")
                    backward_loss = adapter.scaled_anchor_loss(loss, pair_term)
                    require(bool(torch.isfinite(backward_loss)), "NONFINITE_COMBINED_LOSS")
                    backward_loss.backward()
                    report["presentations"] += 1
                    report["accounting"]["ceAnchors"] += 1
                    combined_losses.append(float(backward_loss.detach()) * 8)
                    if descriptor is not None:
                        report["accounting"]["subjectPairTerms" if descriptor["kind"] == "subject" else "timePairTerms"] += 1
                        pair_losses.append(float(pair_term.detach()))
                        del counterpart_inputs, counterpart_logits
                    del anchor_logits, pair_term, backward_loss, loss
                else:
                    (loss / 8).backward()
                    report["presentations"] += 1
                if not paired:
                    report["actualTrainingTokens"] += len(encoded[index]["input_ids"])
                if report["presentations"] % 8 == 0:
                    guard()
                    torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    report["updates"] += 1
                    require(all(bool(torch.isfinite(p).all()) for p in parameters), "NONFINITE_ADAPTER")
                guard()
            report["epochs"] += 1
        torch.cuda.synchronize()
        guard()
        require((report["updates"], report["presentations"], report["epochs"]) == (270, 2160, 2), "INCOMPLETE_TRAINING")
        require(all(p.grad is None for n, p in model.named_parameters() if n not in adapter.adapter_parameter_names()), "BASE_GRADIENT")
        base_after = adapter.base_digest(model)
        require(base_before == base_after, "BASE_CHANGED")
        final_adapter = adapter.state_digest(adapter.state(model))
        require(initial_adapter != final_adapter, "ADAPTER_UNCHANGED")
        guard()
        training = dict(updates=270, presentations=2160, epochs=2, seed=SEED, baseBefore=base_before,
                        baseAfter=base_after, fitPins=[pin for _, pin in args.prepared] + [args.labels_sha256])
        if paired:
            accounting = report["accounting"]
            require(accounting["anchorTokens"] == 2 * sum(len(tokens["input_ids"]) for tokens in encoded)
                    and accounting["extraTokens"] == 2 * sum(len(encoded[by_id[item_id]]["input_ids"]) for item_id in pair_anchors)
                    and len(pair_losses) == 1200 and len(combined_losses) == 2160, "PAIR_TOKEN_OR_LOSS_ACCOUNTING")
            training.update(objective=adapter.PAIR_OBJECTIVE, pairIndexSha256=args.pair_index_sha256,
                            accounting=dict(accounting))
            adapter_sha = adapter.export_final(model, out / "adapter.pt", training, version=adapter.PAIR_VERSION)
            report.update(pairLossMean=sum(pair_losses) / len(pair_losses),
                          combinedLossMean=sum(combined_losses) / len(combined_losses))
        else:
            adapter_sha = adapter.export_final(model, out / "adapter.pt", training)
        guard()
        report.update(status="COMPLETE", adapterSha256=adapter_sha, baseBefore=base_before, baseAfter=base_after,
                      initialAdapter=initial_adapter, finalAdapter=final_adapter, trainableParameters=294912,
                      lossFirst=losses[0], lossLast=losses[-1], lossMean=sum(losses) / len(losses),
                      runtime=dict(torch=str(torch.__version__), transformers=transformers.__version__), fitPins=training["fitPins"])
    except Exception as error:
        code = 1
        report.update(status="FAILED", errorType=type(error).__name__, error=str(error)[:500])
    finally:
        report["wallSeconds"] = time.monotonic() - started_monotonic
        if torch_module is not None:
            report["peakReservedBytes"] = torch_module.cuda.max_memory_reserved(0)
        with (out / "train.json").open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(canonical(report) + "\n")
    print(canonical(report))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
