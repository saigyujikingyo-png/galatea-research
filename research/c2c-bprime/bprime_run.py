"""Fit or evaluate the sixteen-position B-prime receiver with the signed B1 operator."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from prefix_model import ARM, CONDITIONS, STAGE

OPERATOR_SHA = "0f57e3f2260e2efd571aee955520a9442b7f1556f5a8e9911b1a42d7f2ca62e2"
PRODUCER_FILES = ("bprime_run.py", "prefix_model.py", "prefix_training.py")


def configure_operator(root):
    root = Path(root).resolve(strict=True)
    manifest = (root / "PACKAGE.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != OPERATOR_SHA:
        raise ValueError("expected the frozen 315ccd97 B1 operator manifest")
    for rel, record in json.loads(manifest)["files"].items():
        data = (root / rel).read_bytes()
        if len(data) != record["bytes"] or hashlib.sha256(data).hexdigest() != record["sha256"]:
            raise ValueError(f"frozen B1 source differs: {rel}")
    sys.path[:0] = [str(root / "research" / name) for name in ("c2c-control", "c2c-proxy")]
    return root


def sources():
    from execution import source_identity
    from inputs import digest
    here = Path(__file__).resolve().parent
    return {**source_identity(), **{"c2c-bprime/" + name: digest(here / name) for name in PRODUCER_FILES}}


def evaluate(args, output, calls):
    import b_run
    from ab_inputs import evaluator_config, open_panel, render
    from ab_results import member_row
    from execution import write_json, write_row
    from inputs import b_packet, digest, token_sha
    from members import rotate
    from prefix_model import generate, tensor_sha
    from prefix_training import clock, load_fit
    from script.evaluation.unified_evaluator import UnifiedEvaluator

    plan, panel = open_panel(args.panel, args.plan_sha256)
    if 10 * plan["N_eq"] < 9 * plan["N0"]:
        raise ValueError("the signed panel did not admit equal-length swaps")
    bridge, fit = load_fit(args.fit, args.fit_sha256, seed=args.seed, device=args.device,
                           sources=calls["sources"], operator_sha=calls["operator_sha256"])
    checks = {"a0_sha256": args.a0_sha256, "alpha_sha256": args.alpha_sha256,
              "a1_selection_sha256": args.selection_sha256}
    if any(fit["identity"][k] != v for k, v in checks.items()):
        raise ValueError("prefix fit and evaluation have different source decisions")
    model, sender, tok, stok = b_run.load_models(args)
    if (model.config.hidden_size, sender.config.hidden_size) != (fit["identity"]["receiver_width"],
                                                                fit["identity"]["sender_width"]):
        raise ValueError("model dimensions differ from the fitted prefix")
    judge = UnifiedEvaluator(evaluator_config(output, args.receiver))
    write_json(output / "calls.json", {**calls, "model_loads": args.model_loads, "fit": fit,
               "fit_sha256": args.fit_sha256, "conditions": list(CONDITIONS), "sender_scope": "full_prompt",
               "input_revision": plan["revision"], "panel_sha256": args.plan_sha256,
               "mapping_sha256": plan["shifts_sha256"], "N0": plan["N0"], "N_eq": plan["N_eq"]})
    call_hash = digest(output / "calls.json")
    subset = panel[:100] if args.timing else panel
    counts = Counter()
    rows = output / "rows.jsonl"
    with rows.open("xb") as stream:
        for pair in subset:
            choices = [pair["choices"], rotate(pair["choices"], pair["k"])]
            content = [judge._format_mmlu_redux_example({"question": pair["question"], "choices": opts},
                                                        use_cot=False, use_template=True) for opts in choices]
            batches = [render(judge, tok, pair["question"], opts, args.device) for opts in choices]
            ids = [batch["input_ids"][0].tolist() for batch in batches]
            if (list(map(len, ids)) != pair["receiver_tokens"] or
                    [token_sha(row) for row in ids] != pair["receiver_token_sha256"]):
                raise ValueError("actual evaluator tokens differ from the pre-output panel")
            packets = [b_packet(sender, b_run.teacher_input(row, stok, tok)) for row in ids]
            slot_hashes = [tensor_sha(packet["slots"]) for packet in packets]
            for member, batch in enumerate(batches):
                for condition in CONDITIONS:
                    if condition == "swapped" and len(ids[0]) != len(ids[1]):
                        continue
                    donor = {"matched": member, "swapped": 1-member}.get(condition)
                    packet = None if donor is None else packets[donor]
                    begun = clock(args.device)
                    text, proof, layout = generate(model, tok, batch, content[member], bridge, condition, packet)
                    elapsed = clock(args.device) - begun
                    source = {"kind": "actual_generate", **proof, "actual_sender_tokens":
                              0 if packet is None else packet["sender_tokens"]}
                    source["sender_slots_bf16_sha256"] = None if donor is None else slot_hashes[donor]
                    source["sender_slots_shape"] = None if donor is None else list(packet["slots"].shape)
                    row = member_row(pair, member, condition, text, judge.extract_predicted_answer,
                                     stage=STAGE, seed=args.seed, arm=ARM, sender=donor, source=source)
                    write_row(stream, {**row, **proof, "calls_sha256": call_hash,
                                       "fit_sha256": None if condition == "base" else args.fit_sha256,
                                       "receiver_physical_ids": ids[member], "sender_tokens": source["actual_sender_tokens"],
                                       "prefix_layout": layout, "generation_seconds": elapsed})
                    counts[condition] += 1
    expected = {cond: 2 * (sum(p["receiver_tokens"][0] == p["receiver_tokens"][1] for p in subset)
                            if cond == "swapped" else len(subset)) for cond in CONDITIONS}
    if dict(counts) != expected:
        raise ValueError("prefix evaluation had missing or unexpected physical generations")
    nrows = sum(counts.values())
    write_json(output / "complete.json", {"complete": True, "stage": STAGE, "arm": ARM, "seed": args.seed,
               "counts": {"rows": nrows}, "condition_counts": dict(counts), "rows": nrows, "rows_sha256": digest(rows),
               "calls_sha256": call_hash, "timing_only": args.timing, "fit_sha256": args.fit_sha256})
    return nrows


def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fit", "eval"))
    for key in ("operator", "upstream", "receiver", "sender", "alpha-sha256", "a0", "a0-sha256", "out"):
        p.add_argument("--" + key, required=True)
    for key in ("parquet", "fit", "fit-sha256", "panel", "plan-sha256", "a1-fit", "a1-fit-sha256"):
        p.add_argument("--" + key)
    p.add_argument("--microbatch", type=int, default=1, choices=(1, 2, 4, 8, 16, 32, 64, 128))
    p.add_argument("--arm", default=ARM, choices=(ARM,))
    p.add_argument("--seed", required=True, type=int, choices=(42, 43, 44))
    p.add_argument("--a0-evaluations", nargs=2, required=True, metavar=("BASE_ENVELOPE", "MATCHED_ENVELOPE"))
    p.add_argument("--decision", action="append", nargs=2, required=True, metavar=("FILE", "SHA256"))
    p.add_argument("--timing", action="store_true")
    args = p.parse_args(argv)
    required = ("parquet", "a1_fit", "a1_fit_sha256") if args.action == "fit" else ("panel", "plan_sha256", "fit", "fit_sha256")
    if any(not getattr(args, key) for key in required):
        p.error(f"{args.action} requires " + ", ".join("--" + k.replace("_", "-") for k in required))
    return args


def main(argv=None):
    args = arguments(argv)
    configure_operator(args.operator)
    from a1 import RX, TX, local_models, source_files
    from execution import new_run_id, offline, timed_action, write_json
    from prefix_training import fit
    from prerequisites import a0_gate, b_gate, decision_rows
    from provenance import UPSTREAM, alpha, gpu_identity, verify_upstream

    offline()
    upstream = verify_upstream(args.upstream)
    source_files(upstream)
    decisions = decision_rows(args.decision)
    selected = b_gate(decisions, "B1", args.seed)
    a0 = a0_gate(args.a0, args.a0_sha256, args.a0_evaluations)
    env = alpha()
    if (env["pip_freeze_sha256"] != args.alpha_sha256 or a0["alpha_sha256"] != args.alpha_sha256
            or a0["plan_sha256"] != selected["plan_sha256"]
            or (args.action == "eval" and args.plan_sha256 != selected["plan_sha256"])):
        raise ValueError("A1 selection, A0, alpha environment and evaluation panel must agree")
    args.selected, args.signed_decisions = selected, decisions
    args.selection_sha256 = next(ref["sha256"] for obj, ref in decisions if obj is selected)
    args.device = "cuda:0"
    calls = {"schema": "galatea.c2c.bprime-calls.v1", "run_id": new_run_id(), "stage": STAGE, "arm": ARM,
             "seed": args.seed, "action": args.action, "alpha": env, "a0_sha256": args.a0_sha256,
             "decisions": [ref for _, ref in decisions], "a1_selection_sha256": args.selection_sha256,
             "device": gpu_identity(), "argv": sys.argv if argv is None else [sys.argv[0], *argv],
             "sources": sources(), "source_category": 3, "operator_sha256": OPERATOR_SHA,
             "upstream": UPSTREAM, "timing_only": args.timing}
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=False)
    try:
        with timed_action(output, args.device, args.action) as measured, local_models(args.receiver, args.sender) as models:
            args.model_loads = models
            calls["assets"] = {"receiver": models["sources"][RX], "sender": models["sources"][TX]}
            if args.action == "fit":
                measured["updates"] = fit(args, output, calls)["identity"]["steps"]
            else:
                measured["generated"] = evaluate(args, output, calls)
    except Exception as exc:
        write_json(output / "failure.json", {"class": type(exc).__name__, "error": str(exc)})
        raise


if __name__ == "__main__":
    main()
