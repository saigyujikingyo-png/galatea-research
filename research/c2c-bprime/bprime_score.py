"""Score the 16-position prefix on the original B1 panel and compare the same questions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

PACKAGE_SHA = "0f57e3f2260e2efd571aee955520a9442b7f1556f5a8e9911b1a42d7f2ca62e2"
HERE = Path(__file__).resolve().parent


def sha(path):
    with Path(path).open("rb") as stream:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(stream, "sha256").hexdigest()
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def load_operator(root, upstream):
    root = Path(root).resolve(strict=True)
    manifest = root / "PACKAGE.json"
    if sha(manifest) != PACKAGE_SHA:
        raise ValueError("expected the frozen Redux operator package")
    package = json.loads(manifest.read_bytes())
    for name, rec in package["files"].items():
        p = root / name
        if p.stat().st_size != rec["bytes"] or sha(p) != rec["sha256"]:
            raise ValueError(f"operator file differs: {name}")
    sys.path.insert(0, str(root/"research/c2c-control"))
    from provenance import verify_upstream
    verify_upstream(upstream)
    return package, root


def reference(path, signature):
    return {"path": str(Path(path).resolve(strict=True)), "sha256": signature}


def json_ref(ref):
    path = Path(ref["path"])
    if sha(path) != ref["sha256"]:
        raise ValueError(f"registered source digest differs: {path.name}")
    return json.loads(path.read_bytes())


def receiver(panel_plan, tokenizer_path, operator):
    from assess import receiver_decoder
    from tokenizers import Tokenizer
    registry = json.loads((operator/"research/c2c-control/assets.json").read_bytes())
    assets = {role:{k: registry[key][k] for k in ("repo", "revision", "files")}
              for role, key in (("receiver", "rx"), ("sender", "tx4"))}
    if panel_plan["receiver"] != assets["receiver"]:
        raise ValueError("panel receiver differs from the signed small model")
    decode = receiver_decoder(tokenizer_path)
    raw = (Path(tokenizer_path).parent/"tokenizer_config.json").read_bytes()
    expected = assets["receiver"]["files"]["tokenizer_config.json"]
    actual = ("gitblob:" + hashlib.sha1(b"blob " + str(len(raw)).encode() + bytes(1) + raw).hexdigest()
              if expected.startswith("gitblob:") else hashlib.sha256(raw).hexdigest())
    if actual != expected:
        raise ValueError("receiver template config differs from the registered model")
    template_sha = hashlib.sha256(json.loads(raw)["chat_template"].encode()).hexdigest()
    header = Tokenizer.from_file(str(tokenizer_path)).encode("<|im_start|>user\n", add_special_tokens=False).ids
    return assets, template_sha, decode, header


def read_terminal(ref, stage, arm, seed, plan, plan_sha, a1, assets, template):
    from ab_custody import load_arm
    from bprime_score_rows import CONDITIONS, STAGE
    complete, calls, rows = load_arm(ref["path"], ref["sha256"])
    prefix = stage == STAGE
    if (any((x["stage"], x["arm"], x["seed"]) != (stage, arm, seed) or type(x["seed"]) != int
            or x["timing_only"] is not False for x in (complete, calls)) or complete["complete"] is not True
            or not calls["run_id"] or complete["fit_sha256"] != calls["fit_sha256"]
            or calls["schema"] != ("galatea.c2c.bprime-calls.v1" if prefix else "galatea.c2c.proxy-calls.v1")
            or calls["panel_sha256"] != plan_sha or calls["input_revision"] != plan["revision"]
            or calls["mapping_sha256"] != plan["shifts_sha256"]
            or (calls["N0"], calls["N_eq"]) != (plan["N0"], plan["N_eq"]) or calls["sender_scope"] != "full_prompt"
            or calls["conditions"] != (CONDITIONS if prefix else CONDITIONS[:3])
            or calls["a0_sha256"] != a1["a0_sha256"] or calls["alpha"]["pip_freeze_sha256"] != a1["alpha_sha256"]
            or calls["assets"] != assets):
        raise ValueError("evaluation terminal belongs to a different panel, run, seed, arm, fit or baseline")
    models = calls["model_loads"]
    expected_models = {v["repo"]: v for v in assets.values()}
    expected_calls = sorted((repo, loader) for repo in expected_models for loader in ("AutoModelForCausalLM", "AutoTokenizer"))
    if (models["sources"] != expected_models or models["effective_receiver_template_sha256"] != template
            or sorted((q["repo"], q["loader"]) for q in models["calls"]) != expected_calls):
        raise ValueError("evaluation loaded different models or a different receiver template")
    n0, ne = plan["N0"], plan["N_eq"]
    expected_counts = {"base": 2*n0, "matched": 2*n0, "swapped": 2*ne}
    if prefix:
        expected_counts["neutral"] = 2*n0
        if complete["condition_counts"] != expected_counts:
            raise ValueError("wrong denominator for native base, matched, swapped or 16-position zero control")
    if complete["rows"] != sum(expected_counts.values()):
        raise ValueError("incomplete evaluation")
    return complete, calls, rows


def score_seed(inputs, package, operator, producer):
    from ab_custody import verified_ab_rows
    from ab_inputs import open_panel
    from ab_results import grade_b, score_ab
    from assess import select_a1
    from bprime_score_rows import STAGE, ARM, read_prefix, compare_questions, controls, physical_answer
    from bprime_score_fits import read_fit, compare_budget, timer
    from rosetta.utils.evaluate import extract_answer_from_content as extract

    selection = json_ref(inputs["a1"])
    if (select_a1(selection["sources"]) != selection or selection.get("status") != "assessed"
            or selection.get("permit_B") is not True):
        raise ValueError("the original A1 returns do not authorize the B1 comparison")
    selected = next(x for x in map(json_ref, selection["sources"]) if x["seed"] == selection["selected_seed"])
    a1 = selected["returns"]["fused"]
    panel_sha = selection["plan_sha256"]
    plan, panel = open_panel(selected["panel"], panel_sha)
    assets, template, decode, header = receiver(plan, selected["tokenizer_json"], operator)
    seed = inputs["seed"]
    if type(seed) != int or seed not in (42, 43, 44):
        raise ValueError("unregistered seed")
    terminals, fits = {}, {}
    for key, stage, arm in (("b1", "B", "B1"), ("prefix", STAGE, ARM)):
        complete, calls, rows_file = read_terminal(inputs[key], stage, arm, seed, plan, panel_sha, a1, assets, template)
        fits[key] = read_fit(Path(inputs[key+"_fit"]), calls, inputs["a1"]["sha256"], a1["fit"], selected["seed"],
                             package, producer, PACKAGE_SHA, prefix=key=="prefix")
        fits[key][2]["evaluation_timing"] = timer(Path(inputs[key]["path"]).parent, "eval", "generated", complete["rows"])
        terminals[key] = (complete, calls, rows_file)
    budget = compare_budget(fits["b1"], fits["prefix"])
    old_complete, old_calls, _ = terminals["b1"]
    complete, calls, rows_file = terminals["prefix"]
    if old_calls["run_id"] == calls["run_id"] or old_calls["fit_sha256"] == calls["fit_sha256"]:
        raise ValueError("B1 and prefix must be separate physical runs and fitted weights")
    old_rows, _ = verified_ab_rows(panel_sha, panel, "B", seed, "B1", [(inputs["b1"]["path"], inputs["b1"]["sha256"])], decode=decode)
    for row in old_rows:
        physical_answer(row)
    b1_score = score_ab(panel, old_rows, stage="B", seed=seed, arm="B1", extract=extract)
    new_score, new_rows = read_prefix(panel, complete, rows_file, seed, calls["fit_sha256"], decode, extract,
                                      header, fits["prefix"][0]["receiver_width"], fits["prefix"][0]["sender_width"])
    relative = compare_questions(panel, old_rows, new_rows)
    new_grade = grade_b(new_score, selection)
    new_grade.update(stage=STAGE)
    return {"schema":"galatea.c2c.bprime.seed.v1", "seed":seed, "inputs":inputs,
            "operator_sha256":PACKAGE_SHA, "plan_sha256":panel_sha, "selected_a1_model":a1["fit"],
            "N0":plan["N0"], "N_eq":plan["N_eq"], "same_questions":relative,
            "B1":{"score":b1_score, "grade":grade_b(b1_score, selection), "rows_sha256":old_complete["rows_sha256"]},
            ARM:{"score":new_score, "grade":new_grade, "rows_sha256":complete["rows_sha256"]},
            "native_and_zero_controls":controls(panel, new_rows), "training_budget":budget}


def three(references, package, operator, producer):
    results = [json_ref(ref) for ref in references]
    if (len(results) != 3 or sorted(r["seed"] for r in results) != [42, 43, 44]
            or len({r["inputs"]["a1"]["sha256"] for r in results}) != 1):
        raise ValueError("three distinct seeds with one A1 selection are required")
    fresh = [score_seed(r["inputs"], package, operator, producer) for r in results]
    if fresh != results:
        raise ValueError("declared seed assessment does not reproduce the raw returns")
    fits = [r["training_budget"][arm]["fit_sha256"] for r in fresh for arm in ("B1", "prefix16")]
    if len(set(fits)) != 6 or len({r["plan_sha256"] for r in fresh}) != 1:
        raise ValueError("one physical fit was reused or question panels differ")
    shared_keys = ("a1_fit_receipt_sha256", "a1_split_file_sha256", "parquet_sha256", "filtered_to_parquet_sha256",
                   "train_indices_sha256", "held_indices_sha256", "each_epoch_N", "steps")
    if len({tuple(r["training_budget"]["training_identity"][k] for k in shared_keys) for r in fresh}) != 1:
        raise ValueError("three seeds used different training splits or budgets")
    votes = {}
    for r in fresh:
        votes[str(r["seed"])] = {"B1":r["B1"]["grade"]["passed"], "prefix16":r["prefix16"]["grade"]["passed"],
            "direct_positive":r["same_questions"]["sign"]["positive_p_lt_0_01"],
            "within_five_percent":r["training_budget"]["within_five_percent"]}
    passed = {key:sum(v[key] for v in votes.values()) >= 2 for key in ("B1", "prefix16", "direct_positive")}
    budget_ok = all(v["within_five_percent"] for v in votes.values())
    return {"schema":"galatea.c2c.bprime.three.v1", "seeds":votes, "N0":fresh[0]["N0"], "N_eq":fresh[0]["N_eq"],
            "plan_sha256":fresh[0]["plan_sha256"], "selected_a1_model":fresh[0]["selected_a1_model"], "sources":references,
            "B1_passed":passed["B1"], "prefix16_passed":passed["prefix16"],
            "prefix16_relative_positive":passed["direct_positive"], "all_budgets_within_five_percent":budget_ok,
            "relative_attribution":"channel_comparison_within_parameter_budget" if budget_ok else "channel_and_capacity"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="action")
    one = sub.add_parser("seed", help="score an original B1 evaluation and the same seed's prefix evaluation")
    one.add_argument("--seed", type=int, choices=(42, 43, 44), required=True)
    for key in ("a1", "b1", "prefix"):
        one.add_argument("--"+key, nargs=2, required=True, metavar=("JSON", "SHA256"))
    for key in ("b1-fit", "prefix-fit"):
        one.add_argument("--"+key, type=Path, required=True, metavar="TRAINING_DIR")
    all_seeds = sub.add_parser("three", help="reassess all three seeds from their original weights and rows")
    all_seeds.add_argument("--result", action="append", nargs=2, required=True, metavar=("JSON", "SHA256"))
    for cmd in (one, all_seeds):
        cmd.add_argument("--operator", required=True, type=Path, help="expanded 315ccd97 package containing PACKAGE.json")
        cmd.add_argument("--producer", type=Path, default=HERE, help="directory containing three frozen B-prime producer modules")
        cmd.add_argument("--upstream", required=True, type=Path, help="upstream C2C at 5eac72b9")
        cmd.add_argument("--out", required=True, type=Path, help="new result JSON")
    args = parser.parse_args(argv)
    package, operator = load_operator(args.operator, args.upstream)
    from provenance import write_json
    if args.action == "seed":
        inputs = {k: reference(*getattr(args, k)) for k in ("a1", "b1", "prefix")}
        inputs.update(seed=args.seed, b1_fit=str(args.b1_fit.resolve(strict=True)), prefix_fit=str(args.prefix_fit.resolve(strict=True)))
        result = score_seed(inputs, package, operator, args.producer)
    else:
        result = three([reference(*v) for v in args.result], package, operator, args.producer)
    write_json(args.out, result)


if __name__ == "__main__":
    main()
