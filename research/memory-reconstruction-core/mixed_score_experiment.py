"""Explicit one-arm mixed-score comparison; old control is diagnostic-only."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

PROCESS_STARTED = time.monotonic()

import numpy as np
import reconstruct as base
import joint_conditional as joint
import joint_conditional_check as infra
import cue_hidden_pair_experiment as old
import joint_marginal_score as mixed

ORIGINAL_PINS = {
    "joint_conditional.py": "089a17f81da531f08394d0df80f06d75811b22f0f08457165dbe6586e965f283",
    "reconstruct.py": "a105580631de225ed511353a41653455b3ee856103b6fffad7787f9d92b81057",
    "cue_hidden_pair_experiment.py": "7b654e934c0e807f88d5567b20ac5e102e9397c4beeeb68a9a98a2ac903d6bcb",
    "joint_conditional_check.py": "9afef567bf7d198f5ecc94bf038fb6b3e2a2cab2237ab0b6756add2bf26b79c9",
    "CUE-HIDDEN-PAIR-PROTOCOL.md": "756d8024abd413f3b44985c5c899dff0421fdccdc5e83afb7e3664523e3b644c",
}
OLD_FILES = {
    "ROOT-RESULT.json": "33880ede60a5bf9f77ff506fb7a70ab4a45b0c6348d9c6d35f3c6ee3c41b4e8d",
    "run/PLAN.json": "676773f4d033e74593dfca0cf5c81adcc788d758d5c6b992f7ab8e47bfae6107",
    "run/joint/arm-result.json": "f130a29348bb784689796f2930af8a2c465d59a7d727c18bc9d5926ac4d600ad",
    "run/joint/checkpoint.npz": "be5d86ada0eb6671aff058e3a9d128a678391e5bf0e6f2e1ab2691d24a1b0ab9",
    "run/joint/calibration.json": "08b71514f615060771acf086077673de373ef84bbd1f369826cefe219d8a57d1",
    "run/joint/profile.json": "a90bee1ad8573de64bbe28c0d817c4f58e8035434256e92147a22851758f270a",
    "run/joint/raw-metrics.json": "b4188a49072b3df86d89c3e185760f83a28a472424cac475ddf62225b9bf2fae",
    "run/joint/calibrated-validation.json": "fe9bf1a62d6367bedf0d66bd33274391d41bb75d7deca218d7a19a8d3fd3f6ef",
    "run/joint/visible-overlap.json": "a8a632ec99da53bf1e0e856bf37f1abd26e8f0c4e2acd0514a57989d8ca54c1c",
    "run/matched-mlp/arm-result.json": "0513422f00e402f354759dabe38ca5cb1bcadbe191e75ff16e94c27ac8ab438d",
    "run/matched-mlp/raw-metrics.json": "68abdedf6bca93857cb0d2f0f4ed74d4700b43537546efd7572eb354ffa4bd11",
    "run/matched-mlp/calibrated-validation.json": "d1ee9df0f3d63a3263884a786e60ebde0667949f7fe03fc29879f060f09b58db",
}
STREAM_SHA = "87e78739c0f4bcbad3e2d19f0b0182162f659e5fc91d656f6eae733519852582"
INITIAL_ID = "explicit-joint-conditional:4e16ac60a733b9577eac45a61b966101e3f05257889123e8df6ac60aeb68d139"
CONTROL_ID = "explicit-joint-conditional:41ca6ccfbcb3ab8c301aeab1d107dafbde60c803ff14592a53ed1daa633e3f18"
DEV_ID = "b590394d3b98144f979845b1e3b43395df9a2ec17f186587bb334077377f13b7"
RUNTIME = {"torch": "2.13.0+cu130", "numpy": "2.5.4"}
CATEGORIES = ("identifiable", "ambiguous", "no-observations")


def source_pins():
    directory = Path(__file__).resolve().parent
    names = (*ORIGINAL_PINS, "joint_marginal_score.py", "mixed_score_check.py",
             "MIXED-SCORE-PROTOCOL.md", "mixed_score_experiment.py")
    return {name: infra.sha(directory/name) for name in names}


def read_json(path):
    path = Path(path)
    if path.stat().st_size > 4_000_000:
        raise ValueError("bounded JSON input exceeded")
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=base._unique_json_object)


def configuration():
    return {"objective": mixed.OBJECTIVE, "weight": .5, "seed": 17, "architecture": [29, 228, 228, 512],
            "parameters": 176300, "batch_size": 64, "updates": 1000, "sample_exposures": 64000,
            "missing_target_exposures": 192535, "learning_rate": .001, "weight_decay": .0001,
            "control_updates": 0, "mlp_updates": 0, "mlp_inference": 0, "cpu_threads": 2,
            "runtime": RUNTIME, "training_seconds": 120, "total_seconds": 550,
            "mixed_work_seconds": 225, "control_work_seconds": 165, "cleanup_seconds": 30,
            "finalization_seconds": 100, "tree_rss_bytes": infra.ROOT_BYTES,
            "numeric_model_bytes": 4_000_000, "margin": 1e-12,
            "validation_scope": "ALREADY_INSPECTED_DEVELOPER_NOT_NEW_HOLDOUT"}


def old_inputs(root):
    """File hashes/JSON only. Never deserialize a checkpoint here."""
    root = Path(root).resolve()
    for relative, expected in OLD_FILES.items():
        if infra.sha(root/relative) != expected:
            raise ValueError(f"old input hash mismatch: {relative}")
    pins = source_pins()
    if any(pins[name] != value for name, value in ORIGINAL_PINS.items()):
        raise ValueError("original consumer/model/experiment source changed")
    receipt = read_json(root/"run/joint/arm-result.json")
    plan = read_json(root/"run/PLAN.json")
    outer = read_json(root/"ROOT-RESULT.json")
    if (receipt["state"] != "ARM_COMPLETE_NOT_ACCEPTANCE" or receipt["seed"] != 17
            or receipt["source_pins"] != ORIGINAL_PINS or plan["source_pins"] != ORIGINAL_PINS
            or plan["configuration"] != old.configuration() or receipt["initial_model_id"] != INITIAL_ID
            or receipt["model_id"] != CONTROL_ID or receipt["stream_sha256"] != STREAM_SHA
            or receipt["torch_version"] != RUNTIME["torch"] or receipt["numpy_version"] != RUNTIME["numpy"]
            or receipt["source_families"] != old.SPLIT_FAMILIES or outer["exitCode"] != 0
            or outer["sourceUnchanged"] is not True):
        raise ValueError("archived control provenance is not comparable")
    expected = {"optimizer_attempted_calls": 1000, "optimizer_calls": 1000, "optimizer_pending": False,
                "sample_exposures": 64000, "missing_target_exposures": 192535,
                "training_state": "COMPLETE", "parameters": 176300}
    if any(receipt["cost"].get(k) != v for k, v in expected.items()):
        raise ValueError("control training did not complete the frozen budget")
    return {"root": str(root), "sha256": OLD_FILES, "initial_model_id": INITIAL_ID,
            "trained_model_id": CONTROL_ID, "stream_sha256": STREAM_SHA, "dev_fingerprint": DEV_ID}


def external_root(root, control=None):
    root = Path(root).resolve()
    source = Path(__file__).resolve().parents[2]
    if root == source or source in root.parents:
        raise ValueError("runtime evidence must be outside the source tree")
    if control is not None:
        control = Path(control).resolve()
        if root == control or control in root.parents or root in control.parents:
            raise ValueError("new evidence and old evidence must be disjoint")
    infra.environment(root)
    return root


def prepare(args):
    root = external_root(args.evidence_dir, args.control_root)
    inputs = old_inputs(args.control_root)
    infra.write_json(root/"PLAN.json", {"configuration": configuration(), "source_pins": source_pins(),
                                      "inputs": inputs, "execution": "NOT_RUN"})


def verify_plan(path):
    plan = read_json(path)
    if plan["configuration"] != configuration() or plan["source_pins"] != source_pins():
        raise ValueError("frozen mixed plan/source changed")
    if plan["inputs"] != old_inputs(plan["inputs"]["root"]):
        raise ValueError("frozen control inputs changed")
    return plan


def verify_worker_owner(expected_pid, expected_creation_time):
    """A Windows venv launcher may insert intermediates: bind the live ancestor."""
    import psutil
    process = psutil.Process(os.getpid())
    chain = []
    for _ in range(16):
        process = process.parent()
        if process is None:
            break
        identity = {"pid": process.pid, "created": process.create_time()}
        chain.append(identity)
        if process.pid == expected_pid:
            if identity["created"] != expected_creation_time:
                raise ValueError("worker owner PID was reused")
            return {"worker_pid": os.getpid(), "direct_parent_pid": os.getppid(),
                    "owner_pid": expected_pid, "owner_created": expected_creation_time, "ancestors": chain}
    raise ValueError(f"worker {os.getpid()} is not descended from owner {expected_pid}")


def launch(script, arguments, root, ordinary_deadline, cleanup_deadline):
    """One owned subprocess; retained UNKNOWN prohibits further dispatch."""
    import psutil
    root, script = Path(root), Path(script).resolve()
    if script not in (Path(__file__).resolve(), Path(__file__).with_name("mixed_score_check.py").resolve()):
        raise ValueError("only the two new explicit workers may be launched")
    if ordinary_deadline <= time.monotonic() or cleanup_deadline - ordinary_deadline < 10:
        raise TimeoutError("insufficient owned-worker envelope")
    started, owned = time.monotonic(), {}
    peak, failure, settled = 0, None, False
    with (root/"worker.stdout.log").open("xb") as out, (root/"worker.stderr.log").open("xb") as err:
        process = subprocess.Popen([sys.executable, "-X", "utf8", "-B", str(script), *arguments],
                                   stdout=out, stderr=err, env=infra.environment(root),
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        def settle():
            try:
                return infra.stop_owned(process, owned)
            except BaseException:
                return False
        try:
            infra.write_json(root/"worker.launch.json", {"state": "DISPATCHED_SETTLEMENT_UNKNOWN",
                             "launcher_pid": process.pid, "parent_pid": os.getpid(),
                             "source_pins": source_pins(), "ordinary_deadline": ordinary_deadline,
                             "cleanup_deadline": cleanup_deadline})
            while process.poll() is None:
                try:
                    parent = psutil.Process(process.pid)
                    rss = psutil.Process(os.getpid()).memory_info().rss
                    for member in [parent, *parent.children(recursive=True)]:
                        try:
                            rss += member.memory_info().rss
                            owned.setdefault(member.pid, member)
                        except psutil.NoSuchProcess:
                            pass
                    peak = max(peak, rss)
                except psutil.NoSuchProcess:
                    pass
                if peak > infra.ROOT_BYTES or time.monotonic() >= ordinary_deadline:
                    failure = "RSS_BUDGET_EXCEEDED" if peak > infra.ROOT_BYTES else "DEADLINE_EXCEEDED"
                    break
                time.sleep(.05)
            if failure:
                settled = settle()
            else:
                process.wait(timeout=1)
                _, alive = psutil.wait_procs(list(owned.values()), timeout=2)
                if alive:
                    failure, settled = "OWNED_DESCENDANTS_REMAINED", settle()
                else:
                    settled = True
        except BaseException as error:
            failure, settled = f"{type(error).__name__}: {error}", settle()
        receipt = {"state": "PASS" if settled and not failure and process.returncode == 0 else
                   "FAILED" if settled else "UNKNOWN", "launcher_pid": process.pid,
                   "observed_tree_pids": sorted(owned), "returncode": process.returncode,
                   "peak_tree_rss_bytes": peak, "settled": settled, "failure": failure,
                   "elapsed_seconds": time.monotonic()-started}
        if time.monotonic() > cleanup_deadline:
            receipt.update(state="FAILED" if settled else "UNKNOWN", failure="CLEANUP_ENVELOPE_EXCEEDED")
        infra.write_json(root/"worker.supervisor.json", receipt)
        return receipt


def dataset():
    schema = base.synthetic_schema()
    examples = base.make_examples()
    splits = {s: len({e.family for e in examples if e.split == s}) for s in old.SPLIT_FAMILIES}
    if splits != old.SPLIT_FAMILIES:
        raise ValueError("source family split changed")
    fit = [e for e in examples if e.split == "train"]
    dev = old.hidden_cases(base.make_cases(examples, schema, "dev"), schema)
    validation = old.hidden_cases(base.make_cases(examples, schema, "validation"), schema)
    dev_id = base.digest([asdict(c) for c in dev if c.language == "en"])
    if dev_id != DEV_ID:
        raise ValueError("frozen developer inputs differ")
    manifest = {"source_pins": ORIGINAL_PINS, "recipe": asdict(base.FROZEN_RECIPE), "splits": splits,
                "fit_examples_sha256": base.digest([asdict(e) for e in fit]), "dev_sha256": dev_id,
                "validation_sha256": base.digest([asdict(c) for c in validation if c.language == "en"]),
                "schema": schema.fingerprint}
    # JSON-normalize tuple-valued recipe fields before later file equality.
    manifest = json.loads(json.dumps(manifest, sort_keys=True, allow_nan=False))
    return schema, fit, dev, validation, base.freeze_rare(fit, schema), manifest


def target_category(case, field):
    """Offline value-rule strata; never called by loss, predictor, or consumer."""
    if not any(case.observed_mask.values()):
        return "no-observations"
    known, cues = case.observed_mask, case.cue_values
    identified = ((field == "region" and "zone" in cues) or
                  (field == "phase" and "season" in cues) or
                  (field == "shape" and known["tone"]) or
                  (field == "tone" and known["shape"] and "zone" in cues) or
                  (field == "badge" and "beacon" in cues and cues["beacon"] != "b0"))
    return "identifiable" if identified else "ambiguous"


def counter():
    return {"missing": 0, "emitted": 0, "correct": 0, "wrong": 0, "abstained": 0,
            "raw_nll_sum": 0., "raw_brier_sum": 0., "calibrated_nll_sum": 0.,
            "calibrated_brier_sum": 0., "cases": set(), "keys": set()}


def finish(value):
    n = value["missing"]
    result = {k: v for k, v in value.items() if k not in ("cases", "keys")}
    result.update(cases=len(value["cases"]), unique_visible=len(value["keys"]),
                  state="SCORED" if n else "NO_TARGETS")
    for key in ("emitted", "correct", "wrong", "abstained"):
        result[f"{key}_per_missing"] = value[key]/n if n else None
    for key in ("raw_nll", "raw_brier", "calibrated_nll", "calibrated_brier"):
        result[key] = value[f"{key}_sum"]/n if n else None
    result["wrong_per_emitted"] = value["wrong"]/value["emitted"] if value["emitted"] else None
    return result


def stratify(root, cache, cases, schema, profile, rarity, fit_keys, deadline):
    """Original consumer outputs; new grouping/labels stay entirely offline."""
    groups = {name: counter() for name in ("all", "active", "seen", "unseen", "rare", *CATEGORIES,
              *(f"{scope}/{c}" for scope in ("seen", "unseen") for c in (*CATEGORIES, "active", "rare")),
              *(f"rare/{c}" for c in CATEGORIES),
              *(f"{scope}/rare/{c}" for scope in ("seen", "unseen") for c in CATEGORIES))}
    canonical = [c for c in cases if c.language == "en"]
    pair_groups = {name: old._counter() for name in ("seen", "unseen")}
    observed = preserved = 0
    with (root/"canonical-cases.jsonl").open("x", encoding="utf-8") as handle:
        for case in canonical:
            if time.monotonic() >= deadline:
                raise TimeoutError("offline scoring deadline exhausted")
            x = base.encode(case.observed_values, case.observed_mask, case.cue_values, schema)
            key = old.visible_key(x)
            scope = "seen" if key in fit_keys else "unseen"
            p, _, paired = cache.rows[key]
            output = base.reconstruct(case.observed_values, case.observed_mask, case.cue_values,
                                      schema, cache, case.evidence_refs, profile=profile)
            row_strata = {}
            for v, sl, item in zip(schema.fields, base._heads(schema), output["fields"]):
                if case.observed_mask[v.key]:
                    observed += 1
                    preserved += int(item["value"] == case.observed_values[v.key])
                    continue
                truth = v.categories.index(case.gold[v.key])
                category = target_category(case, v.key)
                rare = case.gold[v.key] in rarity["values"][v.key]
                row_strata[v.key] = {"category": category, "rare": rare}
                raw = old.categorical_score(p[sl], truth)
                calibrated = old.categorical_score([item["probabilities"][c] for c in v.categories], truth)
                emitted = item["status"] == "reconstructed" and item["value"] is not None
                correct = emitted and item["value"] == case.gold[v.key]
                buckets = ["all", scope, category, f"{scope}/{category}",
                           f"field/{v.key}", f"{scope}/field/{v.key}"]
                if category != "no-observations":
                    buckets += ["active", f"{scope}/active"]
                if rare:
                    buckets += ["rare", f"{scope}/rare", f"rare/{category}", f"{scope}/rare/{category}"]
                for name in buckets:
                    c = groups.setdefault(name, counter())
                    c["missing"] += 1
                    c["emitted"] += int(emitted)
                    c["correct"] += int(correct)
                    c["wrong"] += int(emitted and not correct)
                    c["abstained"] += int(not emitted)
                    for prefix, scored in (("raw", raw), ("calibrated", calibrated)):
                        for metric in ("nll_sum", "brier_sum"):
                            c[f"{prefix}_{metric}"] += scored[metric]
                    c["cases"].add(case.case_id)
                    c["keys"].add(key)
            if any(case.observed_mask.values()) and not case.observed_mask["shape"] and not case.observed_mask["tone"]:
                truth = schema.fields[0].categories.index(case.gold["shape"])*4 + schema.fields[1].categories.index(case.gold["tone"])
                old._add(pair_groups[scope], old.categorical_score(paired, truth))
            handle.write(json.dumps({"case_id": case.case_id, "family": case.family, "language": "en",
                                    "scenario": case.scenario, "visible_key": key, "fit_membership": scope,
                                    "strata": row_strata, "gold": case.gold, "output": output,
                                    "raw_marginals": p.tolist(), "raw_pair": paired.tolist()},
                                   sort_keys=True, allow_nan=False)+"\n")
    result = {"groups": {k: finish(v) for k, v in groups.items()},
              "pair": {k: old._finish(v) for k, v in pair_groups.items()},
              "observed": observed, "preserved": preserved, "canonical_cases": len(canonical),
              "case_file_sha256": infra.sha(root/"canonical-cases.jsonl"),
              "note": "OFFLINE_ONLY_VALUE_RULE_IDENTIFIABILITY_NOT_FINITE_MASK_POSTERIOR"}
    expected = {"all": 6000, "active": 3600, "no-observations": 2400}
    if any(result["groups"][k]["missing"] != n for k, n in expected.items()) or len(canonical) != 1600:
        raise ValueError("canonical target/case denominator changed")
    if observed != preserved or result["groups"]["no-observations"]["emitted"] != 0:
        raise ValueError("original observation/zero-observation behavior changed")
    if result["groups"]["seen"]["unique_visible"] != 384 or result["groups"]["unseen"]["unique_visible"] != 356:
        raise ValueError("visible-condition membership differs from original stream")
    if sum(item["count"] for item in result["pair"].values()) != 272:
        raise ValueError("active pair denominator changed")
    return result


def worker(args):
    started, root = time.monotonic(), Path(args.evidence_dir).resolve()
    plan = verify_plan(args.plan)
    attempt = read_json(Path(args.plan).parent/"RUN-ATTEMPT.json")
    if args.parent_pid != attempt["pid"] or infra.sha(args.plan) != attempt["plan_sha256"]:
        raise ValueError("formal worker must belong to this explicit comparison")
    owner = verify_worker_owner(attempt["pid"], attempt["owner_created"])
    infra.write_json(root/"worker.ownership.json", owner)
    torch = infra.configure_cpu(root)
    if {"torch": torch.__version__, "numpy": np.__version__} != RUNTIME:
        raise ValueError("runtime differs from frozen control")
    original = Path(plan["inputs"]["root"])
    model = None
    result = {"state": "RUNNING", "role": args.role, "worker_pid": os.getpid(),
              "parent_pid": os.getppid(), "source_pins": plan["source_pins"], "runtime": RUNTIME}
    stream, fit_keys = hashlib.sha256(), set()
    try:
        schema, fit, dev, validation, rarity, inputs = dataset()
        infra.write_json(root/"input-manifest.json", inputs)
        if args.role == "mixed":
            model = joint.JointConditional(schema, 17)
            if joint.model_identity(model) != INITIAL_ID:
                raise ValueError("mixed initialization is not the matched control initialization")
            if model.cost["model_storage_bytes"] > 4_000_000:
                raise ValueError("numeric model budget exceeded")
            def batches():
                for x, y, missing in base.training_stream(fit, schema, 17, base.FROZEN_RECIPE):
                    x = old.hide_cues(x, schema)
                    for array in (np.asarray(x, dtype="<f4"), np.asarray(y, dtype="<i8"), missing.astype(np.uint8)):
                        stream.update(array.tobytes())
                    fit_keys.update(old.visible_key(row) for row in x)
                    yield x, y, missing
            def observer(stage, cost):
                infra.append_event(root, stage, {"cost": cost})
                if time.monotonic() >= args.deadline:
                    raise TimeoutError("mixed worker deadline exhausted")
            mixed.fit_mixed(model, batches(), updates=1000, batch_size=64,
                            max_seconds=120., observer=observer)
            if (stream.hexdigest() != STREAM_SHA or model.cost["sample_exposures"] != 64000
                    or model.cost["missing_target_exposures"] != 192535 or len(fit_keys) != 19023
                    or joint.model_identity(model) == INITIAL_ID):
                raise ValueError("completed mixed training is not the frozen matched stream/budget")
            key_sha = infra.write_json(root/"fit-visible-keys.json", {"stream_sha256": stream.hexdigest(),
                        "sample_exposures": 64000, "missing_target_exposures": 192535, "keys": sorted(fit_keys)})
            result.update(initial_model_id=INITIAL_ID, stream_sha256=stream.hexdigest(), fit_keys_sha256=key_sha)
        else:
            fresh = Path(args.plan).parent/"mixed"
            fresh_receipt = read_json(fresh/"arm-result.json")
            if fresh_receipt["state"] != "ARM_COMPLETE_NOT_ACCEPTANCE" or fresh_receipt["role"] != "mixed":
                raise ValueError("control diagnostic requires the completed single mixed arm")
            if infra.sha(fresh/"fit-visible-keys.json") != fresh_receipt["fit_keys_sha256"]:
                raise ValueError("offline fit membership hash changed")
            membership = read_json(fresh/"fit-visible-keys.json")
            fit_keys = set(membership["keys"])
            if (membership["stream_sha256"] != STREAM_SHA or len(fit_keys) != 19023
                    or len(fit_keys) != len(membership["keys"]) or any(not base._sha256_hex(k) for k in fit_keys)
                    or read_json(fresh/"input-manifest.json") != inputs):
                raise ValueError("control and mixed input/membership mismatch")
            # This one load is a NEW diagnostic consumption, never a resume.
            infra.write_json(root/"CONTROL-LOAD-ATTEMPT.json", {"state": "CONSUMED_NO_RETRY_ZERO_UPDATES",
                             "checkpoint_sha256": OLD_FILES["run/joint/checkpoint.npz"], "model_id": CONTROL_ID})
            model = joint.load_checkpoint(original/"run/joint/checkpoint.npz", OLD_FILES["run/joint/checkpoint.npz"])
            if model.model_id != CONTROL_ID or model.cost["optimizer_calls"] != 0:
                raise ValueError("control load identity/update mismatch")
            result.update(stream_sha256=STREAM_SHA, fit_keys_sha256=fresh_receipt["fit_keys_sha256"],
                          reused_training_receipt=model.loaded_training_receipt,
                          diagnostic="NEW_ZERO_UPDATE_CONSUMPTION_NOT_RESUME")
        before = joint.model_identity(model)
        cache = old.PredictionCache(model)
        cache.materialize(dev, args.deadline)
        if args.role == "mixed":
            profile, grid = base.calibrate(cache, dev, schema)
        else:
            calibration = read_json(original/"run/joint/calibration.json")
            profile, grid = base.CalibrationProfile(**calibration["profile"]), calibration["grid"]
        if time.monotonic() >= args.deadline:
            raise TimeoutError("calibration exceeded worker deadline")
        cache.materialize(validation, args.deadline)
        raw = cache.score(validation)
        calibrated = base.evaluate(cache, validation, schema, profile, rarity)
        if args.role == "control":
            old_calibrated = read_json(original/"run/joint/calibrated-validation.json")
            if (raw != read_json(original/"run/joint/raw-metrics.json")
                    or calibrated["prediction_digest"] != old_calibrated["prediction_digest"]
                    or calibrated["metrics"] != old_calibrated["metrics"]):
                raise ValueError("old control raw/output equivalence failed; no comparable strata")
            result["control_equivalence"] = "EXACT_RAW_METRICS_AND_CALIBRATED_OUTPUT_DIGEST"
        strata = stratify(root, cache, validation, schema, profile, rarity, fit_keys, args.deadline)
        canonical = calibrated["metrics"]["language"]["en"]
        if (strata["groups"]["all"]["correct"] != canonical["correct_emitted"]
                or strata["groups"]["all"]["wrong"] != canonical["wrong_emitted"]
                or strata["groups"]["all"]["missing"] != canonical["missing"]):
            raise ValueError("offline grouping disagrees with original consumer aggregate")
        if joint.model_identity(model) != before or (args.role == "control" and model.cost["optimizer_calls"] != 0):
            raise ValueError("evaluation changed model weights")
        infra.write_json(root/"calibration.json", {"profile": asdict(profile), "grid": grid})
        infra.write_json(root/"raw-metrics.json", raw)
        infra.write_json(root/"calibrated-validation.json", calibrated)
        infra.write_json(root/"strata.json", strata)
        if args.role == "mixed":
            result["checkpoint"] = joint.save_checkpoint(root/"checkpoint.npz", model)
        verify_plan(args.plan)
        if time.monotonic() >= args.deadline:
            raise TimeoutError("worker deadline exhausted at publication")
        result.update(state="ARM_COMPLETE_NOT_ACCEPTANCE", model_id=model.model_id,
                      calibration_profile=asdict(profile), input_manifest_sha256=infra.sha(root/"input-manifest.json"),
                      raw_summary={"pair": raw["pair"], "marginal_all_missing": raw["marginal_all_missing"]},
                      strata_sha256=infra.sha(root/"strata.json"), checkpoint_roundtrip="NOT_RUN")
    except BaseException as error:
        result.update(state="UNKNOWN" if model is not None and model.cost["optimizer_pending"] else "FAILED",
                      error=f"{type(error).__name__}: {error}")
        raise
    finally:
        result["elapsed_seconds"] = time.monotonic()-started
        if model is not None:
            result["cost"] = dict(model.cost)
        infra.write_json(root/"arm-result.json", result)


def decision(a, b, reference, a_strata, b_strata):
    """Only the preregistered matched missing-denominator inequalities."""
    eps = 1e-12
    if (a["state"] != "ARM_COMPLETE_NOT_ACCEPTANCE" or b["state"] != "ARM_COMPLETE_NOT_ACCEPTANCE"
            or b.get("control_equivalence") != "EXACT_RAW_METRICS_AND_CALIBRATED_OUTPUT_DIGEST"
            or a["stream_sha256"] != STREAM_SHA or b["stream_sha256"] != STREAM_SHA
            or a["input_manifest_sha256"] != b["input_manifest_sha256"]
            or a["fit_keys_sha256"] != b["fit_keys_sha256"] or b["cost"]["optimizer_calls"] != 0
            or a["cost"]["optimizer_calls"] != 1000):
        return {"state": "UNKNOWN_INCOMPARABLE", "reason": "provenance or completion mismatch"}
    tests = {}
    for group in ("pair", "marginal_all_missing"):
        x, y = a["raw_summary"][group], b["raw_summary"][group]
        if not x["count"] or x["count"] != y["count"]:
            return {"state": "UNKNOWN_INCOMPARABLE", "reason": f"{group} denominator"}
        for metric in ("nll", "brier"):
            if not all(np.isfinite(z[metric]) for z in (x, y)):
                return {"state": "UNKNOWN_INCOMPARABLE", "reason": "nonfinite raw score"}
            tests[f"{group}_{metric}_nonworse"] = x[metric] <= y[metric]+eps
            if group == "pair":
                if reference[group]["count"] != x["count"] or not np.isfinite(reference[group][metric]):
                    return {"state": "UNKNOWN_INCOMPARABLE", "reason": "MLP reference denominator/score"}
                tests[f"pair_{metric}_still_better_than_mlp"] = x[metric] < reference[group][metric]-eps
    ga, gb = a_strata["groups"], b_strata["groups"]
    for group in ("unseen/identifiable", "ambiguous", "unseen/ambiguous"):
        x, y = ga[group], gb[group]
        if not x["missing"] or x["missing"] != y["missing"]:
            return {"state": "UNKNOWN_NO_MATCHED_TARGETS", "reason": group}
    x, y = ga["unseen/identifiable"], gb["unseen/identifiable"]
    tests["unseen_identifiable_pareto"] = (x["correct"] >= y["correct"] and x["wrong"] <= y["wrong"]
                                           and (x["correct"] > y["correct"] or x["wrong"] < y["wrong"]))
    for group in ("ambiguous", "unseen/ambiguous"):
        tests[f"{group}_wrong_nonworse"] = ga[group]["wrong"] <= gb[group]["wrong"]
    tests["original_observations_and_zero_gate"] = all(
        s["observed"] == s["preserved"] and s["groups"]["no-observations"]["emitted"] == 0
        for s in (a_strata, b_strata))
    return {"state": "SINGLE_SEED_DEVELOPER_CORE_GAIN" if all(tests.values()) else "NEGATIVE_OR_TRADEOFF",
            "criteria": tests, "acceptance": "NOT_NEW_HOLDOUT_SEALED_OR_PRODUCTION",
            "denominator_note": "canonical full missing targets; no exclusion of abstentions"}


def run(args):
    import psutil
    root = external_root(args.evidence_dir)
    path = root/"PLAN.json"
    plan = verify_plan(path)
    external_root(root, plan["inputs"]["root"])
    deadline = PROCESS_STARTED+550
    infra.write_json(root/"RUN-ATTEMPT.json", {"state": "CONSUMED_NO_AUTOMATIC_RETRY", "pid": os.getpid(),
                     "owner_created": psutil.Process(os.getpid()).create_time(),
                     "started": PROCESS_STARTED, "configuration": configuration(), "plan_sha256": infra.sha(path)})
    result = {"state": "INCOMPLETE", "workers": {}, "source_pins": source_pins(), "configuration": configuration()}
    try:
        for role, seconds in (("mixed", 225), ("control", 165)):
            start = time.monotonic()
            if start+seconds+30 > deadline-100:
                raise TimeoutError(f"insufficient full {role} and finalization budget")
            destination = root/role
            destination.mkdir(exist_ok=False)
            (destination/"INDEX.md").write_text(f"# {role}: synthetic mixed-score comparison\n", encoding="utf-8")
            (destination/"tmp").mkdir()
            receipt = launch(__file__, ["worker", "--role", role, "--evidence-dir", str(destination),
                                      "--plan", str(path), "--parent-pid", str(os.getpid()),
                                      "--deadline", str(start+seconds)], destination, start+seconds, start+seconds+30)
            result["workers"][role] = receipt
            if receipt["state"] != "PASS":
                result["state"] = "UNKNOWN" if receipt["state"] == "UNKNOWN" else "INCOMPLETE"
                raise RuntimeError(f"{role} failed/unknown; no later dispatch")
            if read_json(destination/"arm-result.json")["state"] != "ARM_COMPLETE_NOT_ACCEPTANCE":
                raise RuntimeError(f"{role} did not complete")
        a, b = (read_json(root/role/"arm-result.json") for role in ("mixed", "control"))
        for role, receipt in (("mixed", a), ("control", b)):
            if infra.sha(root/role/"strata.json") != receipt["strata_sha256"]:
                raise ValueError("completed strata changed")
        reference = read_json(Path(plan["inputs"]["root"])/"run/matched-mlp/raw-metrics.json")
        result["comparison"] = decision(a, b, reference, read_json(root/"mixed/strata.json"),
                                        read_json(root/"control/strata.json"))
        verify_plan(path)
        if time.monotonic() >= deadline:
            raise TimeoutError("comparison finalization exceeded 550 seconds")
        result["state"] = "COMPARISON_COMPLETE_NOT_PLATFORM_ACCEPTANCE"
    except BaseException as error:
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result["elapsed_seconds"] = time.monotonic()-PROCESS_STARTED
        if result["elapsed_seconds"] > 550:
            result["state"] = "INCOMPLETE_TOTAL_ENVELOPE_EXCEEDED"
        infra.write_json(root/"ROOT-RESULT.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "run", "worker"):
        command = commands.add_parser(name)
        command.add_argument("--evidence-dir", required=True)
        if name == "prepare":
            command.add_argument("--control-root", required=True)
        if name == "worker":
            command.add_argument("--role", choices=("mixed", "control"), required=True)
            command.add_argument("--plan", required=True)
            command.add_argument("--parent-pid", type=int, required=True)
            command.add_argument("--deadline", type=float, required=True)
    args = parser.parse_args()
    {"prepare": prepare, "run": run, "worker": worker}[args.command](args)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
