"""Three new joint fits; exact, explicitly reused per-slot controls. No device setup."""
from __future__ import annotations
import copy
from dataclasses import asdict
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
_NAME = "visual_joint_objective"
obj = sys.modules.get(_NAME)
if obj is None:
    _spec = importlib.util.spec_from_file_location(_NAME, HERE / "objective.py")
    obj = importlib.util.module_from_spec(_spec)
    sys.modules[_NAME] = obj
    try:
        _spec.loader.exec_module(obj)
    except BaseException:
        del sys.modules[_NAME]
        raise
elif Path(obj.__file__).resolve() != HERE / "objective.py":
    raise ImportError("joint objective belongs to another source")
ref, np, torch = obj.reference, obj.np, obj.torch
prior = ref.prior
PROFILE = "visual-joint-ranking-v1"
SEEDS = (31, 47, 73)
FIELDS = ("values", "known", "targets", "valid", "resets", "scene_slot", "context_values", "context_known")
TARGETS = {
    31: "cb4c2f97c40173354bd92663b0d1d45dee67fa26870c07c071e2eec786093632",
    47: "1544265b54734c39f25cf83ffb3f93cdd54553ffe4d1aca072d8522926d862b8",
    73: "d6df604c1618d71821629142df593a3a8b979144a279c6dd7c79246157420f99",
}
FINALS = {
    31: "26f27bd3e2f0a25fd76b328e2cc683526ec8d35d307b43052e10e73256b2d142",
    47: "8a87874a68621de6250c8e224dfa2b9d5ee53ead46404f87549627a0c77b4634",
    73: "8f2f2649dca89864338fdfa13c8e8f9af4f564b2afa3e42df3f60d765a282e8a",
}
RECEIPTS = {
    "evaluation.json": "449fa8528792e1a7e960438daef6b3d870c5eb294c579c734aebe082f0d6d1e8",
    "frozen-finals.json": "8845eabd22da10d391b1071c00d877b6392c8697207ab1f1e51661d5d16f8e46",
    "plan.json": "92520794188b104a88362b6d4615be5e012505ee6ee164003b61d6a783af6cbc",
}
RUNTIME_SHA = "e7a1d08a7b9fcda3ab1a8d36ec40bafff70a791331784b6d1c59a7288b0fc726"
ASSETS_SHA = "d4bac91cbbc20df41c8a2887447fed53825b29c7ac11f05d6d2a9138f880b867"


def exact_bytes(path, expected):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("frozen input changed: " + Path(path).name)
    return raw


def source_pins():
    return {**ref.source_pins(), **{"adaptive-visual-joint-ranking/" + n:
        hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in ("objective.py", "study.py")}}


def load_targets(path, seed):
    raw = exact_bytes(path, TARGETS[seed])
    names = {f"{r}_{s}_{k}" for r in range(16) for s in range(3) for k in FIELDS}
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        if len(archive.files) != len(names) or set(archive.files) != names:
            raise ValueError("exact original 16 x 3 target arrays required")
        examples = {(r, s): {k: archive[f"{r}_{s}_{k}"].copy() for k in FIELDS}
                    for r in range(16) for s in range(3)}
    for (r, s), ex in examples.items():
        if ex["values"].shape[0] != (1, 3, 31)[s]:
            raise ValueError("original time/slot correspondence")
        ex["scene_slot"] = int(ex["scene_slot"])
    return examples


def select_reused(evaluations, dataset):
    """Make references, never mutate or relabel the original receipt in place."""
    expected = {(split, image, variant, seed, arm)
        for split, rows in dataset.items() for image, variant, _ in rows
        for arm, seeds in (("fixed-baseline", (None,)), ("common-theta", SEEDS), ("theta", SEEDS))
        for seed in seeds}
    output, seen = [], set()
    for row in evaluations:
        if row["arm"] not in ("fixed-baseline", "common-theta", "theta"):
            continue
        key = tuple(row[k] for k in ("split", "image_id", "variant", "seed", "arm"))
        if key not in expected or key in seen or not row["complete"]:
            raise ValueError("reused evaluation cohort mismatch")
        seen.add(key)
        output.append(dict(copy.deepcopy(row),
            arm="legacy-per-slot" if row["arm"] == "theta" else row["arm"],
            evidence="REUSED", original_arm=row["arm"],
            original_evaluation_sha256=RECEIPTS["evaluation.json"]))
    if seen != expected or len(output) != 168:
        raise ValueError("all 72 direct and 96 absolute references required")
    return output


def load_reuse(dataset, encoder_key, target_archives, baseline_evidence):
    """The trusted runner supplies fresh runtime/assets snapshots, not a Boolean.

    This library cannot attest physical resource ownership. The existing target
    runner verifies that window and hashes the snapshots before this entry.
    """
    root = Path(baseline_evidence["comparison_root"])
    old = {n: json.loads(exact_bytes(root / n, sha)) for n, sha in RECEIPTS.items()}
    runtime = json.loads(exact_bytes(root.parent / "runtime-before.json", RUNTIME_SHA))
    assets = json.loads(exact_bytes(root.parent / "assets-before.json", ASSETS_SHA))
    plan = old["plan.json"]
    if (baseline_evidence["runtime"] != runtime or baseline_evidence["assets"] != assets
            or baseline_evidence["dataset_assets"] != plan["assets"]
            or plan["source_pins"] != ref.source_pins()
            or plan["delay"]["encoder_key"] != encoder_key
            or plan["delay"]["delta_hex"] != ref.DELAY_HEX
            or float(plan["delay"]["delta"]).hex() != ref.DELAY_HEX
            or plan["runtime"] != dict(torch=torch.__version__, numpy=np.__version__,
                threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads())):
        raise ValueError("reuse source/runtime/assets/input protocol mismatch; no fallback fit")
    examples = {seed: load_targets(target_archives[seed], seed) for seed in SEEDS}
    fits = {f["seed"]: f for f in old["frozen-finals.json"] if f["arm"] == "theta"}
    if set(fits) != set(SEEDS):
        raise ValueError("three original theta per-slot fits required")
    for seed, fit in fits.items():
        if (fit["profile"] != ref.PROFILE or fit["source_pins"] != ref.source_pins()
                or fit["parameter_count"] != 7752 or fit["sha256"] != FINALS[seed]
                or fit["training_targets_sha256"] != TARGETS[seed]
                or fit["training_work"] != prior.training_work(examples[seed])):
            raise ValueError("reused fit/target/work mismatch")
        exact_bytes(root / fit["path"], FINALS[seed])
    reused = select_reused(old["evaluation.json"], dataset)
    receipt = dict(original_profile=ref.PROFILE, receipts=RECEIPTS,
        runtime_sha256=RUNTIME_SHA, assets_sha256=ASSETS_SHA,
        targets={str(s): TARGETS[s] for s in SEEDS},
        control_finals={str(s): FINALS[s] for s in SEEDS},
        direct_reference="theta-continuation final with original per-slot loss",
        reused_fits=3, reused_direct_evaluations=72, reused_absolute_evaluations=96,
        original_source_pins=plan["source_pins"], runtime=plan["runtime"],
        dataset_assets=plan["assets"], delay=plan["delay"], current_snapshots_equal=True)
    return examples, fits, reused, receipt


def final_model(raw, metadata):
    saved = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    for k in ("profile", "seed", "arm", "initial", "training_targets_sha256", "training_work"):
        if saved[k] != metadata[k]:
            raise ValueError("frozen final metadata mismatch")
    model = ref.BeliefValues(mode="observed")
    model.load_state_dict(saved["state_dict"], strict=True)
    model.eval().requires_grad_(False)
    ref.check_cpu_policy(model)
    if ref.tensor_sha256(model) != metadata["tensors_sha256"]:
        raise ValueError("frozen final tensor mismatch")
    return model


def cut_diagnostics(model, examples, seed, arm):
    """Offline archive-prefix ranks; not a replay of physical/runtime selections."""
    rows = []
    with torch.inference_mode():
        for (row, slot), ex in sorted(examples.items()):
            p, y, mask = obj.sequence_scores(model, ex)
            for t in range(p.shape[0]):
                m = mask[t]
                if not m.any():
                    continue
                valid = m.reshape(-1)
                scores, labels = p[t].reshape(-1), y[t].reshape(-1)
                selected = int(scores.masked_fill(~valid, -torch.inf).argmax())
                best = float(labels[valid].max())
                selected_y = float(labels[selected])
                winners = torch.nonzero(valid & (labels >= best - 1e-6)).flatten().tolist()
                rows.append(dict(seed=seed, arm=arm, row=row, cut=slot, time=t,
                    scene_slot=ex["scene_slot"], selected=[selected // 8, selected % 8],
                    best_candidates=[[i // 8, i % 8] for i in winners],
                    regret=best-selected_y, within_original_tie=selected_y >= best-1e-6,
                    basis="offline-original-prefix-batch-slots-not-runtime-choice"))
    return rows


def compare(measurements):
    lookup = {tuple(r[k] for k in ("split", "image_id", "variant", "seed", "arm")): r
              for r in measurements}
    if len(lookup) != len(measurements):
        raise ValueError("duplicate evaluation")
    pairs, absolute, contrasts = [], [], []
    metrics = ("mean_error", "mean_unknown", "calls", "preprocess_pixels")
    for split in ("train", "dev", "test"):
        images = sorted({k[1] for k in lookup if k[0] == split})
        for image in images:
            for seed in SEEDS:
                delta = {}
                for metric in metrics:
                    delta[metric] = float(np.mean([
                        lookup[split,image,v,seed,"joint"][metric] -
                        lookup[split,image,v,seed,"legacy-per-slot"][metric] for v in (0,1)]))
                pairs.append(dict(split=split, image_id=image, seed=seed, joint_minus_legacy=delta))
        rows = [r for r in pairs if r["split"] == split]
        contrasts.append(dict(split=split, families=len(images),
            joint_minus_legacy={m: float(np.mean([r["joint_minus_legacy"][m] for r in rows])) for m in metrics},
            seeds=[dict(seed=s, joint_minus_legacy={m: float(np.mean([
                r["joint_minus_legacy"][m] for r in rows if r["seed"] == s])) for m in metrics}) for s in SEEDS]))
        for arm in ("fixed-baseline", "common-theta", "legacy-per-slot", "joint"):
            selected = [r for k,r in lookup.items() if k[0] == split and k[-1] == arm]
            absolute.append(dict(split=split, arm=arm, families=len(images),
                **{m: float(np.mean([r[m] for r in selected])) for m in metrics}))
    return dict(pairs=pairs, contrasts=contrasts, absolute=absolute,
                no_new_holdout=True, no_significance_claim=True, no_activation=True)


def run_comparison(dataset, consumer, encoder_key, output_root, *, target_archives,
                   theta_checkpoints, device, baseline_evidence):
    """Only this explicitly called study trains. Never invoke the original study."""
    prior.reference.validate_dataset(dataset)
    if set(target_archives) != set(SEEDS) or set(theta_checkpoints) != set(SEEDS):
        raise ValueError("all three frozen seeds required")
    examples, controls, reused, reuse = load_reuse(dataset, encoder_key, target_archives, baseline_evidence)
    if str(device) not in ("cuda", "cuda:0"):
        raise ValueError("formal fit uses the original cuda:0 training device")
    originals = {}
    for seed in SEEDS:
        model, pin = ref.load_theta(theta_checkpoints[seed], seed)
        if pin != controls[seed]["initial"]:
            raise ValueError("new joint must start from original theta0, not fitted control")
        originals[seed] = model, pin
    out = Path(output_root)
    out.mkdir(parents=True, exist_ok=False)
    pins = source_pins()
    prior._write(out/"reuse.json", reuse)
    prior._write(out/"plan.json", dict(profile=PROFILE, source_pins=pins, seeds=list(SEEDS),
        ranking_group="same-time-all-valid-slot-head", ranking_weight=.2, tie_tolerance=1e-6,
        horizon_seconds=2., cost_weight=.02, parameters=7752, new_fits=3, new_updates=360,
        new_evaluations=72, new_evaluation_ticks=6480, new_logical_calls_max=432,
        new_label_calls=0, new_control_fits=0, new_control_evaluations=0, reused_evaluations=168))
    finals = []
    for seed, (initial, pin) in originals.items():
        model = copy.deepcopy(initial)
        start = time.perf_counter()
        history = obj.train_joint(model, examples[seed], seed=seed, device=device)
        model.cpu().eval().requires_grad_(False)
        ref.check_cpu_policy(model)
        metadata = dict(profile=PROFILE, seed=seed, arm="joint", initial=pin,
            source_pins=pins, training_targets_sha256=TARGETS[seed], parameter_count=7752,
            training_work=prior.training_work(examples[seed]), training_seconds=time.perf_counter()-start)
        path = out/f"final-{seed}-joint.pt"
        torch.save(dict(**metadata, state_dict=model.state_dict()), path)
        prior._write(out/f"loss-{seed}-joint.json", history)
        finals.append(dict(**metadata, path=path.name,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(), tensors_sha256=ref.tensor_sha256(model)))
        if ref.tensor_sha256(initial) != pin["tensors_sha256"]:
            raise ValueError("frozen initial was mutated")
    prior._write(out/"frozen-finals.json", finals)
    models = {f["seed"]: final_model(exact_bytes(out/f["path"], f["sha256"]), f) for f in finals}
    fixed = ref.FixedArrivalConsumer(consumer, delta=reuse["delay"]["delta"], encoder_key=encoder_key)
    meter = prior.reference.MeterConsumer(fixed)
    physical_before = meter.model_calls
    measurements = list(reused)
    with (out/"decision-traces.jsonl").open("x", encoding="utf-8", newline="\n") as trace_file:
        for split in ("train", "dev", "test"):
            for image, variant, records in dataset[split]:
                for seed in SEEDS:
                    result, trace = prior.evaluate_traced(records, meter, encoder_key, models[seed], reconsider=True)
                    trial = dict(split=split, image_id=image, variant=variant, seed=seed, arm="joint")
                    for tick in trace:
                        trace_file.write(json.dumps(dict(trial=trial, **tick), allow_nan=False)+"\n")
                    trace_file.flush()
                    if not result.complete or any(x is None for x in (*result.errors, *result.unknown)):
                        raise prior.IncompleteCohort("new joint evaluation incomplete; no substituted old row")
                    measurements.append(dict(**trial, evidence="NEW", **asdict(result),
                        mean_error=ref.integrated_error(result, 3.), mean_unknown=float(np.mean(result.unknown)),
                        coverage=ref.coverage(trace)))
    if len(measurements) != 240 or meter.invocations > 432:
        raise ValueError("finite new/reused evaluation accounting")
    prior._write(out/"evaluation.json", measurements)
    prior._write(out/"comparison.json", compare(measurements))
    diagnostics = []
    root = Path(baseline_evidence["comparison_root"])
    for seed in SEEDS:
        f = controls[seed]
        control = final_model(exact_bytes(root/f["path"], FINALS[seed]), f)
        diagnostics += cut_diagnostics(control, examples[seed], seed, "legacy-per-slot")
        diagnostics += cut_diagnostics(models[seed], examples[seed], seed, "joint")
    prior._write(out/"cut-diagnostics.json", diagnostics)
    # Same immutable inputs, protocol and dependencies at completion; no retry on drift.
    load_reuse(dataset, encoder_key, target_archives, baseline_evidence)
    if source_pins() != pins:
        raise ValueError("study source changed")
    summary = dict(status="DIAGNOSTIC_ONLY", profile=PROFILE, new_fits=3, new_updates=360,
        new_evaluations=72, reused_evaluations=168, reused_direct_evaluations=72,
        new_control_fits=0, new_control_evaluations=0, new_label_calls=0,
        new_logical_calls=meter.invocations, new_physical_forwards=meter.model_calls-physical_before,
        offline_cut_records=len(diagnostics), simulated_arrival_not_native_latency=True,
        no_new_holdout=True, no_activation=True, equal_update_count_not_equal_actual_compute=True)
    prior._write(out/"summary.json", summary)
    return summary