"""Two fresh cue-hidden arms. Import and arithmetic self-test never load torch."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import zipfile

PROCESS_STARTED = time.monotonic()

import numpy as np
import reconstruct as base
import joint_conditional as joint
import joint_conditional_check as infra

SEED = 17
ARMS = ("joint", "matched-mlp")
MLP_KIND = "cue-hidden-marginal-55-384-382-20/v1"
MLP_FORMAT = "cue-hidden-matched-mlp-checkpoint/v1"
MLP_ARCH = (55, 384, 382, 20)
MLP_PARAMETERS = 176_234
MLP_MACS = 175_448
NLL_FLOOR = 1e-12
MARGIN = 1e-12
SPLIT_FAMILIES = {"train": 153, "dev": 53, "validation": 50}


def source_pins():
    root = Path(__file__).resolve().parent
    return {name: infra.sha(root/name) for name in
            ("cue_hidden_pair_experiment.py", "CUE-HIDDEN-PAIR-PROTOCOL.md",
             "joint_conditional.py", "joint_conditional_check.py", "reconstruct.py")}


def cue_coordinates(schema):
    joint._schema(schema)
    coordinates = []
    offset = sum(len(v.categories)+1 for v in schema.fields)
    for variable in schema.cues:
        width = len(variable.categories)+1
        if variable.key in ("switch_a", "switch_b"):
            if variable.categories != ("off", "on"):
                raise ValueError("hidden cue vocabulary changed")
            coordinates.extend(range(offset, offset+width))
        offset += width
    if coordinates != list(range(26, 32)) or offset != 55:
        raise ValueError("frozen named cue layout differs from schema")
    return np.asarray(coordinates, dtype=np.int64)


def hide_cues(x, schema):
    x = base._encoded_batch(x, schema)
    hidden = cue_coordinates(schema)
    result = x.copy()
    result[:, hidden] = 0
    preserved = np.ones(schema.input_width, dtype=bool)
    preserved[hidden] = False
    if not np.array_equal(result[:, preserved], x[:, preserved]):
        raise AssertionError("cue intervention changed another coordinate")
    base._encoded_batch(result, schema)
    return result


def visible_key(row):
    return hashlib.sha256(np.asarray(row, dtype="<f4").tobytes()).hexdigest()


def hidden_cases(cases, schema):
    cue_coordinates(schema)
    result = []
    for case in cases:
        cues = {key: value for key, value in case.cue_values.items()
                if key not in ("switch_a", "switch_b")}
        new = replace(case, cue_values=cues)
        before = base.encode(case.observed_values, case.observed_mask, case.cue_values, schema)
        after = base.encode(new.observed_values, new.observed_mask, new.cue_values, schema)
        if not np.array_equal(hide_cues(before[None], schema)[0], after):
            raise AssertionError("mapping and encoded cue interventions disagree")
        result.append(new)
    return result


def clamp_marginals(probabilities, x, schema):
    x, values, known, _ = joint.visible_arrays(x, schema)
    p = np.asarray(probabilities, dtype=np.float64).copy()
    if p.shape != (len(x), 20) or not np.isfinite(p).all() or np.any(p < 0):
        raise ValueError("invalid marginal probabilities")
    for j, sl in enumerate(base._heads(schema)):
        if not np.allclose(p[:, sl].sum(1), 1, atol=1e-6, rtol=0):
            raise ValueError("marginal normalization failed")
        p[np.ix_(known[:, j], np.arange(sl.start, sl.stop))] = np.eye(joint.CARDS[j])[values[known[:, j], j]]
    return p


def joint_pair(log_probabilities, schema):
    joint._schema(schema)
    logp = np.asarray(log_probabilities, dtype=np.float64)
    if (logp.ndim != 2 or logp.shape[1] != 512 or np.isnan(logp).any() or np.isposinf(logp).any()):
        raise ValueError("invalid joint log probabilities")
    p = np.exp(logp)
    if not np.allclose(p.sum(1), 1, atol=1e-6, rtol=0):
        raise ValueError("joint normalization failed")
    # Only the schema Cartesian ordering is used; no generator support rule.
    return p.reshape((len(p), *joint.CARDS)).sum(axis=(3, 4, 5, 6)).reshape(len(p), 8)


def product_pair(probabilities, schema):
    joint._schema(schema)
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 20:
        raise ValueError("expected original marginal width")
    return (p[:, :2, None]*p[:, None, 2:6]).reshape(len(p), 8)


def categorical_score(probabilities, truth):
    p = np.asarray(probabilities, dtype=np.float64)
    if (p.ndim != 1 or not np.isfinite(p).all() or np.any(p < 0) or
            abs(float(p.sum())-1) > 1e-6 or not 0 <= truth < len(p)):
        raise ValueError("invalid categorical scoring input")
    target = np.zeros(len(p))
    target[truth] = 1
    return {"count": 1, "nll_sum": -math.log(max(float(p[truth]), NLL_FLOOR)),
            "brier_sum": float(np.square(p-target).sum()),
            "floor_hits": int(p[truth] < NLL_FLOOR)}


def _counter():
    return dict(count=0, nll_sum=0., brier_sum=0., floor_hits=0)


def _add(counter, increment):
    for key in increment:
        counter[key] = counter.get(key, 0)+increment[key]


def _finish(counter):
    return {**counter, "nll": counter["nll_sum"]/counter["count"] if counter["count"] else None,
            "brier": counter["brier_sum"]/counter["count"] if counter["count"] else None}


def raw_scores(cases, p, pairs, schema):
    """Gold and the public relation appear only here, after prediction."""
    if len(cases) != len(p) or np.asarray(pairs).shape != (len(cases), 8):
        raise ValueError("score rows mismatch")
    marginal, active_marginal, pair = _counter(), _counter(), _counter()
    fields, families, visible, scenarios = {}, {}, {}, {}
    impossible_sum = 0.
    for index, case in enumerate(cases):
        if case.language != "en":
            raise ValueError("raw scores use canonical-en rows only")
        active = bool(any(case.observed_mask.values()) and case.evidence_refs)
        for variable, sl in zip(schema.fields, base._heads(schema)):
            if case.observed_mask[variable.key]:
                continue
            truth = variable.categories.index(case.gold[variable.key])
            increment = categorical_score(p[index, sl], truth)
            _add(marginal, increment)
            _add(fields.setdefault(variable.key, _counter()), increment)
            if active:
                _add(active_marginal, increment)
        if active and not case.observed_mask["shape"] and not case.observed_mask["tone"]:
            truth = schema.fields[0].categories.index(case.gold["shape"])*4 + schema.fields[1].categories.index(case.gold["tone"])
            increment = categorical_score(pairs[index], truth)
            _add(pair, increment)
            _add(families.setdefault(case.family, _counter()), increment)
            key = visible_key(base.encode(case.observed_values, case.observed_mask, case.cue_values, schema))
            _add(visible.setdefault(key, _counter()), increment)
            _add(scenarios.setdefault(case.scenario, _counter()), increment)
            zone = schema.cues[2].categories.index(case.cue_values["zone"])
            impossible_sum += sum(float(pairs[index, s*4+t]) for s in range(2) for t in range(4)
                                  if t != s+2*zone)
    return {"raw_temperature": 1, "canonical_rows": len(cases),
            "marginal_all_missing": _finish(marginal), "marginal_active_missing": _finish(active_marginal),
            "marginal_fields": {k: _finish(v) for k, v in fields.items()},
            "pair": {**_finish(pair), "impossible_mass_sum": impossible_sum,
                     "impossible_mass": impossible_sum/pair["count"] if pair["count"] else None},
            "pair_by_family": {k: _finish(v) for k, v in families.items()},
            "pair_by_visible_group": {k: _finish(v) for k, v in visible.items()},
            "pair_by_scenario": {k: _finish(v) for k, v in scenarios.items()},
            "group_note": "overlapping groupings, not independent samples; source split is not visible-disjoint"}


class MatchedMLP:
    kind = MLP_KIND

    def __init__(self, schema, seed=SEED):
        self.schema, self.seed, self.device = joint._schema(schema), seed, "cpu"
        if type(seed) is not int or seed != SEED:
            raise ValueError("matched arm freezes seed17")
        torch = base._torch()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.network = torch.nn.Sequential(
                torch.nn.Linear(55, 384, dtype=torch.float32), torch.nn.ReLU(),
                torch.nn.Linear(384, 382, dtype=torch.float32), torch.nn.ReLU(),
                torch.nn.Linear(382, 20, dtype=torch.float32))
        if sum(p.numel() for p in self.network.parameters()) != MLP_PARAMETERS:
            raise ValueError("matched MLP architecture mismatch")
        self.trained = False
        self.loaded_training_receipt = None
        self.model_id = f"untrained:{MLP_KIND}:17"
        self.cost = dict(parameters=MLP_PARAMETERS, model_storage_bytes=MLP_PARAMETERS*4,
                         forward_macs_per_sample=MLP_MACS, forward_calls=0, forward_sample_calls=0,
                         forward_completed_calls=0, backward_calls=0, backward_completed_calls=0,
                         optimizer_attempted_calls=0, optimizer_calls=0, optimizer_pending=False,
                         sample_exposures=0, missing_target_exposures=0, training_seconds=None,
                         training_state="NOT_RUN")

    def predict_batch(self, x):
        x, _, known, _ = joint.visible_arrays(x, self.schema)
        if not np.array_equal(hide_cues(x, self.schema), x):
            raise ValueError("matched model received a non-redacted cue")
        probabilities = base._uniform(self.schema, len(x))
        support = np.full((len(x), 6), self.trained, dtype=bool)
        support[~known.any(1)] = False
        active = known.any(1) & ~known.all(1)
        if self.trained and active.any():
            torch = base._torch()
            self.network.eval()
            with torch.inference_mode():
                self.cost["forward_calls"] += 1
                self.cost["forward_sample_calls"] += int(active.sum())
                logits = self.network(torch.tensor(x[active].copy(), dtype=torch.float32))
                self.cost["forward_completed_calls"] += 1
                probabilities[active] = torch.cat([logits[:, sl].softmax(1) for sl in base._heads(self.schema)], 1).double().numpy()
        return base.Prediction(clamp_marginals(probabilities, x, self.schema), support)


def identity(model):
    if isinstance(model, joint.JointConditional):
        return joint.model_identity(model)
    h = hashlib.sha256(base.digest({"kind": MLP_KIND, "architecture": MLP_ARCH,
                                    "schema": model.schema.fingerprint}).encode())
    for name, tensor in sorted(model.network.state_dict().items()):
        value = tensor.detach().numpy()
        if value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError("invalid matched state")
        h.update(name.encode())
        h.update(np.asarray(value, dtype="<f4").tobytes())
    return f"{MLP_KIND}:{h.hexdigest()}"


def save_model(path, model):
    if isinstance(model, joint.JointConditional):
        return joint.save_checkpoint(path, model)
    if not model.trained or model.model_id != identity(model) or model.cost["optimizer_pending"]:
        raise ValueError("cannot save incomplete/mutated matched model")
    metadata = {"format": MLP_FORMAT, "architecture": MLP_ARCH, "seed": SEED,
                "schema_fingerprint": model.schema.fingerprint, "model_id": model.model_id,
                "training_receipt": model.cost, "source_pins": source_pins()}
    arrays = {name: value.detach().numpy() for name, value in model.network.state_dict().items()}
    arrays["metadata"] = np.frombuffer(json.dumps(metadata, sort_keys=True, allow_nan=False).encode(), dtype=np.uint8)
    with Path(path).open("xb") as handle:
        np.savez_compressed(handle, **arrays)
    return {"path": str(path), "sha256": infra.sha(path), "model_id": model.model_id}


def load_model(arm, path, expected_sha):
    if arm == "joint":
        return joint.load_checkpoint(path, expected_sha)
    if arm != "matched-mlp" or not base._sha256_hex(expected_sha) or Path(path).stat().st_size > 4_000_000:
        raise ValueError("invalid matched checkpoint admission")
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha:
        raise ValueError("matched checkpoint SHA mismatch")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if sum(row.file_size for row in archive.infolist()) > 4_000_000:
            raise ValueError("expanded matched checkpoint exceeds bound")
    with np.load(io.BytesIO(data), allow_pickle=False) as stored:
        raw = stored["metadata"]
        if raw.dtype != np.uint8 or raw.ndim != 1 or raw.size > 32_768:
            raise ValueError("invalid matched metadata")
        meta = json.loads(raw.tobytes().decode(), object_pairs_hook=base._unique_json_object)
        if (set(meta) != {"format", "architecture", "seed", "schema_fingerprint", "model_id", "training_receipt", "source_pins"}
                or meta["format"] != MLP_FORMAT or meta["architecture"] != list(MLP_ARCH)
                or type(meta["seed"]) is not int or meta["seed"] != SEED
                or meta["schema_fingerprint"] != base.synthetic_schema().fingerprint):
            raise ValueError("matched exact architecture/schema mismatch")
        receipt = meta["training_receipt"]
        if (receipt.get("training_state") != "COMPLETE" or receipt.get("optimizer_pending") is not False
                or receipt.get("optimizer_calls") != 1000 or receipt.get("optimizer_attempted_calls") != 1000
                or receipt.get("sample_exposures") != 64_000):
            raise ValueError("matched training receipt incomplete")
        if meta["source_pins"] != source_pins():
            raise ValueError("matched checkpoint was not created by this frozen experiment source")
        model = MatchedMLP(base.synthetic_schema())
        template = model.network.state_dict()
        if set(stored.files) != set(template) | {"metadata"}:
            raise ValueError("matched tensor keys mismatch")
        torch = base._torch()
        tensors = {}
        for name, tensor in template.items():
            value = stored[name]
            if value.shape != tuple(tensor.shape) or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError("matched tensor shape/dtype/value mismatch")
            tensors[name] = torch.from_numpy(value.copy())
        model.network.load_state_dict(tensors, strict=True)
    model.model_id = identity(model)
    if model.model_id != meta["model_id"]:
        raise ValueError("matched content identity mismatch")
    model.trained, model.loaded_training_receipt = True, receipt
    return model


def train(model, examples, root, deadline):
    """Only explicit arm workers call this shared fresh two-arm training loop."""
    torch = base._torch()
    start = time.monotonic()
    training_deadline = min(deadline, start+120)
    stream_hash = hashlib.sha256()
    keys = set()
    model.cost["training_state"] = "RUNNING"
    def guard(stage):
        model.cost["training_seconds"] = time.monotonic()-start
        infra.append_event(root, stage, {"cost": dict(model.cost)})
        if time.monotonic() >= training_deadline:
            raise TimeoutError("training/arm deadline exhausted")
    try:
        optimizer = torch.optim.AdamW(model.network.parameters(), lr=.001, weight_decay=.0001)
        model.network.train()
        for original_x, y, missing in base.training_stream(examples, model.schema, SEED, base.FROZEN_RECIPE):
            guard("before_batch")
            if model.cost["optimizer_attempted_calls"] >= 1000 or len(original_x) != 64:
                raise ValueError("frozen training budget mismatch")
            x = hide_cues(original_x, model.schema)
            joint._targets(x, y, missing, model.schema)
            for array in (np.asarray(x, dtype="<f4"), np.asarray(y, dtype="<i8"), missing.astype(np.uint8)):
                stream_hash.update(array.tobytes())
            keys.update(visible_key(row) for row in x)
            model.cost["sample_exposures"] += len(x)
            model.cost["missing_target_exposures"] += int(missing.sum())
            optimizer.zero_grad(set_to_none=True)
            model.cost["forward_calls"] += 1
            model.cost["forward_sample_calls"] += len(x)
            network_input = x[:, 26:] if isinstance(model, joint.JointConditional) else x
            logits = model.network(torch.tensor(network_input.copy(), dtype=torch.float32))
            model.cost["forward_completed_calls"] += 1
            if isinstance(model, joint.JointConditional):
                loss = joint.joint_nll(logits, x, y, missing, model.schema)
            else:
                targets = torch.tensor(y, dtype=torch.long)
                mask = torch.tensor(missing, dtype=torch.bool)
                terms = torch.stack([torch.nn.functional.cross_entropy(logits[:, sl], targets[:, j], reduction="none")
                                     for j, sl in enumerate(base._heads(model.schema))], 1)
                loss = (terms*mask).sum()/mask.sum()
            if not bool(torch.isfinite(loss)):
                raise ValueError("nonfinite training loss")
            model.cost["backward_calls"] += 1
            loss.backward()
            model.cost["backward_completed_calls"] += 1
            if any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in model.network.parameters()):
                raise ValueError("missing/nonfinite gradient")
            guard("before_optimizer")
            model.cost["optimizer_attempted_calls"] += 1
            model.cost["optimizer_pending"] = True
            infra.append_event(root, "optimizer_pending", {"cost": dict(model.cost)})
            optimizer.step()
            model.cost["optimizer_calls"] += 1
            model.cost["optimizer_pending"] = False
            model.cost["final_loss"] = float(loss.detach())
            guard("optimizer_completed")
        if model.cost["optimizer_calls"] != 1000 or model.cost["sample_exposures"] != 64_000:
            raise ValueError("incomplete equal-exposure arm")
        model.model_id, model.trained = identity(model), True
        model.cost["training_state"] = "COMPLETE"
        return stream_hash.hexdigest(), keys
    except BaseException:
        model.cost["training_state"] = "UNKNOWN" if model.cost["optimizer_pending"] else "FAILED"
        raise
    finally:
        model.cost["training_seconds"] = time.monotonic()-start
        infra.append_event(root, "training_exit", {"cost": dict(model.cost)})


class PredictionCache:
    """Canonical visible keys only; original calibration reads cached marginals."""
    def __init__(self, model):
        self.model = model
        self.schema, self.model_id, self.trained = model.schema, model.model_id, model.trained
        self.cost, self.device, self.kind = model.cost, "cpu", model.kind
        self.rows = {}

    def materialize(self, cases, deadline):
        pending = {}
        for case in cases:
            if case.language != "en":
                continue
            x = base.encode(case.observed_values, case.observed_mask, case.cue_values, self.schema)
            if not np.array_equal(hide_cues(x[None], self.schema)[0], x):
                raise ValueError("case contains a hidden cue")
            key = visible_key(x)
            if key not in self.rows:
                pending[key] = x
        items = list(pending.items())
        for start in range(0, len(items), 128):
            if time.monotonic() >= deadline:
                raise TimeoutError("prediction deadline exhausted")
            batch = items[start:start+128]
            x = np.stack([value for _, value in batch])
            prediction = self.model.predict_batch(x)
            p = clamp_marginals(prediction.probabilities, x, self.schema)
            pair = (joint_pair(prediction.joint_log_probabilities, self.schema)
                    if isinstance(prediction, joint.JointPrediction) else product_pair(p, self.schema))
            for (key, _), marginals, support, paired in zip(batch, p, prediction.supported, pair):
                self.rows[key] = (marginals.copy(), support.copy(), paired.copy())

    def predict_batch(self, x):
        x = base._encoded_batch(x, self.schema)
        rows = [self.rows[visible_key(row)] for row in x]
        if not rows:
            return base.Prediction(np.empty((0, 20)), np.empty((0, 6), bool))
        return base.Prediction(np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows]))

    def score(self, cases):
        canonical = [case for case in cases if case.language == "en"]
        rows = [self.rows[visible_key(base.encode(c.observed_values, c.observed_mask, c.cue_values, self.schema))]
                for c in canonical]
        return raw_scores(canonical, np.stack([r[0] for r in rows]), np.stack([r[2] for r in rows]), self.schema)


def configuration():
    return {"seed": SEED, "arms": list(ARMS), "updates_per_arm": 1000,
            "batch_size": 64, "exposures_per_arm": 64000, "hidden_cues": ["switch_a", "switch_b"],
            "joint_architecture": [29, 228, 228, 512], "mlp_architecture": list(MLP_ARCH),
            "learning_rate": .001, "weight_decay": .0001, "cpu_threads": 2,
            "peak_tree_rss_bytes": infra.ROOT_BYTES, "numeric_model_bytes": 4_000_000,
            "training_seconds": 120, "arm_seconds": 225, "arm_cleanup_seconds": 30,
            "finalization_seconds": 100, "total_seconds": 550,
            "score_nll_floor": NLL_FLOOR, "decision_margin": MARGIN}


def verify_plan(path):
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    if plan.get("configuration") != configuration() or plan.get("source_pins") != source_pins():
        raise ValueError("frozen plan/configuration/source mismatch")
    return plan


def prepare_root(root, purpose):
    root.mkdir(parents=False, exist_ok=False)
    (root/"INDEX.md").write_text(f"# {purpose}\n\nSynthetic cue-hidden seed17; no old weights.\n", encoding="utf-8")
    (root/"tmp").mkdir()


def launch(arguments, root, stem, ordinary_deadline, cleanup_deadline):
    """Own only this fresh process tree; absolute waits include startup/cleanup."""
    import psutil
    root = Path(root)
    if ordinary_deadline <= time.monotonic() or cleanup_deadline-ordinary_deadline < 10:
        raise TimeoutError("no admitted ordinary/cleanup budget")
    started = time.monotonic()
    owned = {}
    peak, failure, settled = 0, None, False
    with (root/f"{stem}.stdout.log").open("xb") as stdout, (root/f"{stem}.stderr.log").open("xb") as stderr:
        process = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), *arguments],
                                   stdout=stdout, stderr=stderr, env=infra.environment(root),
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        def settle():
            try:
                return infra.stop_owned(process, owned)
            except BaseException:
                # Never turn a cleanup exception into an assumed stopped process.
                return False
        try:
            infra.write_json(root/f"{stem}.launch.json", {"state": "DISPATCHED_SETTLEMENT_UNKNOWN",
                             "launcher_pid": process.pid, "parent_pid": os.getpid(),
                             "started_monotonic": started, "ordinary_deadline": ordinary_deadline,
                             "cleanup_deadline": cleanup_deadline, "source_pins": source_pins()})
            while process.poll() is None:
                try:
                    parent = psutil.Process(process.pid)
                    rss = 0
                    for member in [parent, *parent.children(recursive=True)]:
                        try:
                            rss += member.memory_info().rss
                            owned.setdefault(member.pid, member)
                        except psutil.NoSuchProcess:
                            pass
                    peak = max(peak, rss)
                except psutil.NoSuchProcess:
                    pass
                if peak > infra.ROOT_BYTES:
                    failure = "RSS_BUDGET_EXCEEDED"
                    break
                if time.monotonic() >= ordinary_deadline:
                    failure = "DEADLINE_EXCEEDED"
                    break
                time.sleep(.05)
            if failure:
                settled = settle()
            else:
                process.wait(timeout=1)
                _, alive = psutil.wait_procs(list(owned.values()), timeout=2)
                if alive:
                    failure = "OWNED_DESCENDANTS_REMAINED"
                    settled = settle()
                else:
                    settled = True
        except BaseException as error:
            failure = f"{type(error).__name__}: {error}"
            settled = settle()
        receipt = {"state": "PASS" if settled and not failure and process.returncode == 0 else
                   "FAILED" if settled else "UNKNOWN", "launcher_pid": process.pid,
                   "observed_tree_pids": sorted(owned), "returncode": process.returncode,
                   "peak_tree_rss_bytes": peak, "settled": settled, "failure": failure,
                   "elapsed_seconds": time.monotonic()-started,
                   "ordinary_deadline": ordinary_deadline, "cleanup_deadline": cleanup_deadline}
        if time.monotonic() > cleanup_deadline:
            receipt["state"] = "FAILED" if settled else "UNKNOWN"
            receipt["failure"] = "CLEANUP_ENVELOPE_EXCEEDED"
        infra.write_json(root/f"{stem}.supervisor.json", receipt)
        return receipt


def probe_payload(model, x, profile):
    if not np.array_equal(hide_cues(x, model.schema), x):
        raise ValueError("cold/warm probe received original hidden cues")
    base._profile(model, model.schema, profile)
    prediction = model.predict_batch(x)
    p = clamp_marginals(prediction.probabilities, x, model.schema)
    pair = (joint_pair(prediction.joint_log_probabilities, model.schema)
            if isinstance(prediction, joint.JointPrediction) else product_pair(p, model.schema))
    result = {"format": "cue-hidden-raw-probe/v1", "kind": model.kind, "model_id": model.model_id,
              "profile_id": profile.profile_id, "raw_temperature": 1,
              "probabilities": p.tolist(), "supported": prediction.supported.tolist(),
              "shape_tone_pair": pair.tolist(), "semantics": "INFERENCE_NOT_FACT"}
    if isinstance(prediction, joint.JointPrediction):
        result["state_order_sha256"] = prediction.state_order_sha256
        result["joint_logp_null_is_negative_infinity"] = [
            [float(v) if np.isfinite(v) else None for v in row] for row in prediction.joint_log_probabilities]
    return result


def arm_worker(args):
    started = time.monotonic()
    root = Path(args.evidence_dir).resolve()
    plan = verify_plan(args.plan)
    torch = infra.configure_cpu(root)
    model = None
    result = {"state": "RUNNING", "arm": args.arm, "seed": SEED, "worker_pid": os.getpid(),
              "parent_pid": os.getppid(), "source_pins": plan["source_pins"],
              "torch_version": torch.__version__, "numpy_version": np.__version__}
    try:
        schema = base.synthetic_schema()
        examples = base.make_examples()
        actual_splits = {split: len({e.family for e in examples if e.split == split}) for split in SPLIT_FAMILIES}
        if actual_splits != SPLIT_FAMILIES:
            raise ValueError("source-family split differs from frozen protocol")
        fit = [e for e in examples if e.split == "train"]
        dev = hidden_cases(base.make_cases(examples, schema, "dev"), schema)
        validation = hidden_cases(base.make_cases(examples, schema, "validation"), schema)
        rarity = base.freeze_rare(fit, schema)
        model = joint.JointConditional(schema, SEED) if args.arm == "joint" else MatchedMLP(schema)
        if model.cost["model_storage_bytes"] > 4_000_000:
            raise ValueError("numeric model-state budget exceeded")
        initial_id = identity(model)
        stream_sha, fit_keys = train(model, fit, root, args.deadline)
        if model.model_id == initial_id:
            raise ValueError("completed optimizer calls did not change weights")
        cache = PredictionCache(model)
        cache.materialize(dev, args.deadline)
        profile, grid = base.calibrate(cache, dev, schema)
        if time.monotonic() >= args.deadline:
            raise TimeoutError("calibration exceeded arm budget")
        cache.materialize(validation, args.deadline)
        raw = cache.score(validation)
        calibrated = base.evaluate(cache, validation, schema, profile, rarity)
        if calibrated["metrics"]["total"]["all"]["observed_preservation"] != 1:
            raise ValueError("observed preservation failed")
        keys_by_split = {}
        for split, cases in (("dev", dev), ("validation", validation)):
            keys_by_split[split] = {visible_key(base.encode(c.observed_values, c.observed_mask, c.cue_values, schema))
                                   for c in cases if c.language == "en"}
        overlap = {"fit_exposed_unique_visible": len(fit_keys),
                   "dev_unique_visible": len(keys_by_split["dev"]),
                   "validation_unique_visible": len(keys_by_split["validation"]),
                   "fit_dev_intersection": len(fit_keys & keys_by_split["dev"]),
                   "fit_validation_intersection": len(fit_keys & keys_by_split["validation"]),
                   "dev_validation_intersection": len(keys_by_split["dev"] & keys_by_split["validation"]),
                   "source_families": actual_splits, "condition_disjoint": False}
        infra.write_json(root/"calibration.json", {"profile": asdict(profile), "grid": grid})
        profile_sha = infra.write_json(root/"profile.json", asdict(profile))
        infra.write_json(root/"raw-metrics.json", raw)
        infra.write_json(root/"calibrated-validation.json", calibrated)
        infra.write_json(root/"visible-overlap.json", overlap)
        probe_cases = [c for c in validation if c.language == "en" and any(c.observed_mask.values())][:4]
        probe_cases += [next(c for c in validation if c.language == "en" and not any(c.observed_mask.values()))]
        x = np.stack([base.encode(c.observed_values, c.observed_mask, c.cue_values, schema) for c in probe_cases])
        with (root/"probe.npz").open("xb") as handle:
            np.savez(handle, x=x)
        warm_sha = infra.write_json(root/"warm-output.json", probe_payload(model, x, profile))
        artifact = save_model(root/"checkpoint.npz", model)
        verify_plan(args.plan)
        if time.monotonic() >= args.deadline:
            raise TimeoutError("arm deadline exhausted at publication")
        result.update(state="ARM_COMPLETE_NOT_ACCEPTANCE", initial_model_id=initial_id,
                      model_id=model.model_id, source_families=actual_splits, stream_sha256=stream_sha,
                      checkpoint=artifact, profile_sha256=profile_sha,
                      request_sha256=infra.sha(root/"probe.npz"), warm_output_sha256=warm_sha,
                      raw_summary={"pair": raw["pair"], "marginal_all_missing": raw["marginal_all_missing"]},
                      visible_overlap=overlap, calibration_profile=asdict(profile))
    except BaseException as error:
        result.update(state="UNKNOWN" if model is not None and model.cost["optimizer_pending"] else "FAILED",
                      error_type=type(error).__name__, error=str(error))
        raise
    finally:
        if model is not None:
            result["cost"] = dict(model.cost)
        result["elapsed_seconds"] = time.monotonic()-started
        infra.write_json(root/"arm-result.json", result)


def cold_worker(args):
    started = time.monotonic()
    root = Path(args.evidence_dir).resolve()
    verify_plan(args.plan)
    infra.configure_cpu(root)
    original = Path(args.arm_dir).resolve()
    receipt = json.loads((original/"arm-result.json").read_text())
    if receipt["state"] != "ARM_COMPLETE_NOT_ACCEPTANCE" or receipt["arm"] != args.arm:
        raise ValueError("cold input arm did not complete")
    for filename, expected in (("checkpoint.npz", receipt["checkpoint"]["sha256"]),
                               ("profile.json", receipt["profile_sha256"]),
                               ("probe.npz", receipt["request_sha256"])):
        if infra.sha(original/filename) != expected:
            raise ValueError(f"cold input hash mismatch: {filename}")
    model = load_model(args.arm, original/"checkpoint.npz", receipt["checkpoint"]["sha256"])
    if model.model_id != receipt["model_id"]:
        raise ValueError("cold model identity differs from completed arm")
    profile = base.CalibrationProfile(**json.loads((original/"profile.json").read_text()))
    with np.load(original/"probe.npz", allow_pickle=False) as stored:
        if set(stored.files) != {"x"}:
            raise ValueError("cold probe must contain only visible x")
        x = stored["x"]
    before = identity(model)
    output_sha = infra.write_json(root/"cold-output.json", probe_payload(model, x, profile))
    if (identity(model) != before or model.cost["optimizer_calls"] or
            output_sha != receipt["warm_output_sha256"]):
        raise ValueError("cold weight/update/output equality failed")
    verify_plan(args.plan)
    infra.write_json(root/"cold-result.json", {"state": "COLD_EXACT_ZERO_UPDATE", "arm": args.arm,
               "worker_pid": os.getpid(), "parent_pid": os.getppid(), "model_id": model.model_id,
               "checkpoint_sha256": receipt["checkpoint"]["sha256"], "output_sha256": output_sha,
               "profile_sha256": receipt["profile_sha256"], "request_sha256": receipt["request_sha256"],
               "optimizer_calls": 0, "cost": model.cost, "source_pins": source_pins(),
               "elapsed_seconds": time.monotonic()-started})


def decision(joint_result, mlp_result):
    a, b = joint_result["raw_summary"], mlp_result["raw_summary"]
    if (joint_result["stream_sha256"] != mlp_result["stream_sha256"] or
            joint_result["cost"]["sample_exposures"] != 64000 or mlp_result["cost"]["sample_exposures"] != 64000 or
            joint_result["cost"]["missing_target_exposures"] != mlp_result["cost"]["missing_target_exposures"] or
            not a["pair"]["count"] or a["pair"]["count"] != b["pair"]["count"] or
            a["marginal_all_missing"]["count"] != b["marginal_all_missing"]["count"]):
        raise ValueError("incomplete/unmatched comparison denominators or information exposure")
    tests = {"pair_nll_lower": a["pair"]["nll"] < b["pair"]["nll"]-MARGIN,
             "pair_brier_lower": a["pair"]["brier"] < b["pair"]["brier"]-MARGIN,
             "marginal_nll_nonworse": a["marginal_all_missing"]["nll"] <= b["marginal_all_missing"]["nll"]+MARGIN,
             "marginal_brier_nonworse": a["marginal_all_missing"]["brier"] <= b["marginal_all_missing"]["brier"]+MARGIN}
    return {"state": "SINGLE_SEED_DEVELOPER_MECHANISM_GAIN" if all(tests.values()) else "NEGATIVE_OR_TRADEOFF",
            "criteria": tests, "joint": a, "matched_mlp": b,
            "acceptance": "NOT_SEALED_OR_PRODUCTION_ACCEPTANCE"}


def run(args):
    started = PROCESS_STARTED
    total_deadline = started+550
    root = Path(args.evidence_dir).resolve()
    infra.environment(root)
    infra.write_json(root/"RUN-ATTEMPT.json", {"state": "CONSUMED_NO_AUTOMATIC_RETRY", "pid": os.getpid(),
                    "configuration": configuration(), "source_pins": source_pins()})
    plan_path = root/"PLAN.json"
    infra.write_json(plan_path, {"configuration": configuration(), "source_pins": source_pins(),
                               "total_deadline": total_deadline})
    summary = {"state": "INCOMPLETE", "configuration": configuration(), "source_pins": source_pins(),
               "arms": {}, "cold": {}}
    try:
        for arm in ARMS:
            arm_start = time.monotonic()
            if arm_start+225 > total_deadline-100:
                summary["arms"][arm] = {"state": "NOT_RUN_INSUFFICIENT_FULL_ARM_BUDGET"}
                break
            arm_root = root/arm
            prepare_root(arm_root, f"Fresh {arm} arm")
            receipt = launch(["arm-worker", "--arm", arm, "--evidence-dir", str(arm_root),
                              "--plan", str(plan_path), "--deadline", str(arm_start+195)],
                             arm_root, "worker", arm_start+195, arm_start+225)
            summary["arms"][arm] = receipt
            if receipt["state"] == "UNKNOWN":
                raise RuntimeError("UNKNOWN arm process settlement; later dispatch stopped")
        final_deadline = min(time.monotonic()+100, total_deadline)
        complete = {}
        for arm in ARMS:
            if summary["arms"].get(arm, {}).get("state") != "PASS":
                continue
            if time.monotonic() >= final_deadline-20:
                summary["cold"][arm] = {"state": "NOT_RUN_INSUFFICIENT_FINALIZATION_BUDGET"}
                break
            cold_root = root/f"cold-{arm}"
            prepare_root(cold_root, f"Fresh CPU zero-update {arm} cold read")
            receipt = launch(["cold-worker", "--arm", arm, "--evidence-dir", str(cold_root),
                              "--arm-dir", str(root/arm), "--plan", str(plan_path)],
                             cold_root, "worker", final_deadline-20, final_deadline)
            summary["cold"][arm] = receipt
            if receipt["state"] == "UNKNOWN":
                raise RuntimeError("UNKNOWN cold process settlement; later dispatch stopped")
            if receipt["state"] == "PASS":
                complete[arm] = json.loads((root/arm/"arm-result.json").read_text())
                if complete[arm]["state"] != "ARM_COMPLETE_NOT_ACCEPTANCE":
                    raise ValueError("missing complete arm receipt")
        if set(complete) != set(ARMS):
            raise RuntimeError("incomplete arms/cold evidence; no comparison acceptance")
        if time.monotonic() >= final_deadline:
            raise TimeoutError("finalization deadline exceeded")
        summary["comparison"] = decision(complete["joint"], complete["matched-mlp"])
        summary["state"] = "COMPARISON_COMPLETE_NOT_PLATFORM_ACCEPTANCE"
        verify_plan(plan_path)
    except BaseException as error:
        summary["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        summary["elapsed_seconds"] = time.monotonic()-started
        if summary["elapsed_seconds"] > 550:
            summary["state"] = "INCOMPLETE_TOTAL_ENVELOPE_EXCEEDED"
        infra.write_json(root/"ROOT-RESULT.json", summary)


def arithmetic_self_test(args):
    started = PROCESS_STARTED
    root = Path(args.evidence_dir).resolve()
    infra.environment(root)
    if "torch" in sys.modules:
        raise AssertionError("arithmetic self-test must not import torch")
    infra.write_json(root/"SELFTEST-ATTEMPT.json", {"state": "CONSUMED_NO_AUTOMATIC_RETRY",
                    "seconds_cap": 10, "source_pins": source_pins()})
    report = {"state": "RUNNING", "worker_pid": os.getpid(), "source_pins": source_pins(),
              "network_constructions": 0, "network_forwards": 0, "optimizer_calls": 0,
              "fit_reads": 0, "artifact_reads": 0, "torch_imported": False}
    checks = []
    try:
        schema = base.synthetic_schema()
        values = {"shape": "round", "tone": "t0", "region": "r0", "phase": "p0",
                  "inscription": "i0", "badge": "ordinary"}
        cues = {"switch_a": "on", "switch_b": "off", "zone": "z0", "season": "s0", "beacon": "b3"}
        mask = {v.key: v.key == "phase" for v in schema.fields}
        original = base.encode(values, mask, cues, schema)[None]
        masked = hide_cues(original, schema)
        hidden = cue_coordinates(schema)
        untouched = np.ones(55, bool)
        untouched[hidden] = False
        assert np.array_equal(masked[:, untouched], original[:, untouched])
        assert np.all(masked[:, hidden] == 0) and np.any(original[:, hidden] != 0)
        assert np.array_equal(original, base.encode(values, mask, cues, schema)[None])
        checks.append("schema_named_cues_and_presence_only_hidden_input_unchanged")
        p = clamp_marginals(base._uniform(schema, 1), masked, schema)
        np.testing.assert_array_equal(p[0, 8:10], [1., 0.])
        checks.append("known_marginal_exact_clamp")
        logp = np.full((1, 512), -np.inf)
        logp[0, [0, 320]] = math.log(.5)
        paired = joint_pair(logp, schema)
        expected = np.zeros((1, 8)); expected[0, [0, 5]] = .5
        np.testing.assert_array_equal(paired, expected)
        marginal = joint.condition_log_probabilities(logp, np.zeros((1, 6), np.int64),
                                                      np.zeros((1, 6), bool), schema).probabilities
        product = product_pair(marginal, schema)
        np.testing.assert_array_equal(product[0, [0, 1, 4, 5]], [.25]*4)
        checks.append("exact_joint_pair_and_independent_product_are_distinct")
        joint_scores = [categorical_score(paired[0], truth) for truth in (0, 5)]
        product_scores = [categorical_score(product[0], truth) for truth in (0, 5)]
        assert abs(sum(v["nll_sum"] for v in joint_scores)/2-math.log(2)) < 1e-14
        assert abs(sum(v["brier_sum"] for v in joint_scores)/2-.5) < 1e-14
        assert abs(sum(v["nll_sum"] for v in product_scores)/2-math.log(4)) < 1e-14
        assert abs(sum(v["brier_sum"] for v in product_scores)/2-.75) < 1e-14
        collapsed = np.zeros(8); collapsed[0] = 1
        assert categorical_score(collapsed, 5)["nll_sum"] > math.log(2)
        assert categorical_score(collapsed, 5)["floor_hits"] == 1
        checks.append("proper_scores_reject_mode_collapse_despite_legal_support")
        second_mask = {v.key: v.key not in ("shape", "tone") for v in schema.fields}
        cases = [base.Case("hand0", "source0", "validation", "en", "hand",
                           dict(values), mask, {k: v for k, v in cues.items() if k not in ("switch_a", "switch_b")},
                           dict(values), ({"id": "hand", "revision": 1},)),
                 base.Case("hand1", "source1", "validation", "en", "hand",
                           dict(values), second_mask, {k: v for k, v in cues.items() if k not in ("switch_a", "switch_b")},
                           dict(values), ({"id": "hand", "revision": 1},))]
        xs = np.stack([base.encode(c.observed_values, c.observed_mask, c.cue_values, schema) for c in cases])
        probabilities = base._uniform(schema, 2)
        probabilities[:, 2:6] = [.5, .5, 0, 0]
        probabilities = clamp_marginals(probabilities, xs, schema)
        scored = raw_scores(cases, probabilities, np.repeat(paired, 2, axis=0), schema)
        assert scored["marginal_all_missing"]["count"] == 7
        assert abs(scored["marginal_all_missing"]["nll"]-9*math.log(2)/7) < 1e-14
        assert scored["pair"]["count"] == 2 and scored["pair"]["impossible_mass"] == 0
        assert len(scored["pair_by_family"]) == 2 and len(scored["pair_by_visible_group"]) == 2
        checks.append("weighted_missing_denominator_and_overlapping_group_accounting")
        assert (55+1)*384+(384+1)*382+(382+1)*20 == MLP_PARAMETERS
        checks.append("matched_architecture_arithmetic_only")
        if "torch" in sys.modules or time.monotonic()-started > 10:
            raise AssertionError("arithmetic-only/time contract failed")
        report["state"] = "ARITHMETIC_ONLY_PASS_RUNTIME_NOT_RUN"
    except BaseException as error:
        report.update(state="FAILED", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report.update(checks=checks, checks_passed=len(checks), elapsed_seconds=time.monotonic()-started,
                      torch_imported="torch" in sys.modules,
                      training="NOT_RUN", checkpoint_runtime="NOT_RUN", cold_runtime="NOT_RUN")
        infra.write_json(root/"SELFTEST-RESULT.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("self-test", "run", "arm-worker", "cold-worker"):
        command = commands.add_parser(name)
        command.add_argument("--evidence-dir", required=True)
        if name in ("arm-worker", "cold-worker"):
            command.add_argument("--arm", choices=ARMS, required=True)
            command.add_argument("--plan", required=True)
        if name == "arm-worker":
            command.add_argument("--deadline", type=float, required=True)
        if name == "cold-worker":
            command.add_argument("--arm-dir", required=True)
    args = parser.parse_args()
    {"self-test": arithmetic_self_test, "run": run,
     "arm-worker": arm_worker, "cold-worker": cold_worker}[args.command](args)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
