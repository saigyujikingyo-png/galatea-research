"""Train-only checkpoint diagnostics; one forward, no optimizer or parameter edits."""
import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch

from config_v3 import CLASSES
from evaluation_v3 import score, ratio
from loss_v3 import base_loss, conditional_loss, transition_loss, objective, raw_bce
from model_v3 import AmbientNet
from train_small_v3 import load_bundle, load_initial_model, state_sha, save_json, PLAN_SHA

HERE = Path(__file__).resolve().parent
POINTS = ("initial", "N2", "N3", "N4", "N5")
LOSSES = ("presence", "active", "passive", "mask", "future",
          "conditional", "boundary", "persistence")
TINY = 1e-12
BUNDLE_PINS = {
    "manifest.json": "88bccbc54e854cf05a9795720a436a239abecd978941be60b36e8af6b2b6059a",
    "train-small.npz": "b541f92efaeb4069eebe49bc0cff7573b135edeea173ca6a662899f2882d1675",
    "batches.npy": "23eb9f9735a60cce264dbbe902e07b695ac3be870ff32f33591e9de592b1ee40",
    "initialization.json": "902801d67ed62896c8ce6c09989af40f51a5fb7be79a081d39f86637a20f1c13",
    "initial-states.npz": "716a5f02375753b3eb831ae7a08c4622ac09eac3170cd664ab45be2b3a7eeb1f",
}
MODEL_PINS = {
    "N2": "91627f07062e109974b9e992eb66576cb12ebce025dd200b45915d3169a6192e",
    "N3": "97cfe4a4cf1c3f3643b393d1f6d4e19d71fb0a26b92fd02cd0eb2d179b66b62c",
    "N4": "4e92ec10504ee357d164eb032d1c85dfba4e5032258c68df99519e79f4acf9cf",
    "N5": "d07d3f9103870dfb922a03644699a7ffa4d8f879edab322bf0fe65bb6b2df6f1",
}
SOURCE_PINS = {
    "GRADIENT-DIAGNOSTIC-PLAN.zh-CN.md": "077b65c200fcf807358a799428e8a3946bcc0467b53399ae4f1f496eb0ac25b9",
    "train_small_v3.py": "e1b4886b0847c114ffe76d99c0fefe1058ab42988e9679fab361e55544a0094f",
    "small_plan.json": "7cf9cc49a95383e14e0af2f54ffcfc3685f26307e97e92fc9efe55cde2ae66fe",
    "RESULT.train-small.json": "b6960666509fe91e18ab7bc20a5e7582f3310ab8590b90ccaec28cc5243a1b0a",
}
INITIAL_STATE = "cf0636aa65e7cfe903c823dab14419109e9921e3dfde7c1abb62143894d826f5"
BLOCKS = {
    "coarse": ("encoder.",),
    "temporal": ("time1.", "time2.", "ordered."),
    "fine_fuse": ("fine_encoder.", "fuse."),
    "gru": ("cell.",),
    "tau": ("tau_raw",),
}
EXPECTED_COUNTS = dict(coarse=8600, temporal=14432, fine_fuse=38000, gru=11808, tau=48)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_pins(root, pins):
    for name, expected in pins.items():
        if sha(Path(root) / name) != expected:
            raise ValueError("DIAGNOSTIC_INPUT_BINDING:" + name)


def load_point(bundle, checkpoints, point):
    if point not in POINTS:
        raise ValueError("POINT")
    verify_pins(HERE, SOURCE_PINS)
    verify_pins(bundle, BUNDLE_PINS)
    verify_pins(checkpoints, {arm + "/train-small-model.pt": h for arm, h in MODEL_PINS.items()})
    data, manifest, _, init = load_bundle(bundle)
    if point == "initial":
        model = load_initial_model(bundle, "N2", init)
        if state_sha(model.state_dict()) != INITIAL_STATE:
            raise ValueError("INITIAL_STATE")
    else:
        package = torch.load(Path(checkpoints) / point / "train-small-model.pt",
                             map_location="cpu", weights_only=True)
        if (package.get("format") != "ambient-attention-train-small-v3"
                or package.get("arm") != point or package.get("seed") != 73
                or package.get("smallPlanSha256") != PLAN_SHA
                or package.get("acceptedForActivation") is not False
                or package.get("purpose") != "train-only learnability probe, not generalization"):
            raise ValueError("CHECKPOINT_METADATA")
        model = AmbientNet(point)
        model.load_state_dict(package["state"], strict=True)
    if any(p.device.type != "cpu" or p.dtype != torch.float32 or not torch.isfinite(p).all()
           for p in model.parameters()):
        raise ValueError("CPU_FINITE_FLOAT32_STATE")
    return model.eval(), data, manifest


def selection(model):
    named = sorted((n, p) for n, p in model.named_parameters()
                   if any(n.startswith(prefix) for prefixes in BLOCKS.values() for prefix in prefixes))
    scopes = {name: [] for name in BLOCKS}
    layout = []
    offset = 0
    for name, parameter in named:
        block = next(k for k, prefixes in BLOCKS.items() if name.startswith(prefixes))
        end = offset + parameter.numel()
        scopes[block].extend(range(offset, end))
        layout.append(dict(name=name, block=block, start=offset, stop=end,
                           shape=list(parameter.shape)))
        offset = end
    if {k: len(v) for k, v in scopes.items()} != EXPECTED_COUNTS or len(named) != 23:
        raise ValueError("BACKBONE_SCOPE")
    scopes["shared"] = list(range(offset))
    scopes["narrow_encoder_gru"] = scopes["coarse"] + scopes["gru"]
    return named, {k: np.asarray(v, dtype=np.int64) for k, v in scopes.items()}, layout


def weights(arm):
    if arm not in POINTS[1:]:
        raise ValueError("ARM")
    return dict(presence=1., active=1., passive=1., mask=.25, future=.05,
                conditional=1. if arm in ("N3", "N5") else 0.,
                boundary=.5 if arm in ("N4", "N5") else 0.,
                persistence=.5 if arm in ("N4", "N5") else 0.)


def terms_and_counts(out, batch):
    terms = base_loss(out, batch)
    terms["conditional"], cc = conditional_loss(out, batch)
    terms["boundary"], terms["persistence"], tc = transition_loss(out, batch)
    v = batch["valid"]
    passive_mask = v[..., None] * (1 + 3 * batch["passive"]) * batch["passive_valid"]
    passive_denom = passive_mask.sum()
    support = {
        "presence": float(v.sum() * len(CLASSES)),
        "active": float((v[..., None] * (1 + 3 * batch["active"])).sum()),
        "passive": float(passive_denom),
        "mask": float(v.sum()),
        "future": float((v[:, :-1] * v[:, 1:]).sum()),
        "conditional": sum(n > 0 for n in cc.values()),
        "boundary": sum(n > 0 for k, n in tc.items() if k != "persistentWindows"),
        "persistence": tc["persistentWindows"],
    }
    for c in range(len(CLASSES)):
        key = "passive:" + str(c)
        terms[key] = (raw_bce(out["passive"][..., c], batch["passive"][..., c])
                      * passive_mask[..., c]).sum() / passive_denom.clamp_min(1)
        support[key] = float(passive_mask[..., c].sum())
    return terms, support, dict(conditional=cc, transition=tc,
                               passiveClassNormalizer=float(passive_denom))


def gradients(terms, support, named):
    """None is disconnected only after a successful derivative, never a failure."""
    parameters = tuple(p for _, p in named)
    size = sum(p.numel() for p in parameters)
    vectors, records = {}, {}
    calls = 0
    for index, (name, loss) in enumerate(terms.items()):
        value = float(loss.detach())
        record = dict(loss=value if math.isfinite(value) else None,
                      support=support[name], parameters=[])
        if support[name] <= 0:
            record["status"] = "MISSING_OPPORTUNITY"
            vectors[name] = None
        elif not math.isfinite(value):
            record.update(status="UNAVAILABLE", error="NONFINITE_LOSS")
            vectors[name] = None
        else:
            try:
                if loss.requires_grad:
                    calls += 1
                    deriv = torch.autograd.grad(loss, parameters, retain_graph=index < len(terms)-1,
                                                allow_unused=True, materialize_grads=False)
                else:
                    deriv = (None,) * len(parameters)
                if any(g is not None and not torch.isfinite(g).all() for g in deriv):
                    raise ArithmeticError("NONFINITE_GRADIENT")
                pieces = []
                connected = 0
                for (parameter_name, p), g in zip(named, deriv):
                    if g is None:
                        state = "UNCONNECTED"
                        a = np.zeros(p.numel(), np.float32)
                    else:
                        connected += 1
                        a = g.detach().cpu().contiguous().numpy().reshape(-1).copy()
                        state = "ZERO" if not np.any(a) else "FINITE"
                    record["parameters"].append(dict(name=parameter_name, status=state,
                                                     norm=float(np.linalg.norm(a.astype(np.float64)))))
                    pieces.append(a)
                vector = np.concatenate(pieces) if pieces else np.zeros(size, np.float32)
                record["status"] = ("UNCONNECTED" if not connected else
                                    ("ZERO" if not np.any(vector) else "OK"))
                vectors[name] = vector
            except (RuntimeError, ArithmeticError) as error:
                record.update(status="UNAVAILABLE", error=type(error).__name__ + ":" + str(error))
                vectors[name] = None
        records[name] = record
    return vectors, records, calls


def pair(a, b):
    if a is None or b is None:
        return dict(status="UNAVAILABLE", dot=None, normA=None, normB=None,
                    cosine=None, angleDegrees=None)
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    dot = float(np.dot(a, b))
    if min(na, nb) <= TINY:
        return dict(status="NUMERICALLY_TINY", dot=dot, normA=na, normB=nb,
                    cosine=None, angleDegrees=None)
    cosine = float(np.clip(dot / (na * nb), -1., 1.))
    return dict(status="OK", dot=dot, normA=na, normB=nb, cosine=cosine,
                angleDegrees=math.degrees(math.acos(cosine)))


def compose(vectors, coefficients, size):
    result = np.zeros(size, np.float64)
    for key, weight in coefficients.items():
        if weight == 0:
            continue
        if vectors[key] is None:
            return None
        result += weight * vectors[key].astype(np.float64)
    return result


def weighted_view(vectors, records, scopes, arm):
    coefficients = weights(arm)
    size = len(scopes["shared"])
    base = compose(vectors, {k: coefficients[k] for k in LOSSES[:5]}, size)
    auxiliary = compose(vectors, {k: coefficients[k] for k in LOSSES[5:]}, size)
    total = None if base is None or auxiliary is None else base + auxiliary
    result = {}
    for scope, indexes in scopes.items():
        subset = lambda a: None if a is None else a[indexes]
        rows = {}
        weighted = {}
        for key in LOSSES:
            raw = subset(vectors[key])
            weight = coefficients[key]
            weighted[key] = (np.zeros(len(indexes), np.float64) if weight == 0 else
                             (None if raw is None else raw.astype(np.float64) * weight))
            rows[key] = dict(
                rawStatus=records[key]["status"], weight=weight,
                interpretation="TRAINED_COMPONENT" if weight else "COUNTERFACTUAL_ONLY",
                rawNorm=None if raw is None else float(np.linalg.norm(raw.astype(np.float64))),
                weightedNorm=None if weighted[key] is None else float(np.linalg.norm(weighted[key])),
                weightedStatus="INACTIVE_WEIGHT" if weight == 0 else records[key]["status"],
                toBase=pair(weighted[key], subset(base)),
                toPassive=pair(weighted[key], subset(vectors["passive"])))
        pairs = []
        for i, a in enumerate(LOSSES):
            for b in LOSSES[i+1:]:
                pairs.append(dict(a=a, b=b, **pair(weighted[a], weighted[b])))
        directions = {}
        for key in ("passive", "passive:0", "passive:1", "passive:2", "passive:3"):
            reference = subset(vectors[key])
            directions[key] = dict(toBase=pair(reference, subset(base)),
                                   toAuxiliary=pair(reference, subset(auxiliary)),
                                   toTotal=pair(reference, subset(total)))
        finite = all(weighted[k] is not None for k in LOSSES)
        norm_sum = sum(float(np.linalg.norm(weighted[k])) for k in LOSSES) if finite else None
        total_norm = None if total is None else float(np.linalg.norm(subset(total)))
        result[scope] = dict(components=rows, weightedPairs=pairs, directions=directions,
                             totalNorm=total_norm, sumComponentNorms=norm_sum,
                             cancellationRatio=(total_norm / norm_sum
                                                if total_norm is not None and norm_sum and norm_sum > TINY else None),
                             componentNormShares={k: (rows[k]["weightedNorm"] / norm_sum
                                                       if finite and norm_sum and norm_sum > TINY else None)
                                                  for k in LOSSES})
    return result


def raw_summary(vectors, scopes):
    result = {}
    base = compose(vectors, {k: weights("N2")[k] for k in LOSSES[:5]}, len(scopes["shared"]))
    for scope, indexes in scopes.items():
        sliced = {k: None if v is None else v[indexes] for k, v in vectors.items()}
        pairs = [dict(a=a, b=b, **pair(sliced[a], sliced[b]))
                 for i, a in enumerate(LOSSES) for b in LOSSES[i+1:]]
        to_reference = {
            key: {ref: pair(sliced[key], sliced[ref])
                  for ref in ("passive", "passive:0", "passive:1", "passive:2", "passive:3")}
            for key in LOSSES}
        result[scope] = dict(norms={k: None if v is None else float(np.linalg.norm(v.astype(np.float64)))
                                   for k, v in sliced.items()}, pairs=pairs,
                             toPassiveAndClass=to_reference,
                             toBase={k: pair(sliced[k], None if base is None else base[indexes]) for k in LOSSES})
    return result


def errors(outputs, data, episodes):
    """Describe the same predictions; eligibility and physical truth stay fixed."""
    original = score(outputs, data, episodes)
    valid = data["valid"].astype(bool)
    hard = data["hard"].astype(bool)
    present = data["presence"].astype(bool)
    asked = data["query"].astype(bool)
    known = data["passive_valid"].astype(bool)
    class_rows = {}
    for c, name in enumerate(CLASSES):
        channels = {
            "presence": (present[..., c], valid),
            "active": (data["active"][..., c].astype(bool), valid & asked[..., c]),
            "passive": (data["passive"][..., c].astype(bool), valid & known[..., c]),
        }
        source = data["sourcePower"][..., c, :].sum(axis=-1)
        other = (data["sourcePower"].sum(axis=(-1, -2)) - source
                 + data["residualPower"].sum(axis=-1))
        proxy = 10 * np.log10(np.maximum(source, 1e-30) / np.maximum(other, 1e-30))
        strata = {}
        for channel, (truth, available) in channels.items():
            pred = outputs[channel][..., c] >= .5
            rows = {}
            for label, difficulty in (("hard", hard), ("ordinary", ~hard)):
                take = available & difficulty
                positive, negative = take & truth, take & ~truth
                rows[label] = dict(
                    truePositive=int((pred & positive).sum()),
                    falseNegative=int((~pred & positive).sum()),
                    trueNegative=int((~pred & negative).sum()),
                    falsePositive=int((pred & negative).sum()),
                    positiveCount=int(positive.sum()), negativeCount=int(negative.sum()))
            strengths = {}
            for lo, hi in ((-float("inf"), -20), (-20, -10), (-10, 0), (0, float("inf"))):
                take = available & truth & present[..., c] & (proxy >= lo) & (proxy < hi)
                strengths[str(lo) + ":" + str(hi)] = ratio((pred & take).sum(), take.sum())
            strata[channel] = dict(difficulty=rows, positiveIsolatedPowerRatio=strengths)
        class_rows[name] = strata
    return dict(original=original, descriptiveStrata=class_rows,
                strengthMeaning="isolated-component power ratio proxy, not mixture identifiability",
                boundaryMeaning="original event records; not the transition-loss denominator")


def analyze(model, data, episodes, point):
    """Exactly one forward for this parameter point; initial is not repeated per arm."""
    before = state_sha(model.state_dict())
    named, scopes, layout = selection(model)
    if any(p.grad is not None for p in model.parameters()):
        raise ValueError("PREEXISTING_PARAMETER_GRADIENT")
    model.eval()
    outputs, _ = model(data)
    terms, support, counts = terms_and_counts(outputs, data)
    arms = POINTS[1:] if point == "initial" else (point,)
    recomposition = {}
    with torch.no_grad():
        for arm in arms:
            actual, _, _ = objective(outputs, data, arm)
            reconstructed = sum(weights(arm)[k] * float(terms[k].detach()) for k in LOSSES)
            delta = abs(float(actual) - reconstructed)
            if delta > 2e-6 * max(1., abs(float(actual))):
                raise ValueError("OBJECTIVE_RECOMPOSITION")
            recomposition[arm] = dict(actual=float(actual), reconstructed=reconstructed, maxAbs=delta)
    arrays = {k: v.detach().cpu().numpy().copy() for k, v in outputs.items()}
    numpy_data = {k: v.detach().cpu().numpy() for k, v in data.items()}
    error_rows = errors(arrays, numpy_data, episodes)
    vectors, records, calls = gradients(terms, support, named)
    if calls > 12:
        raise ValueError("VJP_BUDGET")
    if all(vectors[k] is not None for k in ("passive", "passive:0", "passive:1", "passive:2", "passive:3")):
        class_sum = sum(vectors["passive:" + str(c)].astype(np.float64) for c in range(4))
        difference = float(np.max(np.abs(class_sum - vectors["passive"].astype(np.float64))))
        decomposition_ok = bool(np.allclose(class_sum, vectors["passive"], atol=2e-6, rtol=2e-5))
    else:
        difference, decomposition_ok = None, None
    after = state_sha(model.state_dict())
    if after != before or any(p.grad is not None for p in model.parameters()):
        raise ValueError("DIAGNOSTIC_MUTATED_STATE")
    views = {arm: weighted_view(vectors, records, scopes, arm) for arm in arms}
    candidate = dict(status="NOT_APPLICABLE_TO_THIS_POINT")
    if point == "N5":
        dot = views["N5"]["shared"]["directions"]["passive"]["toAuxiliary"]
        supported = dot["status"] == "OK" and dot["dot"] < 0
        candidate = dict(status=("UNAVAILABLE" if dot["status"] == "UNAVAILABLE" else
                                 ("SUPPORTED_FOR_FUTURE_COMPARISON" if supported else "NO_SUPPORT")),
                         condition=dot, implemented=False, trained=False,
                         meaning="Local aggregate passive conflict only; no causal or AdamW benefit claim.")
    good = all(r["status"] != "UNAVAILABLE" for r in records.values()) and decomposition_ok is not False
    result = dict(
        status="COMPLETE_DIAGNOSTIC" if good else "DIAGNOSTIC_INCOMPLETE",
        point=point, measuredStateCount=1, sharedInitialFor=list(POINTS[1:]) if point == "initial" else [],
        step=0 if point == "initial" else 160, stateSha256Before=before, stateSha256After=after,
        batchScenes=len(data["x"]), sceneSteps=data["x"].shape[1],
        aggregation="whole provided scene pool with original denominators; not a minibatch mean",
        forwardCalls=1, vjpCalls=calls, optimizerUpdates=0, heldoutOpened=False, activation=False,
        parameters=layout, scopeSizes={k: len(v) for k, v in scopes.items()},
        losses=records, originalCounts=counts, objectiveRecomposition=recomposition,
        passiveClassDecomposition=dict(maxAbs=difference, withinFloat32Tolerance=decomposition_ok),
        rawGradientSummary=raw_summary(vectors, scopes), weightedViews=views,
        errors=error_rows, proposedCorrection=candidate)
    return result, vectors


def run_point(bundle, checkpoints, point, out):
    root = Path(out)
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU_DIAGNOSTIC_ONLY")
    model, data, manifest = load_point(bundle, checkpoints, point)
    start = time.perf_counter()
    result, vectors = analyze(model, data, manifest["episodes"], point)
    result.update(
        diagnosticSeconds=time.perf_counter() - start,
        runtime=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                     device="cpu", intraopThreads=torch.get_num_threads(),
                     interopThreads=torch.get_num_interop_threads(), cudaInitialized=torch.cuda.is_initialized()),
        inputs=dict(bundle=BUNDLE_PINS, checkpoints=MODEL_PINS, source=SOURCE_PINS,
                    diagnosticSourceSha256=sha(__file__)),
        groups=manifest["groups"], split="train", selectedScenes=32)
    with (root / "gradients.npz").open("xb") as f:
        np.savez_compressed(f, **{k: v for k, v in vectors.items() if v is not None})
    result["gradientArtifactSha256"] = sha(root / "gradients.npz")
    save_json(root / "result.json", result)
    print(json.dumps(dict(point=point, status=result["status"], seconds=result["diagnosticSeconds"],
                          forwards=result["forwardCalls"], vjps=result["vjpCalls"]), allow_nan=False), flush=True)
    if result["status"] != "COMPLETE_DIAGNOSTIC":
        raise RuntimeError("DIAGNOSTIC_INCOMPLETE_NO_RETRY")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--checkpoints", required=True)
    parser.add_argument("--point", choices=POINTS, required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run_point(args.bundle, args.checkpoints, args.point, args.out)
