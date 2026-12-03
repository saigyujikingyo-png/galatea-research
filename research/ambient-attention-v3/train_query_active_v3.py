"""One future edge-only fit for an explicit query-supported active objective."""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

import train_small_v3 as small
from model_v3 import AmbientNet
from loss_v3 import objective as original_objective
from evaluation_v3 import score
from query_active_v3 import NEW_PROFILE, REFERENCE_PROFILE, objective_for_profile

HERE = Path(__file__).resolve().parent
PLAN_FILE = HERE / "query_active_plan.json"
PLAN = json.loads(PLAN_FILE.read_text(encoding="utf8"))
PLAN_SHA = small.sha(PLAN_FILE)


def check_plan():
    if PLAN["newProfile"] != NEW_PROFILE or PLAN["referenceProfile"] != REFERENCE_PROFILE:
        raise ValueError("PROFILE_PLAN")
    if PLAN["contractSha256"] != small.CONTRACT_SHA or PLAN["smallPlanSha256"] != small.PLAN_SHA:
        raise ValueError("ORIGINAL_PLAN_BINDING")
    for key in ("seed", "updates", "batchScenes", "samplerSeed", "learningRate",
                "weightDecay", "gradientClip", "evaluateAt", "groups", "checkpoint"):
        if PLAN[key] != small.PLAN[key]:
            raise ValueError("UNCHANGED_BUDGET:" + key)
    if (PLAN["maximumNewFits"] != 1 or PLAN["baselineRetraining"] is not False
            or PLAN["heldoutAllowed"] is not False or PLAN["projectionAllowed"] is not False):
        raise ValueError("NEW_SCOPE")


@torch.no_grad()
def measure(model, data, episodes, device):
    model.eval()
    batch = {k: v.to(device) for k, v in data.items()}
    outputs, _ = model(batch)
    optimization, parts, counts = objective_for_profile(outputs, batch, NEW_PROFILE)
    reference, reference_parts, reference_counts = original_objective(outputs, batch, "N5")
    arrays = {k: v.cpu().numpy() for k, v in outputs.items()}
    report = dict(
        optimizationObjective=float(optimization),
        optimizationParts={k: float(v) for k, v in parts.items()}, optimizationCounts=counts,
        referenceN5Objective=float(reference),
        referenceN5Parts={k: float(v) for k, v in reference_parts.items()}, referenceN5Counts=reference_counts,
        trainDiagnostic=score(arrays, {k: v.numpy() for k, v in data.items()}, episodes))
    return report, arrays


def fit(bundle, profile, out):
    if profile != NEW_PROFILE:
        raise ValueError("NEW_PROFILE_ONLY_NO_BASELINE_RETRAIN")
    check_plan()
    if not torch.cuda.is_available() or "RTX PRO 4000" not in torch.cuda.get_device_name(0):
        raise RuntimeError("EDGE_RTX_PRO_4000_REQUIRED_NO_CPU_FIT")
    if small.sha(Path(bundle) / "manifest.json") != PLAN["manifestSha256"]:
        raise ValueError("ORIGINAL_MANIFEST")
    data, manifest, table, init = small.load_bundle(bundle)
    for key in ("dataSha256", "batchSha256"):
        if manifest[key] != PLAN[key]:
            raise ValueError("ORIGINAL_INPUT:" + key)
    if init["stateArtifactSha256"] != PLAN["initialArtifactSha256"]:
        raise ValueError("ORIGINAL_INITIAL_ARTIFACT")
    root = Path(out)
    root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(PLAN["seed"])
    torch.cuda.manual_seed_all(PLAN["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = small.load_initial_model(bundle, "N5", init)
    if small.state_sha(model.state_dict()) != PLAN["initialStateSha256"]:
        raise ValueError("ORIGINAL_INITIAL_STATE")
    model.to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=PLAN["learningRate"],
                                 weight_decay=PLAN["weightDecay"])
    sources = set(small.DATA_SOURCE + small.MODEL_SOURCE)
    sources.update(("train_small_v3.py", "small_plan.json", "query_active_v3.py",
                    "train_query_active_v3.py", "query_active_plan.json"))
    freeze = dict(
        profile=NEW_PROFILE, referenceProfile="N5", networkArm="N5", seed=PLAN["seed"],
        updates=PLAN["updates"], queryPlanSha256=PLAN_SHA, originalSmallPlanSha256=small.PLAN_SHA,
        manifestSha256=PLAN["manifestSha256"], dataSha256=PLAN["dataSha256"],
        batchSha256=manifest["batchSha256"], initialArtifactSha256=init["stateArtifactSha256"],
        initialStateSha256=PLAN["initialStateSha256"], baselineModelSha256=PLAN["baselineModelSha256"],
        baselineResultSha256=PLAN["baselineResultSha256"], baselineRetrained=False,
        source={n: small.sha(HERE/n) for n in sorted(sources)},
        environment=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                         gpu=torch.cuda.get_device_name(0), tf32=False),
        purpose=PLAN["purpose"], heldoutOpened=False)
    small.save_json(root/"freeze.json", freeze)
    begin = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    curves, evaluations = [], []
    value, reference = measure(model, data, manifest["episodes"], "cuda")
    evaluations.append(dict(step=0, **value))
    for step, indices in enumerate(table, 1):
        model.train()
        batch = {k: v[indices].to("cuda") for k, v in data.items()}
        optimizer.zero_grad(set_to_none=True)
        outputs, _ = model(batch)
        loss, parts, counts = objective_for_profile(outputs, batch, NEW_PROFILE)
        if not torch.isfinite(loss):
            raise RuntimeError("NONFINITE_LOSS")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), PLAN["gradientClip"])
        if not torch.isfinite(norm):
            raise RuntimeError("NONFINITE_GRADIENT")
        optimizer.step()
        if step == 1 or step % 10 == 0:
            row = dict(step=step, optimizationLoss=float(loss.detach()), gradientNorm=float(norm),
                       optimizationParts={k: float(v.detach()) for k,v in parts.items()},
                       counts=counts, seconds=time.perf_counter()-begin)
            curves.append(row)
            print(json.dumps(row), flush=True)
        if step in PLAN["evaluateAt"]:
            value, reference = measure(model, data, manifest["episodes"], "cuda")
            evaluations.append(dict(step=step, **value))
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    package = dict(format="ambient-attention-query-active-v3", profile=NEW_PROFILE,
                   networkArm="N5", purpose=PLAN["purpose"], queryPlanSha256=PLAN_SHA,
                   seed=PLAN["seed"], state=state, acceptedForActivation=False)
    torch.save(package, root/"model.pt")
    loaded = torch.load(root/"model.pt", map_location="cpu", weights_only=True)
    exact = all(torch.equal(v, loaded["state"][k]) for k,v in state.items())
    cpu = AmbientNet("N5")
    cpu.load_state_dict(loaded["state"], strict=True)
    _, actual = measure(cpu, data, manifest["episodes"], "cpu")
    errors = {k: float(np.max(np.abs(reference[k]-actual[k]))) for k in reference}
    parity = exact and all(x <= small.PLAN["parityAtol"] for x in errors.values())
    result = dict(
        status="COMPLETE_QUERY_ACTIVE_TRAIN_SMALL" if parity else "COMPLETE_QUERY_ACTIVE_PARITY_FAIL",
        profile=NEW_PROFILE, referenceProfile="N5", networkArm="N5", purpose=PLAN["purpose"],
        queryPlanSha256=PLAN_SHA, manifestSha256=freeze["manifestSha256"], batchSha256=freeze["batchSha256"],
        baselineModelSha256=PLAN["baselineModelSha256"], baselineResultSha256=PLAN["baselineResultSha256"],
        baselineRetrained=False, optimizerUpdates=len(table), seed=PLAN["seed"],
        modelSha256=small.sha(root/"model.pt"), reloadExact=exact, cpuReloadMaxAbs=errors,
        reloadContext="same process; not a separate cold child", parityAtol=small.PLAN["parityAtol"],
        curves=curves, evaluations=evaluations, seconds=time.perf_counter()-begin,
        peakAllocatedBytes=torch.cuda.max_memory_allocated(), source=freeze["source"],
        heldoutOpened=False, activation=False, formalBudgetChanged=False)
    small.save_json(root/"result.json", result)
    print(json.dumps(dict(status=result["status"], updates=len(table), parity=parity,
                          seconds=result["seconds"])), flush=True)
    if not parity:
        raise RuntimeError("QUERY_ACTIVE_PARITY_FAILURE_NO_RETRY")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--profile", choices=[NEW_PROFILE], required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    fit(args.bundle, args.profile, args.out)
