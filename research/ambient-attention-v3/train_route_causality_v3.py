"""Prepare exact inputs or execute one frozen route-causality fit, never a sweep."""
import argparse
import hashlib
import json
import os
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import torch

import train_small_v3 as small
from config_v3 import C, CLASSES, CONTRACT, CONTRACT_SHA, SPLITS
from data_v3 import group
from evaluation_v3 import score, event_lags
from loss_v3 import objective
from model_v3 import AmbientNet
from route_causality_v3 import RouteCausalityNet, PROFILES, PARAMETERS, parity_fixture

HERE = Path(__file__).resolve().parent
PLAN_PATH = HERE/"route_causality_plan.json"
PLAN = json.loads(PLAN_PATH.read_text(encoding="utf8"))
PLAN_SHA = small.sha(PLAN_PATH)
SOURCE_NAMES = sorted(set(small.DATA_SOURCE + small.MODEL_SOURCE + (
    "train_small_v3.py", "small_plan.json", "route_causality_v3.py",
    "train_route_causality_v3.py", "route_causality_plan.json")))
BUNDLE_FILES = ("manifest.json", "train-small.npz", "batches.npy",
                "initialization.json", "initial-states.npz")
PROBABILITIES = ("presence", "active", "passive")


def need(value, reason):
    if not value:
        raise ValueError(reason)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def sources():
    return {n: small.sha(HERE/n) for n in SOURCE_NAMES}


def check_plan():
    need(tuple(PLAN["profiles"]) == PROFILES and PLAN["routeSeeds"] == [73, 101], "PROFILES_SEEDS")
    need(tuple(PLAN[k] for k in ("totalParameters", "trainableParameters", "frozenParameters"))
         == PARAMETERS, "PARAMETER_PLAN")
    need(PLAN["updatesPerFit"] == 160 and PLAN["batchScenes"] == 16
         and PLAN["maximumFits"] == 4 and PLAN["maximumTotalUpdates"] == 640, "UPDATE_PLAN")
    for key in ("learningRate", "weightDecay", "gradientClip"):
        need(PLAN[key] == small.PLAN[key], "OPTIMIZER_PLAN:"+key)
    need(PLAN["trainGroups"] == small.PLAN["groups"] and PLAN["samplerSeed"] == 80073, "SAMPLING_PLAN")
    need(PLAN["devGroups"] == list(range(8)) and PLAN["devSourceSeedStart"] == SPLITS["dev"][0]
         and PLAN["devPreviouslyOpened"] is True, "DEV_PLAN")
    need(PLAN["evaluateAt"] == [0, 160] and PLAN["checkpoint"] == "final"
         and PLAN["fullEvaluationSceneBudget"] == 512, "EVALUATION_PLAN")
    need(PLAN["objective"] == "original N5 only" and PLAN["contractSha256"] == CONTRACT_SHA, "LOSS_PLAN")
    need(small.sha(HERE/"loss_v3.py") == PLAN["originalLossSha256"]
         and small.sha(HERE/"model_v3.py") == PLAN["originalModelSha256"], "ORIGINAL_SOURCE")
    need(not PLAN["heldoutAllowed"] and not PLAN["projectionAllowed"] and not PLAN["activation"], "SCOPE")


def state_subset(model, route=False):
    return {k: v for k, v in model.state_dict().items() if k.startswith("routes.") == route}


def validate_pairs(data, episodes, split, groups):
    need(len(episodes) == 4*len(groups), "PAIR_ROWS")
    need(all(len(v) == len(episodes) for v in data.values()), "ARRAY_ROWS")
    for gi, gid in enumerate(groups):
        for retained in (0, 1):
            off = gi*4+retained*2
            on = off+1
            for i, asked in ((off, False), (on, True)):
                m = episodes[i]
                need(type(m["group"]) is int and m["group"] == gid and m["split"] == split
                     and type(m["seed"]) is int and m["seed"] == SPLITS[split][0]+gid
                     and m["target"] == gid % C and m["targetPresent"] is bool(retained)
                     and m["queryOn"] is asked, "PAIR_METADATA")
            need(episodes[off]["pcmSha256"] == episodes[on]["pcmSha256"], "PAIR_PCM")
            for key in data:
                if key not in ("query", "active"):
                    need(np.array_equal(data[key][off], data[key][on]), "PAIR_ACOUSTICS:"+key)
            need(not np.any(data["query"][off]), "QUERY_OFF")
            need(np.array_equal(data["active"][on], data["query"][on]*data["presence"][on])
                 and not np.any(data["active"][off]), "PAIR_ACTIVE_LABEL")


def prepare(train_bundle, backbone, out):
    check_plan()
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "-1" and not torch.cuda.is_initialized(),
         "CPU_PREPARATION_ONLY")
    torch.set_num_threads(2)
    train_bundle, backbone = Path(train_bundle), Path(backbone)
    need(small.sha(train_bundle/"manifest.json") == PLAN["trainManifestSha256"], "ORIGINAL_TRAIN_MANIFEST")
    train, train_meta, table, _ = small.load_bundle(train_bundle)
    need(train_meta["dataSha256"] == PLAN["trainDataSha256"]
         and train_meta["batchSha256"] == PLAN["batchSha256"], "ORIGINAL_TRAIN_ARTIFACTS")
    validate_pairs({k: v.numpy() for k, v in train.items()}, train_meta["episodes"], "train", PLAN["trainGroups"])
    need(small.sha(backbone) == PLAN["frozenBackboneModelSha256"], "BACKBONE_FILE")
    package = torch.load(backbone, map_location="cpu", weights_only=True)
    need(package["format"] == "ambient-attention-train-small-v3"
         and package["arm"] == "N5" and package["seed"] == 73
         and package["acceptedForActivation"] is False, "BACKBONE_PACKAGE")
    root = Path(out)
    root.mkdir(parents=True, exist_ok=False)
    (root/"train").mkdir()
    for name in BUNDLE_FILES:
        shutil.copyfile(train_bundle/name, root/"train"/name)
    items, episodes = [], []
    for gid in PLAN["devGroups"]:
        for item, meta in group("dev", gid):
            items.append(item)
            episodes.append(meta)
    dev = {k: np.stack([x[k] for x in items]) for k in items[0]}
    validate_pairs(dev, episodes, "dev", PLAN["devGroups"])
    with (root/"dev.npz").open("xb") as f:
        np.savez_compressed(f, **dev)
    small.save_json(root/"dev.json", dict(split="dev", completeSplit=False,
        previouslyOpened=True, groups=PLAN["devGroups"], episodes=episodes))
    initial, initials = {}, {}
    for seed in PLAN["routeSeeds"]:
        model = RouteCausalityNet("S_SHARED")
        model.load_state_dict(package["state"], strict=True)
        backbone_sha = small.state_sha(state_subset(model))
        model.reset_routes(seed)
        state = model.state_dict()
        peer = RouteCausalityNet("P_QUERY_INDEPENDENT")
        peer.load_state_dict(state, strict=True)
        need(all(torch.equal(v, peer.state_dict()[k]) for k, v in state.items()), "PAIRED_INITIAL_STATE")
        need(model.parameter_counts() == peer.parameter_counts() == PARAMETERS, "INITIAL_COUNTS")
        need(backbone_sha == small.state_sha(state_subset(model)), "INITIAL_BACKBONE")
        initials[str(seed)] = dict(full=small.state_sha(state),
            backbone=backbone_sha, route=small.state_sha(state_subset(model, True)),
            parameters=PARAMETERS, profilesHaveExactCommonParameters=True)
        for name, value in state.items():
            initial[str(seed)+"::"+name] = value.detach().cpu().numpy().copy()
    need(len({v["backbone"] for v in initials.values()}) == 1, "COMMON_BACKBONE")
    with (root/"initial-states.npz").open("xb") as f:
        np.savez_compressed(f, **initial)
    files = [*("train/"+x for x in BUNDLE_FILES), "dev.npz", "dev.json", "initial-states.npz"]
    manifest = dict(format="ambient-route-causality-inputs-1", queryPlanSha256=PLAN_SHA,
        source=sources(), files={n: small.sha(root/n) for n in files},
        backboneModelSha256=PLAN["frozenBackboneModelSha256"], initials=initials,
        trainScenes=32, devScenes=32, devPreviouslyOpened=True, optimizerUpdates=0,
        modelForwards=0, heldoutOpened=False, cudaInitialized=torch.cuda.is_initialized())
    small.save_json(root/"manifest.json", manifest)
    # Assembly checks load numeric values, never evaluate a network.
    load_prepared(root, small.sha(root/"manifest.json"))
    return dict(status="PREPARED_NOT_TRAINED", manifestSha256=small.sha(root/"manifest.json"),
                files=manifest["files"], initials=initials, modelForwards=0, optimizerUpdates=0,
                cudaInitialized=torch.cuda.is_initialized())


def load_prepared(root, expected_sha):
    check_plan()
    root = Path(root)
    need(small.sha(root/"manifest.json") == expected_sha, "INPUT_MANIFEST")
    m = read(root/"manifest.json")
    need(m["format"] == "ambient-route-causality-inputs-1"
         and m["queryPlanSha256"] == PLAN_SHA and m["source"] == sources(), "INPUT_SOURCE")
    expected_files = {*("train/"+x for x in BUNDLE_FILES), "dev.npz", "dev.json", "initial-states.npz"}
    need(set(m["files"]) == expected_files, "INPUT_FILE_SET")
    for name, digest in m["files"].items():
        need(small.sha(root/name) == digest, "INPUT_HASH:"+name)
    need(m["files"]["train/manifest.json"] == PLAN["trainManifestSha256"]
         and m["files"]["train/train-small.npz"] == PLAN["trainDataSha256"]
         and m["files"]["train/batches.npy"] == PLAN["batchSha256"]
         and m["backboneModelSha256"] == PLAN["frozenBackboneModelSha256"], "FIXED_INPUTS")
    train, tm, table, _ = small.load_bundle(root/"train")
    with np.load(root/"dev.npz", allow_pickle=False) as z:
        dev_np = {k: z[k].copy() for k in z.files}
    dm = read(root/"dev.json")
    need(dm["split"] == "dev" and dm["completeSplit"] is False
         and dm["previouslyOpened"] is True and dm["groups"] == PLAN["devGroups"], "DEV_METADATA")
    validate_pairs({k: v.numpy() for k, v in train.items()}, tm["episodes"], "train", PLAN["trainGroups"])
    validate_pairs(dev_np, dm["episodes"], "dev", PLAN["devGroups"])
    dev = {k: torch.from_numpy(v) for k, v in dev_np.items()}
    return m, {"train": (train, tm["episodes"]), "dev": (dev, dm["episodes"])}, table


def load_initial(root, manifest, profile, seed):
    need(profile in PROFILES and type(seed) is int and seed in PLAN["routeSeeds"], "FIT_PROFILE_SEED")
    model = RouteCausalityNet(profile)
    expected = model.state_dict()
    prefix = str(seed)+"::"
    state = {}
    with np.load(Path(root)/"initial-states.npz", allow_pickle=False) as z:
        need({k[len(prefix):] for k in z.files if k.startswith(prefix)} == set(expected), "INITIAL_KEYS")
        for name, tensor in expected.items():
            a = z[prefix+name]
            need(a.shape == tuple(tensor.shape) and a.dtype == tensor.numpy().dtype
                 and np.isfinite(a).all(), "INITIAL_TENSOR")
            state[name] = torch.from_numpy(a.copy())
    model.load_state_dict(state, strict=True)
    declared = manifest["initials"][str(seed)]
    need(small.state_sha(model.state_dict()) == declared["full"]
         and small.state_sha(state_subset(model)) == declared["backbone"]
         and small.state_sha(state_subset(model, True)) == declared["route"], "INITIAL_STATE_HASH")
    return model


def quality_gates(diagnostic):
    result = {}
    high = {"activeRecall", "passiveRecall"}
    rates = ("presenceFpr", "absentQueryFpr", "activeRecall", "passiveFpr", "passiveRecall", "longFalseFocus")
    events = ("activeOnset", "passiveRise", "presenceDisappearance", "focusRelease")
    for name in CLASSES:
        item, gates = diagnostic["classes"][name], {}
        for key in rates:
            value = item[key]["rate"]
            threshold = CONTRACT["quality"][key]
            passed = None if value is None else value >= threshold if key in high else value <= threshold
            gates[key] = dict(status="UNAVAILABLE" if passed is None else "PASS" if passed else "FAIL",
                              threshold=threshold)
        for key in events:
            gates[key] = dict(status="UNAVAILABLE" if not item[key]["opportunities"]
                              else "PASS" if item[key]["deadlinePass"] else "FAIL")
        result[name] = gates
    counts = {s: sum(x["status"] == s for g in result.values() for x in g.values())
              for s in ("PASS", "FAIL", "UNAVAILABLE")}
    return dict(classes=result, counts=counts)


def paired_effect(arrays, data, episodes):
    need(len(episodes) % 2 == 0, "PAIR_ROW_COUNT")
    result = {}
    for c, name in enumerate(CLASSES):
        differences, flips, eligible, changed_events = [], 0, 0, 0
        for off in range(0, len(episodes), 2):
            on = off+1
            valid = data["valid"][off].astype(bool)
            a, b = arrays["passive"][off, :, c], arrays["passive"][on, :, c]
            differences.extend(np.abs(a-b)[valid].tolist())
            flips += int(np.count_nonzero(((a >= .5) != (b >= .5)) & valid))
            eligible += int(valid.sum())
            truth = data["passive"][off:off+1, :, c].astype(bool)
            known = data["passive_valid"][off:off+1, :, c].astype(bool)
            ea = event_lags((a >= .5)[None], truth, valid[None], truth_known=known)
            eb = event_lags((b >= .5)[None], truth, valid[None], truth_known=known)
            changed_events += sum(x != y for x, y in zip(ea["events"], eb["events"]))
            need(ea["opportunities"] == eb["opportunities"] and ea["excluded"] == eb["excluded"],
                 "PAIRED_EVENT_ELIGIBILITY")
        result[name] = dict(maxAbs=max(differences) if differences else None,
            meanAbs=sum(differences)/len(differences) if differences else None,
            validPairWindows=eligible, thresholdFlips=flips, changedPassiveEvents=changed_events)
    return result


def ceilings(arrays, data):
    result = {}
    for c, name in enumerate(CLASSES):
        row = {}
        for key in ("active", "passive"):
            take = data["valid"].astype(bool) & data[key][..., c].astype(bool)
            if key == "passive":
                take &= data["passive_valid"][..., c].astype(bool)
            n = int(np.count_nonzero(take & (arrays["presence"][..., c] >= .5)))
            d = int(take.sum())
            row[key] = dict(numerator=n, denominator=d, rate=n/d if d else None)
        result[name] = row
    return result


@torch.no_grad()
def measure(model, data, episodes, device):
    model.eval()
    batch = {k: v.to(device) for k, v in data.items()}
    outputs, _ = model(batch)
    loss, parts, counts = objective(outputs, batch, "N5")
    arrays = {k: v.cpu().numpy() for k, v in outputs.items()}
    labels = {k: v.numpy() for k, v in data.items()}
    metrics = score(arrays, labels, episodes)
    report = dict(objective=float(loss), parts={k: float(v) for k, v in parts.items()},
        counts=counts, diagnostic=metrics, qualityGates=quality_gates(metrics),
        queryPairs=paired_effect(arrays, labels, episodes), presenceCeilings=ceilings(arrays, labels))
    return report, arrays


def fit(bundle, manifest_sha, profile, seed, out):
    check_plan()
    need(profile in PROFILES and type(seed) is int and seed in PLAN["routeSeeds"], "FIT_PROFILE_SEED")
    if not torch.cuda.is_available() or "RTX PRO 4000" not in torch.cuda.get_device_name(0):
        raise RuntimeError("EDGE_RTX_PRO_4000_REQUIRED_NO_CPU_FIT")
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    manifest, splits, table = load_prepared(bundle, manifest_sha)
    model = load_initial(bundle, manifest, profile, seed)
    initial_full = small.state_sha(model.state_dict())
    frozen_sha = small.state_sha(state_subset(model))
    root = Path(out)
    root.mkdir(parents=True, exist_ok=False)
    freeze = dict(profile=profile, routeSeed=seed, source=sources(), planSha256=PLAN_SHA,
        manifestSha256=manifest_sha, initialFullSha256=initial_full,
        frozenBackboneSha256=frozen_sha, frozenBackboneModelSha256=PLAN["frozenBackboneModelSha256"],
        parameterCounts=PARAMETERS, optimizerUpdatesPlanned=160, objective="original N5 only",
        environment=dict(python=platform.python_version(), torch=torch.__version__,
                         numpy=np.__version__, gpu=torch.cuda.get_device_name(0), tf32=False),
        heldoutOpened=False, activation=False)
    small.save_json(root/"freeze.json", freeze)
    model.to("cuda")
    trained = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trained, lr=PLAN["learningRate"], weight_decay=PLAN["weightDecay"])
    curves, evaluations = [], []
    begin = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    def evaluate(step):
        row = dict(step=step, splits={})
        for split, (data, episodes) in splits.items():
            result, arrays = measure(model, data, episodes, "cuda")
            if step == 0:
                p = arrays["presence"]
                need(np.array_equal(arrays["active"], .5*p*data["query"].numpy())
                     and np.array_equal(arrays["passive"], .5*p), "INITIAL_OUTPUT_FORM")
            output_name = f"step{step:03d}-{split}.npz"
            with (root/output_name).open("xb") as f:
                np.savez_compressed(f, **{k: arrays[k] for k in PROBABILITIES})
            result["outputFile"] = output_name
            result["outputSha256"] = small.sha(root/output_name)
            row["splits"][split] = result
            if profile == "P_QUERY_INDEPENDENT":
                need(all(v["maxAbs"] is None or v["maxAbs"] <= PLAN["queryInvariantGpuAtol"]
                         for v in result["queryPairs"].values()), "PASSIVE_QUERY_INVARIANCE")
        evaluations.append(row)

    evaluate(0)
    train = splits["train"][0]
    for step, indices in enumerate(table, 1):
        model.train()
        batch = {k: v[indices].to("cuda") for k, v in train.items()}
        optimizer.zero_grad(set_to_none=True)
        outputs, _ = model(batch)
        loss, parts, counts = objective(outputs, batch, "N5")
        need(bool(torch.isfinite(loss)), "NONFINITE_LOSS")
        loss.backward()
        need(all(p.grad is None for p in model.parameters() if not p.requires_grad), "FROZEN_GRADIENT")
        norm = torch.nn.utils.clip_grad_norm_(trained, PLAN["gradientClip"])
        need(bool(torch.isfinite(norm)), "NONFINITE_GRADIENT")
        optimizer.step()
        if step == 1 or step % 10 == 0:
            record = dict(step=step, loss=float(loss.detach()), gradientNorm=float(norm),
                parts={k: float(v.detach()) for k, v in parts.items()}, counts=counts,
                seconds=time.perf_counter()-begin)
            curves.append(record)
            print(json.dumps(record), flush=True)
    need(small.state_sha(state_subset(model)) == frozen_sha, "FROZEN_BACKBONE_CHANGED")
    evaluate(160)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    package = dict(format="ambient-route-causality-research-1", profile=profile, routeSeed=seed,
                   planSha256=PLAN_SHA, manifestSha256=manifest_sha,
                   state=state, acceptedForActivation=False)
    torch.save(package, root/"model.pt")
    saved = torch.load(root/"model.pt", map_location="cpu", weights_only=True)
    exact = all(torch.equal(v, saved["state"][k]) for k, v in state.items())
    cpu = RouteCausalityNet(profile)
    cpu.load_state_dict(saved["state"], strict=True)
    cpu.eval()
    model.eval()
    with torch.no_grad():
        expected, eh = model(parity_fixture("cuda"))
        actual, ah = cpu(parity_fixture("cpu"))
    errors = {k: float((expected[k].cpu()-actual[k]).abs().max()) for k in expected}
    errors["state"] = float((eh.cpu()-ah).abs().max())
    parity = exact and all(v <= PLAN["parityAtol"] for v in errors.values())
    result = dict(status="COMPLETE_ROUTE_CAUSALITY_FIT" if parity else "ROUTE_CAUSALITY_PARITY_FAIL",
        profile=profile, routeSeed=seed, planSha256=PLAN_SHA, manifestSha256=manifest_sha,
        source=freeze["source"], initialFullSha256=initial_full, frozenBackboneSha256=frozen_sha,
        frozenBackboneUnchanged=True, parameterCounts=PARAMETERS, optimizerUpdates=len(table),
        curves=curves, evaluations=evaluations, fullEvaluationScenes=128,
        modelSha256=small.sha(root/"model.pt"), reloadExact=exact, cpuReloadMaxAbs=errors,
        reloadScope="same-process CPU reload; one synthetic 8-window input, not train/dev or cold child",
        parityAtol=PLAN["parityAtol"], syntheticParityForwards=2,
        seconds=time.perf_counter()-begin, peakAllocatedBytes=torch.cuda.max_memory_allocated(),
        heldoutOpened=False, activation=False)
    small.save_json(root/"result.json", result)
    print(json.dumps(dict(status=result["status"], updates=len(table), seconds=result["seconds"])), flush=True)
    if not parity:
        raise RuntimeError("ROUTE_PARITY_FAILED_NO_RETRY")


def class_changes(control, candidate):
    high = {"presenceRecall", "activeRecall", "passiveRecall"}
    rates = ("presenceFpr", "presenceRecall", "absentQueryFpr", "activeRecall", "passiveFpr",
             "passiveRecall", "hardAbsentQueryFpr", "ordinaryAbsentQueryFpr", "longFalseFocus")
    events = ("activeOnset", "passiveRise", "presenceDisappearance", "focusRelease")
    result, regressions, improvements, unavailable = {}, [], [], []
    for name in CLASSES:
        a, b = control["classes"][name], candidate["classes"][name]
        row = dict(ratios={}, events={})
        for key in rates:
            av, bv = a[key], b[key]
            need(av["denominator"] == bv["denominator"], "COMPARISON_DENOMINATOR")
            delta = None if av["rate"] is None else bv["rate"]-av["rate"]
            label = name+"/"+key
            if delta is None:
                unavailable.append(label)
            elif delta != 0:
                (improvements if (delta > 0) == (key in high) else regressions).append(label)
            row["ratios"][key] = dict(control=av, candidate=bv, delta=delta)
        for key in events:
            av, bv = a[key], b[key]
            need(av["opportunities"] == bv["opportunities"] and av["excluded"] == bv["excluded"],
                 "COMPARISON_EVENTS")
            metrics = ("opportunities", "misses", "p95Windows", "deadlinePass")
            row["events"][key] = {label: {k: value[k] for k in metrics}
                                 for label, value in (("control", av), ("candidate", bv))}
            label = name+"/"+key
            if not av["opportunities"]:
                unavailable.append(label)
                continue
            pa = float("inf") if av["p95Windows"] is None else av["p95Windows"]
            pb = float("inf") if bv["p95Windows"] is None else bv["p95Windows"]
            ha = sum(x["lagWindows"] is not None and x["lagWindows"] <= 3 for x in av["events"])
            hb = sum(x["lagWindows"] is not None and x["lagWindows"] <= 3 for x in bv["events"])
            row["events"][key]["control"]["deadlineHits"] = ha
            row["events"][key]["candidate"]["deadlineHits"] = hb
            if bv["misses"] > av["misses"] or pb > pa or hb < ha:
                regressions.append(label)
            if bv["misses"] < av["misses"] or pb < pa or hb > ha:
                improvements.append(label)
        result[name] = row
    decision = ("NO_JOINT_IMPROVEMENT" if regressions else "MECHANISM_ONLY" if unavailable or not improvements
                else "PAIRED_IMPROVEMENT")
    return dict(decision=decision, classes=result, regressions=regressions,
                improvements=improvements, unavailable=unavailable)


def compare(run_root, bundle, manifest_sha, out):
    """Numeric receipt comparison; never creates optimizer or evaluates a model."""
    manifest, _, _ = load_prepared(bundle, manifest_sha)
    root = Path(run_root)
    fits, summaries = {}, {}
    for seed in PLAN["routeSeeds"]:
        records = {}
        for profile in PROFILES:
            folder = root/(str(seed)+"-"+profile)
            r = read(folder/"result.json")
            need(r["status"] == "COMPLETE_ROUTE_CAUSALITY_FIT" and r["profile"] == profile
                 and r["routeSeed"] == seed and r["optimizerUpdates"] == 160, "FIT_COMPLETION")
            need(r["planSha256"] == PLAN_SHA and r["manifestSha256"] == manifest_sha
                 and r["source"] == sources() and r["frozenBackboneUnchanged"] is True, "FIT_BINDING")
            need(r["initialFullSha256"] == manifest["initials"][str(seed)]["full"]
                 and r["frozenBackboneSha256"] == manifest["initials"][str(seed)]["backbone"], "FIT_INITIAL")
            need(r["reloadExact"] is True and all(v <= PLAN["parityAtol"] for v in r["cpuReloadMaxAbs"].values()),
                 "FIT_PARITY")
            need(small.sha(folder/"model.pt") == r["modelSha256"] and r["activation"] is False
                 and r["heldoutOpened"] is False and r["fullEvaluationScenes"] == 128, "FIT_ARTIFACT")
            need([x["step"] for x in r["evaluations"]] == [0, 160], "FIT_EVALUATION_SCHEDULE")
            for e in r["evaluations"]:
                need(set(e["splits"]) == {"train", "dev"}, "FIT_SPLITS")
                for split in ("train", "dev"):
                    v = e["splits"][split]
                    expected_name = f"step{e['step']:03d}-{split}.npz"
                    need(v["outputFile"] == expected_name and small.sha(folder/expected_name) == v["outputSha256"],
                         "OUTPUT_ARTIFACT")
            records[profile] = r
            fits[str(seed)+"-"+profile] = dict(resultSha256=small.sha(folder/"result.json"),
                modelSha256=r["modelSha256"], optimizerUpdates=160, initialFullSha256=r["initialFullSha256"])
        summary = dict(initialParametersExact=True, initialOutputsExact=True, splits={})
        for split in ("train", "dev"):
            files = [root/(str(seed)+"-"+p)/("step000-"+split+".npz") for p in PROFILES]
            with np.load(files[0], allow_pickle=False) as a, np.load(files[1], allow_pickle=False) as b:
                need(set(a.files) == set(b.files) == set(PROBABILITIES)
                     and all(np.array_equal(a[k], b[k]) for k in PROBABILITIES), "PAIRED_INITIAL_OUTPUTS")
            s = records["S_SHARED"]["evaluations"][-1]["splits"][split]
            p = records["P_QUERY_INDEPENDENT"]["evaluations"][-1]["splits"][split]
            summary["splits"][split] = dict(
                comparison=class_changes(s["diagnostic"], p["diagnostic"]),
                originalQualityGates={"control": s["qualityGates"], "candidate": p["qualityGates"]},
                queryPairs={"control": s["queryPairs"], "candidate": p["queryPairs"]},
                presenceCeilings={"control": s["presenceCeilings"], "candidate": p["presenceCeilings"]})
        summaries[str(seed)] = summary
    report = dict(status="COMPLETE_ROUTE_CAUSALITY_COMPARISON", planSha256=PLAN_SHA,
        manifestSha256=manifest_sha, source=sources(), fits=fits, seeds=summaries,
        optimizerUpdates=sum(r["optimizerUpdates"] for r in fits.values()), evaluationScenes=512,
        comparisonModelForwards=0, additionalTraining=False, heldoutOpened=False, activation=False)
    need(report["optimizerUpdates"] == PLAN["maximumTotalUpdates"], "TOTAL_UPDATES")
    small.save_json(out, report)
    return dict(status=report["status"], optimizerUpdates=report["optimizerUpdates"],
                decisions={s: {k: v["comparison"]["decision"] for k, v in r["splits"].items()}
                           for s, r in summaries.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--train-bundle", required=True)
    prep.add_argument("--backbone", required=True)
    prep.add_argument("--out", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--bundle", required=True)
    f.add_argument("--manifest-sha", required=True)
    f.add_argument("--profile", choices=PROFILES, required=True)
    f.add_argument("--seed", type=int, choices=PLAN["routeSeeds"], required=True)
    f.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--run-root", required=True)
    c.add_argument("--bundle", required=True)
    c.add_argument("--manifest-sha", required=True)
    c.add_argument("--out", required=True)
    args = p.parse_args()
    if args.mode == "prepare":
        print(json.dumps(prepare(args.train_bundle, args.backbone, args.out)))
    elif args.mode == "fit":
        fit(args.bundle, args.manifest_sha, args.profile, args.seed, args.out)
    else:
        print(json.dumps(compare(args.run_root, args.bundle, args.manifest_sha, args.out)))
