"""Run or independently score one registered Stage 1 job on the frozen, shared Gemma pair."""
import argparse
import json
import os
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter

from campaign_plan import DEV, TRAIN, canonical, raw_index, read, receiver_math
from pilot_inputs import file_sha, require


def indexed(index, sha, plan, plan_sha, split):
    from campaign_cache import Cache
    require(file_sha(index) == sha, "wrong cache index")
    entry = json.loads(index.read_bytes())
    require(entry["plan_sha256"] == plan_sha, "campaign cache index belongs to another plan")
    parts = entry["parts"][split]
    src, rx = parts["source"], parts["receiver"]
    cache = Cache((index.parent/src["receipt"]).parent, (index.parent/rx["receipt"]).parent,
                 src["sha256"], rx["sha256"], plan, plan_sha, split)
    cache.preregistered_donors = entry["donors"].get(split)
    return cache


def write(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(value, out, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def bind(args, plan):
    from campaign_cache import Cache, donor_panel
    parts = {}
    donors = {}
    source_runs = set()
    for key, filename, digest in args.entry:
        split, role = key.split("/")
        require(split in plan["splits"] and role in ("source", "receiver"), "unknown cache split or role")
        p = Path(filename).resolve(strict=True)
        group = parts.setdefault(split, {})
        require(role not in group and p.name == "complete.json" and file_sha(p) == digest, "wrong or duplicated cache part")
        group[role] = {"receipt":str(p), "sha256":digest}
    for split, group in parts.items():
        require(set(group) == {"source","receiver"}, "provide both complete role receipts")
        src, rx = group["source"], group["receiver"]
        obj = Cache(Path(src["receipt"]).parent, Path(rx["receipt"]).parent, src["sha256"], rx["sha256"],
                    plan, args.plan_sha256, split)
        source_runs.add(obj.parts["source"][1]["run"])
        if split!="fit":
            donors[split] = donor_panel(obj)
    require(len(source_runs) == 1, "registered splits were collected in different campaigns")
    idx = args.out / "cache-index.json"
    for group in parts.values():
        for part in group.values():
            raw = Path(part["receipt"])
            try:
                part["receipt"] = Path(os.path.relpath(raw, idx.parent.resolve())).as_posix()
            except ValueError:
                # Different Windows drives can be rebound from the two signed role receipts after transfer.
                part["receipt"] = raw.as_posix()
    write(idx, {"plan_sha256":args.plan_sha256, "parts":parts, "donors":donors})
    return {"status":"COMPLETE", "parts":sorted(parts), "cache_index_sha256":file_sha(idx), "run":source_runs.pop()}


def registered_checkpoint(args, plan, fit_cache, cal_cache, runtime_identity):
    """Only a settled paired-training endpoint may enter the ordinary development evaluator."""
    from bridge_fit import load_file, cache_identity
    saved = load_file(args.checkpoint,args.checkpoint_sha256,args.arm,args.plan_sha256)
    parent = args.checkpoint.parent
    training = (parent.parent if parent.name=="checkpoints" else parent)/"complete.json"
    terminal = json.loads(training.read_bytes())
    step = saved["step"]
    state = saved["terminal"]
    complete = state=="TRAINING_COMPLETE" and step==plan["max_steps"]
    stopped = state=="EARLY_STOP" and step==300 and plan["scope"]=="full_26b_research"
    require(complete or stopped, "intermediate update cannot enter the final comparison")
    require(terminal["status"]==state and terminal["last_step"]==step and
            terminal["last_checkpoint_sha256"]==args.checkpoint_sha256 and
            file_sha(training.parent/terminal["last_checkpoint"])==args.checkpoint_sha256,
            "checkpoint and its completed training run differ")
    bind = saved["binding"]
    require(bind==terminal["binding"] and bind["plan_content_sha256"]==canonical(plan)
            and bind["fit_cache"]==cache_identity(fit_cache) and bind["cal_cache"]==cache_identity(cal_cache)
            and bind["runtime_identity"]==runtime_identity, "different training, calibration or execution source")
    # A checkpoint can carry an integer step key. JSON receipts use a string key.
    if stopped:
        for k in (50,300):
            c = json.loads((training.parent/f"calibration-{k:06d}.json").read_bytes())
            require(len(c["rows"])==len(plan["calibration_pairs"]) and
                    file_sha(training.parent/f"calibration-{k:06d}.json")==terminal["calibration"][str(k)]["sha256"]
                    and c["median_advantage"]<=0 and c["strict_flips"]==0, "unsettled direction stop")
    return {"state":state,"step":step,"checkpoint_sha256":args.checkpoint_sha256,
            "training_sha256":file_sha(training),"run":bind["run"],"fit_cache":bind["fit_cache"],
            "cal_cache":bind["cal_cache"],"runtime_identity":runtime_identity}


def real_network(args, plan):
    settings = receiver_math(plan)
    if settings and args.action == "cache":
        require(not args.cpu_fixture, "native role cache requires an actual device")
        from campaign_native_cache import run
        return run(args, plan)
    from packed_pilot import runtime
    require(args.cpu_fixture == (plan["scope"] == "tiny_cpu_fixture"), "device scope does not match the signed plan")
    evidence = {}
    with runtime(args,evidence) as (net,proc,device):
        result = execute_loaded(args,plan,net,proc,device,evidence)
    if args.action == "train":
        write(args.out / "device-summary.json", evidence)
    return result


@contextmanager
def receiver_context(args, plan, network, device, evidence):
    identity = {k:evidence[k] for k in ("verified_model_files","worker")}
    identity["decoder_sha256"] = file_sha(args.decoder) if not args.cpu_fixture else None
    identity["scope"] = plan["scope"]
    settings = receiver_math(plan)
    if settings is None:
        args.runtime_identity = identity
        yield identity
        return

    require(not args.cpu_fixture and device.type == "cuda", "packed receiver math needs a CUDA device")
    from importlib.metadata import version
    import language_math
    import language_math_ops
    import native_expert_math
    import torch
    arithmetic = language_math_ops.CudaArithmetic()
    identity["receiver_math"] = dict(settings)
    identity["math_sources"] = {module.__name__: file_sha(Path(module.__file__)) for module in
                                (language_math, language_math_ops, native_expert_math)}
    identity["native_sources"] = dict(language_math_ops.WHEEL_FILES)
    identity["vllm"] = version("vllm")
    identity["compute_capability"] = list(torch.cuda.get_device_capability(device))
    args.runtime_identity = identity
    with ExitStack() as stack:
        scales = stack.enter_context(native_expert_math.correction(network, settings["expert"]))
        require(len(scales) == 30, "expected the thirty checkpoint-backed expert layers")
        stack.enter_context(language_math.language_correction(network, settings["language"], arithmetic))
        yield identity
        evidence["receiver_math"] = {"settings":settings, "expert_layers":len(scales),
                                     "operators":arithmetic.identities()}


def execute_loaded(args, plan, network, processor, device, evidence):
    started = perf_counter()
    require(not (receiver_math(plan) and args.action == "cache"),
            "build the native cache through the cache action before running a packed receiver")
    with receiver_context(args, plan, network, device, evidence) as identity:
        return execute_action(args, plan, network, processor, device, evidence, identity, started)


def check_cache_runtime(cache, identity):
    if "receiver_math" not in identity:
        require(cache.parts["receiver"][1]["runtime_identity"] == identity,
                "packed receiver and its cache differ")
        return
    for role in ("source", "receiver"):
        cached = cache.parts[role][1]["runtime_identity"]
        require(cached.get("backend") == identity["receiver_math"]["cache"]
                and cached.get("scope") == identity["scope"]
                and cached.get("verified_model_files") == identity["verified_model_files"],
                "native cache role or model revision differs from the packed receiver")


def execute_action(args, plan, network, processor, device, evidence, identity, started):
    from packed_pilot import memory
    from campaign_cache import collect, read_sender
    if args.action == "cache":
        result = collect(args, plan, network, processor, device)
    elif args.action == "train":
        from bridge_fit import fit
        fit_cache = indexed(args.index, args.index_sha256, plan, args.plan_sha256, "fit")
        cal_cache = indexed(args.index, args.index_sha256, plan, args.plan_sha256, "calibration")
        for cache in (fit_cache, cal_cache):
            check_cache_runtime(cache, identity)
        _, args.layer_scale_tensor = read_sender(args.sender, plan)
        result = fit(args, plan, network, device, fit_cache, cal_cache)
        require(result["status"] in ("EARLY_STOP", "TRAINING_COMPLETE", "SEGMENT_COMPLETE"), "unknown trainer terminal")
        original = args.out / result["last_checkpoint"]
        require(file_sha(original) == result["last_checkpoint_sha256"], "training output checkpoint differs")
        alias = args.out / "model.pt"
        try:
            os.link(original, alias)
        except OSError:
            with alias.open("xb") as dest, original.open("rb") as src:
                from shutil import copyfileobj
                copyfileobj(src, dest)
        require(file_sha(alias) == result["last_checkpoint_sha256"], "published checkpoint differs")
    else:
        from campaign_eval import evaluate
        c = indexed(args.index, args.index_sha256, plan, args.plan_sha256, args.split)
        fit_c = indexed(args.index,args.index_sha256,plan,args.plan_sha256,"fit")
        cal_c = indexed(args.index,args.index_sha256,plan,args.plan_sha256,"calibration")
        for cache in (fit_c, cal_c, c):
            check_cache_runtime(cache, identity)
        point = registered_checkpoint(args,plan,fit_c,cal_c,identity)
        pairs, _ = raw_index(args.data, DEV if args.split=="dev" else TRAIN)
        result = evaluate(args, plan, network, device, c, {pid:pairs[pid]["family"] for pid in c.pair_ids})
        result["training"] = point
    evidence.update(after_execution=memory(device), execute_seconds=perf_counter()-started)
    if args.action == "train":
        return result
    return {**result, "status":"COMPLETE", "runtime":evidence}


def comparison(args, plan):
    from campaign_score import interval, summarize
    from campaign_eval import CONDITIONS
    from math import isfinite
    items = []
    for arm, path, digest in (("A",args.score_a,args.sha_a),("B",args.score_b,args.sha_b)):
        require(file_sha(path)==digest, "wrong independent score")
        s=json.loads(path.read_bytes())
        require(s["status"]=="COMPLETE" and s["plan_sha256"]==args.plan_sha256 and
                s["scope"]==plan["scope"] and s["arm"]==arm and s["split"]=="dev", "wrong arm, panel or plan")
        require([x["pair"] for x in s["rows"]]==plan["splits"]["dev"]["pairs"], "incomplete public development panel")
        for row in s["rows"]:
            targets = row["targets"]
            require(sorted(targets)==[0,1] and set(row["predictions"])==set(CONDITIONS), "incomplete case predictions")
            for cond in CONDITIONS:
                margins = row["margin_a_minus_b"][cond]
                require(len(margins)==2 and all(isfinite(v) for v in margins), "invalid registered candidate margin")
                choices=[0 if m>0 else 1 if m<0 else None for m in margins]
                require(choices==row["predictions"][cond] and row["both"][cond]==(choices==targets),
                        "declared directions differ from the two member margins")
            other = row["predictions"]["swapped"]==[1-x for x in targets]
            require(row["swapped_both_other"]==other and row["strict_flip"]==(row["both"]["matched"] and other)
                    and row["donor_solvable"]==(row["donor"]==targets), "inconsistent donor or strict outcome")
        require(summarize(s["rows"])==s["summary"],"summary differs from the individual paired outcomes")
        anchors=s["anchors"]
        require([item["anchor"] for item in anchors]==plan["splits"]["dev"]["anchors"],"incomplete registered anchors")
        for value,reported in (("kl","anchor_mean_kl"),("teacher_to_open_kl","teacher_to_open_mean_kl"),
                               ("teacher_to_off_kl","teacher_to_off_mean_kl")):
            actual=[item[value] for item in anchors]
            require(all(isfinite(v) for v in actual) and sum(actual)/len(actual)==s[reported],
                    "mean KL differs from the individual raw-derived anchors")
        items.append(s)
    a,b=items
    require(a["cache_sha256"]==b["cache_sha256"], "different source, receiver or donor cache")
    for key in ("fit_cache","cal_cache","runtime_identity","run"):
        require(a["training"][key]==b["training"][key], "arms did not share registered training origin")
    deltas=[]
    for l,r in zip(a["rows"], b["rows"], strict=True):
        require(all(l[k]==r[k] for k in ("pair","family","kind","targets","donor","donor_solvable")), "inconsistent paired item")
        sel=l["donor"]==l["targets"]
        require(sel==l["donor_solvable"], "wrong donor-solvable set")
        flips=[]
        for row in (l,r):
            match=row["predictions"]["matched"]==row["targets"]
            swap=row["predictions"]["swapped"]==[1-x for x in row["targets"]]
            require((match and swap)==row["strict_flip"], "wrong declared strict flip")
            flips.append(int(match and swap))
        deltas.append((l["family"], flips[1]-flips[0],sel))
    def stats(rows):
        return {"pairs":len(rows),"difference":sum(v for _,v,_ in rows),
                "B_minus_A_rate":sum(v for _,v,_ in rows)/len(rows) if rows else None,
                "paired_ci95":interval([(f,v) for f,v,_ in rows])}
    return {"status":"COMPLETE","scope":plan["scope"],"plan_sha256":args.plan_sha256,
            "scores_sha256":{"A":args.sha_a,"B":args.sha_b}, "training":{r["arm"]:r["training"] for r in items}, "all":stats(deltas),
            "donor_solvable":stats([row for row in deltas if row[2]]),
            "arms":{r["arm"]:{"counts":r["summary"],"anchor_mean_kl":r["anchor_mean_kl"],
                              "teacher_to_open_mean_kl":r["teacher_to_open_mean_kl"],"teacher_to_off_mean_kl":r["teacher_to_off_mean_kl"]} for r in items}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    subs=parser.add_subparsers(dest="action",required=True)
    for action in ("cache","bind","train","eval","score","compare"):
        p=subs.add_parser(action)
        def path(name, **kwargs):
            p.add_argument("--"+name,type=Path,**kwargs)
        if action != "cache":
            path("transformers-wheel")
        path("plan",required=True)
        p.add_argument("--plan-sha256",required=True)
        path("out",required=True)
        if action in ("cache","train","eval"):
            for name in ("model","train","pilot","sender"):
                path(name,required=True)
            path("decoder")
            p.add_argument("--run",required=True)
            p.add_argument("--reserve-mib",type=int,default=12288)
            p.add_argument("--expert-cache-mib",type=int,default=512)
            p.add_argument("--cpu-fixture",action="store_true")
        if action in ("score","eval","train"):
            path("index",required=True)
            p.add_argument("--index-sha256",required=True)
            p.add_argument("--arm",choices=("A","B"),required=True)
        if action in ("score","eval","cache"):
            path("data",required=True)
            p.add_argument("--split",choices=(("fit","calibration","dev") if action=="cache" else ("calibration","dev")),required=True)
        if action == "cache":
            p.add_argument("--role",choices=("source","receiver"),required=True)
            p.add_argument("--resume-cache",action="store_true")
        elif action == "bind":
            p.add_argument("--entry",nargs=3,action="append",required=True,metavar=("SPLIT/ROLE","COMPLETE","SHA256"))
        elif action == "train":
            path("resume")
            p.add_argument("--resume-sha256")
            p.add_argument("--stop-after",type=int)
        elif action in ("eval","score"):
            p.add_argument("--checkpoint-sha256",required=True)
            if action=="eval":
                path("checkpoint",required=True)
            else:
                path("eval-root",required=True)
                p.add_argument("--eval-sha256",required=True)
        else:
            for arm in ("a","b"):
                path("score-"+arm,required=True)
                p.add_argument("--sha-"+arm,required=True)
    args=parser.parse_args()
    plan=read(args.plan,args.plan_sha256)
    wheel = getattr(args, "transformers_wheel", None)
    if wheel is None:
        return run_job(args, plan)
    require(receiver_math(plan) is not None, "a training wheel belongs to the native-cache campaign")
    from campaign_overlay import training_transformers
    with training_transformers(wheel):
        return run_job(args, plan)


def run_job(args, plan):
    if args.action=="train":
        require(bool(args.resume)==bool(args.resume_sha256), "resume path and digest must be supplied together")
    continuing=args.action=="cache" and args.resume_cache
    if continuing:
        require((args.out/"binding.json").is_file() and not (args.out/"complete.json").exists(),"no incomplete cache to continue")
    elif args.out.exists():
        require(args.out.is_dir() and not any(args.out.iterdir()),"output must be a fresh directory")
    args.out.mkdir(parents=True,exist_ok=True)
    try:
        if args.action in ("cache","train","eval"):
            m=real_network(args,plan)
        elif args.action=="bind":
            m=bind(args,plan)
        elif args.action=="compare":
            m=comparison(args,plan)
        else:
            from campaign_score import score
            cache=indexed(args.index,args.index_sha256,plan,args.plan_sha256,args.split)
            m=score(args,plan,cache)
        if args.action!="train":
            write(args.out/"complete.json",m)
        print(m["status"],file_sha(args.out/"complete.json"),flush=True)
    except BaseException as exc:
        f=args.out/"failed.json"
        if not f.exists():
            write(f,{"status":"INCOMPLETE","action":args.action,"error":repr(exc),"plan_sha256":args.plan_sha256})
        raise


if __name__ == "__main__":
    main()
