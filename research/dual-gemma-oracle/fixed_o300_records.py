"""Signatures and row-level custody for the fixed O receiver diagnostic (no model calls)."""
import hashlib
import json
import sys
from pathlib import Path

KIT_SHA = "25685c172607c86f4756c35268d53adf51e8bc29104204d37aa325b4966c9538"
REGISTRATIONS = {
    "physical": {
        "step":300, "count":72,
        "plan":"51c6faefc2e17b25ff2c08409f5505df117069400793e2b761f00101aaa9eccb",
        "index":"64b77580425febdc79f478a17c11e172857a92f4e53511b79682c741248e4298",
        "O":["839ea696d7b715c70775fe23d8c5901b27838829c66c0c2457d1f29336efdee0",
             "38bb3f0a1f79089d213cf25c113655e1ecb63e2ca5843252b8a4655bdf45144a"],
        "S":["92b59f5ae12079ee1ca2feaa86b3f6d68378f1089648b68ff5389a6d426a18b5",
             "e58d02969ee434b5e7dcaf7ca62ac8eb9e11c1c7bd0197ac8755d1d6ba2cf676"]},
    "fixture": {
        "step":2, "count":12,
        "plan":"6ccec01c501f213efaa9d848b0930e072845385ac59b2c54a7539f0bef2a000e",
        "index":"b637a03ad4172e3e22e502949b9779c44a10b655b2f7cef6bfe75bf9092d98a1",
        "O":["576d59e6fbc88ffb4cd628d12ffd84c74f03fadac4af5cec9349d60a21956a3d",
             "4098db1ac76b6af421ae3c5f703069f801dc16606dcdcbeda318776db3c8177a"],
        "S":["391ba28d83ce226e9bb7da1fd7418e0a92263da96bb1e8e08a7d74787906f26f",
             "d2447fed2f1a7fd79886fc5ad021a52ee92b16ed82d6a885a9e5a1c373bc2021"]}
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verified(path, digest):
    require(sha(path) == digest, f"incorrect file SHA: {Path(path).name}")
    return json.loads(Path(path).read_bytes())


def write(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, allow_nan=False, ensure_ascii=False, sort_keys=True)
        f.write("\n")


def source_kit(root):
    root = root.resolve(strict=True)
    doc = verified(root / "source-manifest.json", KIT_SHA)
    for name, record in doc["files"].items():
        require(sha(root/name) == record["sha256"], f"changed issued module: {name}")
    # The original release is a standard-library verifier plus three flat module directories.
    # Prevent a loose extra .py/package from overriding an imported dependency.
    for dirname in ("channels","oracle","ops"):
        directory=root/dirname
        extras = [p.name for p in directory.iterdir() if
                  (p.suffix in (".py",".pyc",".pyd",".so") or (p.is_dir() and (p/"__init__.py").exists()))
                  and p.relative_to(root).as_posix() not in doc["files"]]
        require(not extras, f"additional executable in issued {dirname}: {extras}")
    sys.path[:0] = [str(root/name) for name in ("channels","oracle","ops")]
    return doc


def registered_rows(path, digest, step, keys, expected):
    require(sha(path) == digest, f"changed archive member: {path.name}")
    found = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["phase"] != "held_out_post_update" or row["step"] != step or row.get("split","calibration") != "calibration":
                continue
            key = tuple(row[name] for name in keys)
            require(key in expected and key not in found, "misassigned/duplicate historical calibration row")
            found[key] = row
    require(set(found) == expected, f"missing original {path.name} rows")
    return found


def arm_return(root, arm, receipt, ids, fixture):
    step, (terminal_sha, calibration_sha) = receipt["step"], receipt[arm]
    terminal=verified(root/"complete.json", terminal_sha)
    training=verified(root/"training/complete.json", terminal["training_sha256"])
    require(terminal["status"]=="COMPLETE" and terminal["condition"]==arm and
            terminal["scope"]==("cpu_fixture" if fixture else "physical_B_diagnostic") and
            terminal["actual_updates"]==training["last_step"]==training["actual_updates"]==step and
            training["start_after"]==0 and training["binding"]["arm"]=="B" and
            training["binding"]["fixture"] is fixture and training["binding"]["run"]==terminal["run"],
            "wrong training endpoint")
    name=f"checkpoints/step-{step:06d}.pt"
    require(training["last_checkpoint"]==name and training["last_checkpoint_sha256"]==terminal["checkpoint_sha256"]
            and training["calibration"][str(step)]["sha256"]==calibration_sha,
            "wrong numbered checkpoint or its calibration")
    cal=verified(root/f"training/calibration-{step:06d}.json",calibration_sha)
    require([row["pair"] for row in cal["rows"]]==ids and cal["pairs"]==len(ids), "changed calibration order")
    maps=verified(root/"mapping.json", terminal["mapping_sha256"])
    slots=registered_rows(root/"slot-sources.jsonl",terminal["slots_sha256"],step,("pair",),{(p,) for p in ids})
    reads=registered_rows(root/"calibration-reads.jsonl", terminal["calibration_reads_sha256"], step,
                          ("pair","condition","member"), {(p,c,m) for p in ids for c in ("matched","swapped") for m in (0,1)})
    identity=terminal["comparison_identity"]
    require(identity["plan_sha256"]==receipt["plan"] and identity["index_sha256"]==receipt["index"] and
            training["binding"]["runtime_identity"]["oracle_condition"]==arm and
            training["binding"]["runtime_identity"]["oracle_map_sha256"]==terminal["mapping_sha256"],
            "different original calculation or donor map")
    return {"terminal":terminal, "training":training,"cal_rows":{r["pair"]:r for r in cal["rows"]},
            "map":maps["calibration"],"slots":slots,"reads":reads,"checkpoint":root/"training"/name}


def prepare(args):
    from bridge_campaign import indexed
    from bridge_fit import cache_identity, load_file
    from campaign_plan import TRAIN, canonical, raw_index
    from oracle_slots import donor_map
    from pilot_inputs import file_sha
    fixture=args.cpu_fixture
    reg=REGISTRATIONS["fixture" if fixture else "physical"]
    plan=verified(args.plan, reg["plan"])
    require(sha(args.index)==reg["index"] and file_sha(args.train)==TRAIN, "wrong original cache or training source")
    ids=plan["calibration_pairs"]
    require(len(ids)==len(set(ids))==reg["count"] and plan["check_at"][-1]==reg["step"],
            "wrong registered calibration denominator")
    roots={a:arm_return(getattr(args,a.lower()),a,reg,ids,fixture) for a in ("O","S")}
    original,shuffle=(roots[a]["terminal"] for a in ("O","S"))
    require(shuffle["prior_o_sha256"]==reg["O"][0] and original["comparison_identity"]==shuffle["comparison_identity"]
            and original["checkpoint_sha256"]!=shuffle["checkpoint_sha256"], "O/S ancestry or identities differ")
    fit,cal=(indexed(args.index,reg["index"],plan,reg["plan"],split) for split in ("fit","calibration"))
    rows,_=raw_index(args.train,TRAIN)
    kinds={p:rows[p]["kind"] for p in ids}
    for condition, returned in roots.items():
        binding=returned["training"]["binding"]
        require(binding["plan_sha256"]==reg["plan"] and binding["plan_content_sha256"]==canonical(plan) and
                binding["fit_cache"]==cache_identity(fit) and binding["cal_cache"]==cache_identity(cal),
                "original training belongs to different data")
        require(returned["map"]==donor_map(ids,kinds,condition,"calibration",original["comparison_identity"]["seed"]),
                "wrong registered physical donor assignment")
    saved=load_file(roots["O"]["checkpoint"],original["checkpoint_sha256"],"B",reg["plan"])
    require(saved["binding"]==roots["O"]["training"]["binding"] and saved["step"]==reg["step"] and
            saved["terminal"]==roots["O"]["training"]["status"] and
            saved["calibrations"][reg["step"]]["sha256"]==reg["O"][1], "O weights do not bind O post-update rows")
    del saved
    first={}
    for p in ids:
        first.setdefault(kinds[p],p)
    require(len(first)==6, "incomplete six classes")
    if args.panel=="all":
        selected=ids
    else:
        selected=[p for p in ids if (p in first.values()) == (args.panel=="first-per-kind")]
    return plan,reg,roots,fit,cal,kinds,selected


def wire_data(cal, roots, key, width, physical):
    from bridge_fit import sample
    from oracle_slots import oracle_slots
    from pilot_worker import tensor_sha
    d=sample(cal,key,width)
    wires, donors = {"real":d["wires"]}, {}
    for arm,source in roots.items():
        donor=source["map"][key]
        other=d if donor==key else sample(cal,donor,width)
        require(other["kind"]==d["kind"] and
                (donor==key or set(other["events"]).isdisjoint(d["events"])), "wrong paired calibration donor")
        wire,members=oracle_slots(d,other,width,physical)
        old=source["slots"][(key,)]
        row=source["cal_rows"][key]
        require((old["split"],old["condition"],old["donor_pair"],old["boundary"],old["blind_ids_sha256"])
                ==("calibration",arm,donor,d["boundary"],tensor_sha(d["ids"])) and
                old["layer_order"]==[24,30]*4 and row["events"]==list(d["events"])
                and row["targets"]==list(d["targets"]) and row["kind"]==d["kind"],"different question, geometry or truth")
        for i, member in enumerate(members):
            # RMS arrival statistics can differ in their last FP64 bit across CPU versions.
            # Every cast, source, layer and resulting BF16 wire remains byte-bound.
            same_fields=("member","to_event","teacher_event","teacher_uid","layer_sha256","sender_sha256","slots_sha256")
            require(all(old["members"][i][k]==member[k] for k in same_fields), "different actual teacher or wire bytes")
        for c in ("matched","swapped"):
            for m in (0,1):
                j=m if c=="matched" else 1-m
                a=source["reads"][key,c,m]
                require((a["oracle_condition"],a["source_pair"],a["source_member"],a["target_event"],a["teacher_event"],
                         a["teacher_uid"],a["wire_sha256"],a["read_position"],a["sites"]) ==
                        (arm,donor,j,d["events"][m],members[j]["teacher_event"],members[j]["teacher_uid"],
                         members[j]["slots_sha256"],d["ids"].shape[1]-1,[6,12,18,24,30]),"archived read differs from typed slot")
        wires[arm], donors[arm]=wire,members
    for i,t in enumerate(d["source_trace"]):
        require(t["uid"] and t["event"]==d["events"][i] and t["kind"]=="right" and
                (not physical or t["sender_wire_sha256"]==tensor_sha(wires["real"][i])),
                "unbound original event sender")
    q=d["question_trace"]
    require(q["uid"] and q["kind"]=="question" and q["event"] is None, "question input not blind")
    return d,wires,donors
