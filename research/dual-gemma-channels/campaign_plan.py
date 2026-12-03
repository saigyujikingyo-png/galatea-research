"""Freeze case identities, balanced macro-batches and the Stage 1 numerical recipe before either arm runs."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from pilot_inputs import PILOT, REV, TRAIN, file_sha, require

DEV = "71111c31067569dc375f480d107e8bc126819de5117eec7fd3ac285c13b213e8"
FOLDS = "a4b2b2ca0c8762f1513555f550b55aa01d0abb27a9a6c83a3ba0a0c45ecdeb92"
REAL_SENDER = "9acdd8093ef2dccfe757a660d2c9dd6ad741b15cd0ac7f0549cf13a678314862"
TINY_SENDER = "ccf6ee24a79431d166b083779a3f20b7c2933aaf3e97debd86ad343fb5b29ca5"
KINDS = ("detail", "environment", "preference", "revision", "spatial", "tracking")


def canonical(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()


def ordered(ids, lane):
    return sorted(ids, key=lambda i: canonical([20261129,lane,i]))


def raw_index(path, digest):
    require(file_sha(path) == digest, "wrong public dataset bytes")
    with zipfile.ZipFile(path) as z:
        pairs = json.loads(z.read("pairs.json"))
        anchors = json.loads(z.read("anchors.json"))
    return {p["pair"]:p for p in pairs}, {a["anchor"]:a for a in anchors}


def choose(pairs, ids, per_kind, lane):
    groups = []
    for kind in KINDS:
        pool = ordered([i for i in ids if pairs[i]["kind"] == kind], lane)
        require(len(pool) >= per_kind, "insufficient class coverage")
        groups.append(pool[:per_kind])
    return [list(group) for group in zip(*groups, strict=True)]


def create(train, dev, folds, pilot, fixture, device_smoke=False):
    require(not (fixture and device_smoke), "choose one smoke environment")
    short = fixture or device_smoke
    train_rows, train_anchors = raw_index(train, TRAIN)
    dev_rows, dev_anchors = raw_index(dev, DEV)
    require(file_sha(folds) == FOLDS and file_sha(pilot) == PILOT, "wrong group split or seed pilot")
    folds_data = json.loads(folds.read_bytes())
    fit, cal = folds_data["fit"], folds_data["calibration"]
    require(not {train_rows[i]["family"] for i in fit["pairs"]}.intersection(train_rows[i]["family"] for i in cal["pairs"]),
            "training family overlaps calibration")
    n = 2 if short else 900
    fit_blocks = choose(train_rows, fit["pairs"], n, "fit")
    a = ordered(fit["anchors"], "fit-anchor")[:4*n]
    cal_ids = sum(choose(train_rows, cal["pairs"], 1 if short else 12, "cal"), [])
    dev_ids = sum(choose(dev_rows,dev_rows,1 if short else 36,"dev"), [])
    batches = [{"pairs":b, "anchors":a[4*i:4*i+4]} for i,b in enumerate(fit_blocks)]
    parts = {"fit":{"pairs":sum(fit_blocks,[]), "anchors":a},
             "calibration":{"pairs":cal_ids,"anchors":ordered(cal["anchors"],"cal-anchor")[:4 if short else 48]},
             "dev":{"pairs":dev_ids, "anchors":ordered(dev_anchors,"dev-anchor")[:4 if short else 144]}}
    return {"schema":"galatea.gemma.bridge.8.v1", "scope":"tiny_cpu_fixture" if fixture else ("two-step-device-smoke" if device_smoke else "full_26b_research"),
            "seed":20261129,"revision":REV,"train_sha256":TRAIN,"dev_sha256":DEV,"pilot_sha256":PILOT,
            "folds_sha256":FOLDS,"sender_sha256":TINY_SENDER if fixture else REAL_SENDER,"slots":8,
            "max_steps":n,"local_steps":1 if short else 50,"check_at":[1,2] if short else [50,300],
            "learning_rate":0.0003,"clip":1.0,"weight_decay":0.0,
            "splits":parts,"batches":batches,"calibration_pairs":cal_ids,
            "early_stop":"At step 300 stop continuation if both registered looks had median oriented half-margin <=0 and zero strict flips.",
            "quality":"Report all and donor-solvable counts. The public dev panel is descriptive. A new sealed family panel is required for promotion."}


LANGUAGE_MODES = ("baseline", "rope", "router", "combined")


def receiver_math(plan):
    if "receiver_math" not in plan:
        return None
    settings = plan["receiver_math"]
    require(isinstance(settings, dict) and set(settings) == {"expert", "language", "cache"}
            and settings["expert"] == "w4a4-ste" and settings["language"] in LANGUAGE_MODES
            and settings["cache"] == "vllm-modelopt", "unsupported receiver math or cache backend")
    require(plan["scope"] in ("two-step-device-smoke", "full_26b_research"),
            "the native cache and packed receiver require a real model")
    return settings


def read(path, digest):
    require(file_sha(path) == digest, "wrong campaign plan")
    data = json.loads(path.read_bytes())
    require(data["schema"] == "galatea.gemma.bridge.8.v1" and data["revision"] == REV and data["slots"] == 8
            and data["train_sha256"] == TRAIN and data["dev_sha256"] == DEV, "unsupported campaign")
    receiver_math(data)
    return data


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("train","dev","folds","pilot","out"):
        ap.add_argument("--"+key,type=Path,required=True)
    ap.add_argument("--cpu-fixture",action="store_true")
    ap.add_argument("--device-smoke",action="store_true")
    ap.add_argument("--same-pilot-two-steps", action="store_true",
                    help="For a device smoke only, reuse the six original pairs and four anchors at both updates")
    ap.add_argument("--receiver-language-math", choices=LANGUAGE_MODES,
                    help="Use a native frozen cache and packed W4A4 receiver with the selected language arithmetic")
    args = ap.parse_args()
    plan = create(args.train,args.dev,args.folds,args.pilot,args.cpu_fixture,args.device_smoke)
    if args.same_pilot_two_steps:
        require(args.device_smoke and args.receiver_language_math is not None,
                "pilot reuse is a local two-step measurement with a native cache")
        pilot = json.loads(args.pilot.read_bytes())
        panel = {"pairs":[row["pair"] for row in pilot["rows"]], "anchors":[row["anchor"] for row in pilot["anchors"]]}
        require(len(set(panel["pairs"])) == len(panel["pairs"]) == 6
                and len(set(panel["anchors"])) == len(panel["anchors"]) == 4, "expected the registered six pairs and four anchors")
        plan.update(batches=[panel, panel], check_at=[], calibration_pairs=[],
                    splits={"fit":panel, "calibration":{"pairs":[], "anchors":[]}, "dev":{"pairs":[], "anchors":[]}},
                    quality="Same six pairs and four anchors at each update. Measures gradients and cold reopen only.")
    if args.receiver_language_math is not None:
        plan["receiver_math"] = {"expert":"w4a4-ste", "language":args.receiver_language_math, "cache":"vllm-modelopt"}
        receiver_math(plan)
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(plan,f,ensure_ascii=False,sort_keys=True,separators=(",",":"))
    print(file_sha(args.out))


if __name__ == "__main__":
    main()
