"""Import the 34 signed native pilot returns for the registered two-update smoke. No model is loaded."""
import argparse
import json
import os
from collections import Counter
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import torch

from campaign_cache import Cache, collect, json_new
from campaign_native_cache import BACKEND, COLLECTORS, native_values
from campaign_plan import DEV, REAL_SENDER, TRAIN, read
from native_alignment import panel, read_manifest, read_row, rows_by_case
from pilot_capture import cpu_prepare
from pilot_inputs import ASSETS, PILOT, REV, SHARDS, file_sha, inputs_identity, require


INDEX_SHA = "ac5e677ed9f8d9b689170bbae0c88ce163e284d02b09100e14afddaa9ec4a15c"


def check_plan(plan, pilot):
    pairs = [row["pair"] for row in pilot["rows"]]
    anchors = [row["anchor"] for row in pilot["anchors"]]
    fit = {"pairs": pairs, "anchors": anchors}
    empty = {"pairs": [], "anchors": []}
    require(len(set(pairs)) == len(pairs) == 6 and len(set(anchors)) == len(anchors) == 4, "wrong pilot panel")
    require(plan["scope"] == "two-step-device-smoke" and plan["max_steps"] == 2 and plan["local_steps"] == 1
            and plan["revision"] == REV and plan["sender_sha256"] == REAL_SENDER and plan["pilot_sha256"] == PILOT
            and plan["receiver_math"] == {"expert":"w4a4-ste","language":"combined","cache":BACKEND}
            and plan["splits"] == {"fit":fit,"calibration":empty,"dev":empty}
            and plan["batches"] == [fit, fit] and plan["check_at"] == [] and plan["calibration_pairs"] == [],
            "this importer accepts only the signed full pilot twice, with no calibration or development rows")


class PilotArchive:
    def __init__(self, args, pilot):
        self.roles = {}
        self.digests = {"source":args.source_sha256,"receiver":args.receiver_sha256}
        self.used = set()
        self.workers = {}
        runs = set()
        verified = ASSETS | SHARDS | {"model.safetensors.index.json":INDEX_SHA}
        uids = set()
        for role in ("source", "receiver"):
            folder = getattr(args, role)
            original = read_manifest(folder, self.digests[role])
            require(original["backend"] == BACKEND and original["status"] == "COMPLETE"
                    and original["role"] == role and original["verified_model_files"] == verified
                    and isinstance(original["run"],str) and original["run"], "wrong native role, revision or receipt")
            worker = original["worker"]
            require(worker["model_class"] == "Gemma4ForConditionalGeneration" and worker["packed_methods"]
                    and worker["global_sites"] == [6,12,18,24,30], "wrong original native worker")
            expected = panel(pilot, role)
            entries = rows_by_case(original, expected)
            require(len(entries) == (12 if role == "source" else 22), "incomplete native pilot")
            for row in entries.values():
                require(row["physical_uid"] not in uids, "same native request repeated across roles")
                uids.add(row["physical_uid"])
            self.roles[role] = (folder, expected, entries)
            self.workers[role] = worker
            runs.add(original["run"])
        require(len(runs) == 1, "two different original native campaigns")
        self.run = runs.pop()
        self.verified = verified

    def observe(self, _net, proc, prompt, _device, logical_uid):
        role = "source" if prompt.kind == "right" else "receiver"
        folder, expected, entries = self.roles[role]
        key = (prompt.kind, prompt.key)
        require(key not in self.used, "same original take requested twice during import")
        desc = entries[key]
        original = read_row(folder, desc, expected[key], BACKEND, 2816)
        row, fields = original["row"], original["actual"]
        require(row["target"] == prompt.target and row["rgb_sha256"] == prompt.rgb_sha256
                and original["rendered"] == prompt.rendered and original["lexical_ids"] == prompt.lexical,
                "returned physical member, image or rendered input differs from signed raw case")
        external = f"{self.run}-{role}-{prompt.kind}-{prompt.key}-{row['nonce']}"
        value = native_values(prompt, fields, cpu_prepare(proc,prompt), row["nonce"], row["emitted"],
                              external, logical_uid)
        trace = value[3]
        require(trace["uid"] == desc["physical_uid"], "original worker UID changed")
        trace["original"] = {"run":self.run, "role":role, "file":desc["file"],
                             "file_sha256":desc["sha256"],"physical_uid":trace["uid"],
                             "manifest_sha256":self.digests[role]}
        self.used.add(key)
        return value

    def sources(self, role, ident, events):
        _, _, entries = self.roles[role]
        if events is None:
            keys = [("anchor", ident)]
        elif role == "source":
            keys = [("right", event) for event in events]
        else:
            keys = [("donor", event) for event in events] + [("question", ident)]
        result = []
        for key in keys:
            r = entries[key]
            require(key in self.used, "source association was never consumed")
            result.append({"role":role,"kind":key[0],"key":key[1],"file":r["file"],"sha256":r["sha256"],
                           "uid":r["physical_uid"],"manifest_sha256":self.digests[role]})
        return result


def run(args):
    require(file_sha(args.train) == TRAIN and file_sha(args.pilot) == PILOT and file_sha(args.sender) == REAL_SENDER,
            "wrong pilot dataset, plan or common sender")
    if args.dev:
        require(file_sha(args.dev) == DEV, "wrong empty development split origin")
    plan = read(args.plan, args.plan_sha256)
    pilot = json.loads(args.pilot.read_bytes())
    check_plan(plan,pilot)
    archive = PilotArchive(args,pilot)
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from transformers import AutoProcessor
    torch.set_num_threads(1)
    # Both a verified seven-file processor and a complete pinned model directory can serve the processor.
    files = inputs_identity(args.processor, weights=(args.processor/"model.safetensors.index.json").is_file())
    require(all(archive.verified.get(k) == v for k,v in files.items()), "local processor and native checkpoint differ")
    proc = AutoProcessor.from_pretrained(str(args.processor),local_files_only=True,trust_remote_code=False)
    args.out.mkdir(parents=True, exist_ok=False)
    collector = {name:file_sha(Path(import_module(name).__file__)) for name in
                 (*COLLECTORS, "campaign_import_pilot", "native_alignment")}
    identity = {"backend":BACKEND, "scope":plan["scope"], "verified_model_files":archive.verified,
                "revision":REV, "source":"returned-pilot", "native_run":archive.run,
                "native_manifests":archive.digests,"original_workers":archive.workers}
    events = {p["pair"]:[m["event"] for m in p["members"]] for p in pilot["rows"]}
    entries, counts = [], {}
    parts = ["fit","calibration"] + (["dev"] if args.dev else [])
    try:
        for split in parts:
            receipts = {}
            for role in ("source","receiver"):
                dest = args.out/split/role
                dest.mkdir(parents=True)
                opts = SimpleNamespace(out=dest,run=archive.run,role=role,split=split,
                        data=args.dev if split == "dev" else args.train,sender=args.sender,
                        plan_sha256=args.plan_sha256,resume_cache=False,runtime_identity=identity)
                result = collect(opts,plan,None,proc,None,observe=archive.observe,collector=collector)
                for key, item in result["items"].items():
                    item["native_origins"] = archive.sources(role,key,events.get(key))
                receipt = dest/"complete.json"
                json_new(receipt, {**result,"status":"COMPLETE","new_native_prefills":0,
                                  "imported_native_rows":sum(len(v["native_origins"]) for v in result["items"].values())})
                signature = file_sha(receipt)
                entries.append((split+"/"+role,str(receipt),signature))
                receipts[role] = signature
            cache = Cache(args.out/split/"source",args.out/split/"receiver",receipts["source"],receipts["receiver"],
                          plan,args.plan_sha256,split)
            for pid in cache.pair_ids:
                cache.pair(pid)
            for aid in cache.anchor_ids:
                cache.anchor(aid)
            counts[split] = {"pairs":len(cache.pair_ids),"anchors":len(cache.anchor_ids),"receipts":receipts}
        require(Counter(kind for kind,_ in archive.used)=={"right":12,"donor":12,"question":6,"anchor":4},
                "original 34 prefills were not all individually verified")
        from bridge_campaign import bind
        bound = args.out/"bound"
        bound.mkdir()
        meta = bind(SimpleNamespace(entry=entries,out=bound,plan_sha256=args.plan_sha256),plan)
        json_new(bound/"complete.json",meta)
        report = {"status":"COMPLETE","mode":"import-pilot","run":archive.run,"plan_sha256":args.plan_sha256,
                  "registered_native_rows":34,"imported_native_rows":len(archive.used),"new_native_prefills":0,
                  "parts":counts,"native_manifests":archive.digests,"index":"bound/cache-index.json",
                  "index_sha256":meta["cache_index_sha256"],"bind_sha256":file_sha(bound/"complete.json")}
        json_new(args.out/"complete.json",report)
        return report
    except BaseException as exc:
        json_new(args.out/"failed.json",{"status":"INCOMPLETE","mode":"import-pilot","new_native_prefills":0,
                "read_rows":len(archive.used),"native_manifests":archive.digests,"error":repr(exc)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan","train","pilot","sender","processor","source","receiver","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--dev",type=Path,help="Bind the verified, empty development part as well")
    for name in ("plan","source","receiver"):
        parser.add_argument("--"+name+"-sha256",required=True)
    result = run(parser.parse_args())
    print(result["index"],result["index_sha256"],result["imported_native_rows"],"originals, 0 new forwards")
