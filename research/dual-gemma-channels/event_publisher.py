"""Register, capture, resume and hand off frozen Gemma right-event shards."""
import argparse
import asyncio
from contextlib import AsyncExitStack
from itertools import groupby
import json
from pathlib import Path
import subprocess
import sys
import zipfile

from campaign_plan import read
from event_publish_plan import (FULL_INDEX, FULL_PLAN, RETURNS, OriginalSource, artifact, atomic_json,
                               audit_inputs, event_order, file_sha, folder, make_book, read_book, require)
from event_publish_shard import collect_job, verify_shard


def reference(path):
    path = Path(path)
    return {"file": str(path.resolve()), "sha256": file_sha(path)}


def jobs_for(book, split, first, count):
    rows = [j for j in book["jobs"] if j["split"] == split]
    limit = len(rows) if count is None else first + count
    require(0 <= first < limit <= len(rows), "invalid shard range")
    return rows[first:limit]


def worker_jobs(book, worker, workers):
    """Assign disjoint contiguous shard ranges within each split, including the remainders."""
    largest = max((sum(1 for _ in group) for _, group in groupby(book["jobs"], key=lambda j: j["split"])), default=0)
    require(0 <= worker < workers <= largest, "invalid worker number or count for this shard layout")
    owned = []
    for _, group in groupby(book["jobs"], key=lambda job: job["split"]):
        rows = list(group)
        base, extra = divmod(len(rows), workers)
        first = worker * base + min(worker, extra)
        owned.extend(rows[first:first + base + int(worker < extra)])
    require(owned, "this worker owns no shard")
    return owned


async def acquire(a, config, book, plan, jobs=None):
    require(book["run"] != "dual-gemma-fit12-source24-a-261130-r01", "original source run is closed; use adopt12")
    from event_publish_native import source_session
    if jobs is None:
        jobs = jobs_for(book, a.split, a.first, a.count)
    entries = []
    a.root.mkdir(parents=True, exist_ok=True)
    async with AsyncExitStack() as stack:
        session = None

        async def get_session():
            nonlocal session
            if session is None:
                # The original collector only writes failed raw bytes here. Keep each load's failures separate.
                from tempfile import mkdtemp
                diagnostics = Path(mkdtemp(prefix="native-session-", dir=a.root))
                session = await stack.enter_async_context(
                    source_session(Path(config["model"]), book["run"], diagnostics, a.uuid))
            return session

        for split, group in groupby(jobs, key=lambda j: j["split"]):
            src = OriginalSource(config, plan, split)
            with zipfile.ZipFile(src.data) as z:
                for job in group:
                    sha = await collect_job(a.root, job, book, a.book[1], src, z, get_session)
                    entries.append({"split": job["split"], "number": job["number"], "sha256": sha})
    doc = {"format": RETURNS, "book_sha256": a.book[1], "run": book["run"], "pilot": False, "shards": entries}
    atomic_json(a.receipt, doc)
    return {"shards": len(jobs), "events": sum(len(j["pairs"])*2 for j in jobs),
            "source_engine_opened": session is not None, "owner_return": reference(a.receipt)}


def check_source(a, config, book, plan):
    """Read the assigned original source PTs and raw images before reserving a model worker."""
    from campaign_cache import read_image
    src = OriginalSource(config, plan, a.split)
    jobs = jobs_for(book, a.split, a.first, a.count)
    events, tokens = 0, 0
    with zipfile.ZipFile(src.data) as archive:
        for job in jobs:
            for key in job["pairs"]:
                pair, traces = src.pair(key)
                for i, old in enumerate(traces):
                    with read_image(archive, pair["members"][i]):
                        pass
                    require(0 < old["tokens"] <= 1024, "original tokens exceed native capture length")
                    tokens += old["tokens"]
                    events += 1
    return {"split": a.split, "book_sha256": a.book[1], "original_source_sha256": src.sha,
            "shards": len(jobs), "events": events, "source_positions": tokens,
            "hidden_bf16_bytes_at_these_lengths": tokens*2*2816*2, "new_model_requests": 0}


def adopt(a, config, book, plan):
    from sender_recapture_custody import open_events
    require(book["panel"] == "twelve" and len(book["jobs"]) == 1, "adopt requires the original whole twelve-pair panel")
    src = OriginalSource(config, plan, "fit")
    root, digest = Path(a.native[0]).parent, a.native[1]
    require(Path(a.native[0]).name == "complete.json", "supply the original native complete.json")
    common = None
    if a.common is not None:
        path, sha = Path(a.common[0]), a.common[1]
        require(path.name == "complete.json", "supply the common complete.json")
        meta, common, _ = open_events(path.parent, sha)
        require(meta["native_receipt_sha256"] == digest and meta["native_run"] == book["run"], "foreign common source")
    uids, tokens, _ = verify_shard(root, digest, book, book["jobs"][0], src, a.book[1], common=common, pilot=True)
    doc = {"format": RETURNS, "book_sha256": a.book[1], "run": book["run"], "pilot": True,
           "shards": [{"split": "fit", "number": 0, "sha256": digest}]}
    atomic_json(a.receipt, doc)
    return {"events": len(uids), "tokens": tokens, "hidden_bf16_bytes": tokens*2*2816*2,
            "common_matches": len(uids) if common is not None else None, "new_model_requests": 0,
            "owner_return": reference(a.receipt)}


def select_returns(book, book_sha, returns, purpose):
    wanted = {"dev"} if purpose == "eval" else {"fit", "calibration"}
    jobs = [j for j in book["jobs"] if j["split"] in wanted]
    require(jobs, "no signed jobs for this purpose and panel")
    all_keys = {(j["split"], j["number"]) for j in book["jobs"]}
    sources = {}
    for storage, path, sha in returns:
        cat = artifact(Path(path), sha)
        require(cat["format"] == RETURNS and cat["book_sha256"] == book_sha and cat["run"] == book["run"]
                and type(cat["pilot"]) is bool and cat["shards"], "wrong returned catalogue")
        if cat["pilot"]:
            require(book["panel"] == "twelve" and len(book["jobs"]) == len(cat["shards"]) == 1,
                    "pilot catalogue outside its own registration")
        for item in cat["shards"]:
            key = item["split"], item["number"]
            require(type(item["number"]) is int and key in all_keys and key not in sources,
                    "unknown or repeated returned shard")
            location = Path(storage) if cat["pilot"] else Path(storage) / folder(item)
            sources[key] = (location, item["sha256"], cat["pilot"])
    require(all((j["split"], j["number"]) in sources for j in jobs), "incomplete physical split coverage")
    return [(j, *sources[j["split"], j["number"]]) for j in jobs]


def checked_rights(path, digest, job, src, raw_digest, raw_rows, observed, run):
    import torch
    from pilot_worker import tensor_sha

    doc = artifact(path, digest)
    require(doc["format"] == "galatea.paired-sender.rights.v1" and doc["status"] == "COMPLETE" and doc["fixture"] is False
            and doc["index_sha256"] == FULL_INDEX and doc["import_sha256"] == raw_digest and doc["run"] == run
            and doc["split"] == job["split"], "wrong reduced rights source")
    expected = event_order(job, src.raw)
    require(set(doc["events"]) == {e for _, _, e in expected}, "wrong imported event set")
    for (key, i, event), native in zip(expected, raw_rows, strict=True):
        d = doc["events"][event]
        identity = observed[event]
        expected_fields = {"pair": key, "member": i, "uid": native["physical_uid"], "run": run,
                           "old_uid": identity["old_uid"], "source_sha256": native["sha256"]}
        payload = path.parent / ("event-" + event + ".pt")
        require(all(d[k] == v for k, v in expected_fields.items()) and d["new_layers"] == identity["layers"]
                and file_sha(payload) == d["sha256"], "foreign reduced physical row")
        body = torch.load(payload, map_location="cpu", weights_only=True)
        expected_fields.update(event=event, lexical_sha256=native["lexical_ids_sha256"],
                               expanded_sha256=native["expanded_ids_sha256"], png_sha256=native["png_sha256"],
                               rgb_sha256=native["rgb_sha256"])
        require(all(body[k] == v for k, v in expected_fields.items()), "reduced payload has different input identity")
        hidden = body["hidden"]
        require(hidden.dtype == torch.bfloat16 and tuple(hidden.shape) == (native["length"], 2, 2816)
                and [tensor_sha(hidden[:, j]) for j in (0, 1)] == body["layers"] == identity["layers"],
                "reduced layers differ from the observed native L24/L30 bytes")
    return [job["split"], str(path.resolve()), digest]


def consume(a, config, book, plan):
    selected = select_returns(book, a.book[1], a.returns, a.purpose)
    sources = {s: OriginalSource(config, plan, s) for s in dict.fromkeys(j["split"] for j, *_ in selected)}
    trainer = str(a.trainer.resolve(strict=True))
    train_config = str(a.train_config.resolve(strict=True))
    externals = {}
    for split, ordinal, path, sha in a.rights:
        key = split, int(ordinal)
        require(key not in externals, "duplicate supplied rights")
        externals[key] = (Path(path), sha)
    require(set(externals) <= {(j["split"], j["number"]) for j, *_ in selected}, "rights outside consumer split")
    jobs = []
    all_uids = set()
    tokens = 0
    # Check all raw rows and signed catalogues before a single training-side import.
    for job, root, digest, pilot in selected:
        src = sources[job["split"]]
        uids, length, observed = verify_shard(root, digest, book, job, src, a.book[1], pilot=pilot)
        require(all_uids.isdisjoint(uids), "physical UID reused across returned shards")
        all_uids.update(uids)
        tokens += length
        unit = a.out / job["split"] / f'{job["number"]:05d}'
        selection = unit / "pairs.json"
        atomic_json(selection, job["pairs"])
        target = unit / "rights"
        argv = [sys.executable, "-B", trainer, "import", "--config", train_config, "--run", book["run"],
                "--split", job["split"], "--selection", str(selection.resolve()), file_sha(selection),
                "--import-native", str((root/"complete.json").resolve()), "--import-sha256", digest,
                "--out", str(target.resolve())]
        jobs.append((job, root, digest, target, observed, argv))
    atomic_json(a.out/"imports.json", {"book_sha256": a.book[1], "purpose": a.purpose, "argv": [v[-1] for v in jobs]})
    mounted = []
    for job, root, digest, target, observed, argv in jobs:
        ref = externals.get((job["split"], job["number"]))
        if ref is None:
            path = target / "complete.json"
            if not path.exists() and a.run_imports:
                require(not target.exists(), "partial training-side import retained; choose a new output for offline import")
                subprocess.run(argv, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if not path.exists():
                continue
            ref = path, file_sha(path)
        rows = artifact(root/"complete.json", digest)["rows"]
        mounted.append(checked_rights(*ref, job, sources[job["split"]], digest, rows, observed, book["run"]))
    result = {"verified_events": len(all_uids), "tokens": tokens, "hidden_bf16_bytes": tokens * 2 * 2816 * 2,
              "verified_raw_shards": len(jobs),
              "ready_rights_shards": len(mounted), "imports": reference(a.out/"imports.json")}
    if len(mounted) == len(jobs):
        prepare_config = a.prepare_config.resolve(strict=True) if a.prepare_config is not None else Path(train_config)
        paths = json.loads(prepare_config.read_bytes())
        required = ["source_kit", "plan", "index", "o", "sender", "train"]
        if a.purpose == "eval":
            required.append("dev")
        if book["panel"] == "twelve":
            required.append("fit12")
        missing = [key for key in required if not paths.get(key) or not Path(paths[key]).exists()]
        result["prepare_path_inputs_missing_on_this_host"] = missing
        result["prepare_executed"] = False
        prepare = [sys.executable, "-B", trainer, "prepare", "--config", str(prepare_config), "--run", a.training_run,
                   "--purpose", a.purpose, "--panel", book["panel"]]
        for ref in mounted:
            prepare.extend(["--shard", *ref])
        prepare.extend(["--out", str((a.out/"prepared").resolve())])
        atomic_json(a.out/"prepare.argv.json", prepare)
        result["prepare"] = reference(a.out/"prepare.argv.json")
        if a.run_prepare:
            require(not missing, "missing training-side prepare inputs: " + ", ".join(missing))
            require(not (a.out/"prepared").exists(), "training-side prepare output already exists")
            subprocess.run(prepare, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            result["prepared"] = reference(a.out/"prepared"/"complete.json")
            result["prepare_executed"] = True
    else:
        require(not a.run_prepare, "incomplete training-side import coverage")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="action", required=True)
    for action in ("plan", "check-source", "capture", "batch", "adopt12", "handoff"):
        c = subs.add_parser(action)
        c.add_argument("--config", type=Path, required=True, help="JSON containing local asset paths")
        if action != "plan":
            c.add_argument("--book", nargs=2, required=True, metavar=("JSON", "EXTERNAL_SHA"))
        if action == "plan":
            c.add_argument("--panel", choices=("full", "twelve"), required=True)
            c.add_argument("--run", required=True)
            c.add_argument("--pairs-per-shard", type=int, default=48)
            c.add_argument("--out", type=Path, required=True)
        if action in ("capture", "batch", "adopt12"):
            c.add_argument("--receipt", type=Path, required=True)
        if action in ("capture", "batch"):
            c.add_argument("--root", type=Path, required=True)
            c.add_argument("--uuid", required=True, help="independently assigned physical GPU UUID")
        if action == "batch":
            c.add_argument("--workers", type=int, required=True)
            c.add_argument("--worker", type=int, required=True, help="zero-based worker number")
            c.add_argument("--show", action="store_true", help="display this worker's ranges without opening any device")
        if action in ("check-source", "capture"):
            c.add_argument("--split", choices=("fit", "calibration", "dev"), required=True)
            c.add_argument("--first", type=int, default=0, help="zero-based shard ordinal")
            c.add_argument("--count", type=int, help="number of shards")
        if action == "adopt12":
            c.add_argument("--native", nargs=2, required=True, metavar=("COMPLETE", "EXTERNAL_SHA"))
            c.add_argument("--common", nargs=2, metavar=("COMPLETE", "EXTERNAL_SHA"))
        if action == "handoff":
            c.add_argument("--returns", nargs=3, action="append", required=True, metavar=("MIRROR_ROOT", "CATALOGUE", "EXTERNAL_SHA"))
            c.add_argument("--purpose", choices=("train", "eval"), required=True)
            c.add_argument("--trainer", type=Path, required=True)
            c.add_argument("--train-config", type=Path, required=True)
            c.add_argument("--prepare-config", type=Path, help="separate training-side paths for prepare")
            c.add_argument("--training-run", required=True)
            c.add_argument("--rights", nargs=4, action="append", default=[], metavar=("SPLIT", "SHARD_NUMBER", "COMPLETE", "EXTERNAL_SHA"))
            c.add_argument("--run-imports", action="store_true")
            c.add_argument("--run-prepare", action="store_true")
            c.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    config = json.loads(a.config.read_bytes())
    if a.action == "plan":
        plan = read(Path(config["plan"]), FULL_PLAN)
        book = make_book(plan, a.panel, config.get("fit12"), a.run, a.pairs_per_shard)
        checked = audit_inputs(book, config)
        atomic_json(a.out, book)
        result = {"book": reference(a.out), "shards": len(book["jobs"]), "splits": checked}
    else:
        import torch
        torch.set_num_threads(1)
        book, plan = read_book(config, Path(a.book[0]), a.book[1])
        if a.action == "capture":
            result = asyncio.run(acquire(a, config, book, plan))
        elif a.action == "check-source":
            result = check_source(a, config, book, plan)
        elif a.action == "batch":
            jobs = worker_jobs(book, a.worker, a.workers)
            if a.show:
                ranges = {s: [j["number"] for j in group] for s, group in groupby(jobs, key=lambda j: j["split"])}
                result = {"worker": a.worker, "workers": a.workers, "shard_ranges_inclusive":
                          {s: [v[0], v[-1]] for s, v in ranges.items()},
                          "events": sum(2*len(j["pairs"]) for j in jobs), "model_requests": 0}
            else:
                result = asyncio.run(acquire(a, config, book, plan, jobs))
        elif a.action == "adopt12":
            result = adopt(a, config, book, plan)
        else:
            result = consume(a, config, book, plan)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
