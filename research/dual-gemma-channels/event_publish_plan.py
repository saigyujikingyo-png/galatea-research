"""The signed Stage 1 pair order and the source half of its original native cache."""
import json
import os
from pathlib import Path
import re
import uuid

from campaign_plan import DEV, TRAIN, canonical, raw_index, read
from pilot_inputs import file_sha, require
from sender_recapture_custody import DESIGN, FULL_INDEX, FULL_PLAN, artifact

SPLITS = ("fit", "calibration", "dev")
COUNTS = (5400, 72, 216)
BOOK = "galatea.gemma.event-capture.plan.v1"
RETURNS = "galatea.gemma.event-capture.returns.v1"


def atomic_json(path, obj):
    """Publish complete bytes. Output writers hold their shard lock or own this new path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    if path.exists():
        require(path.read_bytes() == data, "existing JSON differs: " + str(path))
        return
    tmp = path.with_name("." + path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with tmp.open("xb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        # An existing publication cannot be replaced by a second writer.
        try:
            os.link(tmp, path)
        except FileExistsError:
            require(path.read_bytes() == data, "concurrent publication differs: " + str(path))
        if os.name == "posix":
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        tmp.unlink(missing_ok=True)


def enrolled_pairs(plan, profile, registration):
    require([len(plan["splits"][s]["pairs"]) for s in SPLITS] == list(COUNTS)
            and plan["scope"] == "full_26b_research", "wrong full Stage 1 plan")
    if profile == "twelve":
        reg = artifact(Path(registration), DESIGN)
        keys = reg["pairs"]
        full = plan["splits"]["fit"]["pairs"]
        require(reg["split"] == "fit" and reg["plan_sha256"] == FULL_PLAN and reg["index_sha256"] == FULL_INDEX
                and len(keys) == len(set(keys)) == 12 and set(keys) <= set(full), "wrong registered twelve pairs")
        return {"fit": keys}
    require(profile == "full", "unknown panel")
    return {s: plan["splits"][s]["pairs"] for s in SPLITS}


def make_book(plan, profile, registration, run, size):
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,95}", run) and type(size) is int and size > 0,
            "invalid run or shard size")
    splits = enrolled_pairs(plan, profile, registration)
    keys = [k for group in splits.values() for k in group]
    require(len(set(keys)) == len(keys) and all(re.fullmatch(r"[0-9a-f]{24}", k) for k in keys),
            "invalid or overlapping registered pairs")
    jobs = []
    for split, pairs in splits.items():
        for start in range(0, len(pairs), size):
            jobs.append({"split": split, "number": start // size, "pairs": pairs[start:start + size]})
    return {"format": BOOK, "run": run, "panel": profile, "pairs_per_shard": size,
            "plan_sha256": FULL_PLAN, "index_sha256": FULL_INDEX,
            "registration_sha256": DESIGN if profile == "twelve" else None,
            "pair_count": len(keys), "event_count": 2 * len(keys), "jobs": jobs}


def read_book(config, path, digest):
    book = artifact(path, digest)
    plan = read(Path(config["plan"]), FULL_PLAN)
    expected = make_book(plan, book["panel"], config.get("fit12"), book["run"], book["pairs_per_shard"])
    require(book == expected, "dispatch differs from registered pair order or split")
    return book, plan


def folder(job):
    return Path(job["split"]) / f'{job["number"]:05d}' / "native-source"


def event_order(job, raw):
    order = []
    for key in job["pairs"]:
        pair = raw[key]
        members = pair["members"]
        require(pair["pair"] == key and len(members) == 2 and sorted(m["target"] for m in members) == [0, 1],
                "wrong registered physical pair")
        for i, member in enumerate(members):
            event = member["event"]
            require(re.fullmatch(r"[0-9a-f]{24}", event), "invalid event ID")
            order.append((key, i, event))
    require(len({v[2] for v in order}) == len(order), "duplicate physical event")
    return order


def audit_inputs(book, config):
    """Stream both the original PNG and decoded RGB through the original validation; emit identities only."""
    import zipfile
    from campaign_cache import read_image

    raw_sets = {}
    seen = set()
    results = {}
    for split in dict.fromkeys(j["split"] for j in book["jobs"]):
        name, digest = ("dev", DEV) if split == "dev" else ("train", TRAIN)
        path = Path(config[name])
        if name not in raw_sets:
            raw_sets[name] = raw_index(path, digest)[0]
        raw = raw_sets[name]
        identities = []
        with zipfile.ZipFile(path) as z:
            for job in (j for j in book["jobs"] if j["split"] == split):
                for pair, i, event in event_order(job, raw):
                    require(event not in seen, "event repeated across shards or splits")
                    seen.add(event)
                    with read_image(z, raw[pair]["members"][i]):
                        pass
                    identities.append([split, pair, i, event])
        results[split] = {"events": len(identities), "data_sha256": digest,
                          "ordered_physical_members_sha256": canonical(identities)}
    require(len(seen) == book["event_count"], "incomplete input panel")
    return results


class OriginalSource:
    """Read only the source return selected by the externally pinned original cache index."""
    def __init__(self, config, plan, split):
        index_path = Path(config["index"])
        index = artifact(index_path, FULL_INDEX)
        require(index["plan_sha256"] == FULL_PLAN, "wrong source index plan")
        self.split = split
        self.data_sha = DEV if split == "dev" else TRAIN
        self.data = Path(config["dev" if split == "dev" else "train"])
        self.raw = raw_index(self.data, self.data_sha)[0]
        entry = index["parts"][split]["source"]
        relocated = config.get("source_roots", {}).get(split)
        self.root = Path(relocated) if relocated else (index_path.parent / entry["receipt"]).parent
        self.sha = entry["sha256"]
        self.meta = artifact(self.root / "complete.json", self.sha)
        m = self.meta
        fields = ("plan_sha256", "split", "role", "run", "data_sha256", "sender_sha256",
                  "scope", "runtime_identity", "collector")
        require(m["status"] == "COMPLETE" and m["plan_sha256"] == FULL_PLAN and m["split"] == split
                and m["role"] == "source" and m["scope"] == plan["scope"] and m["data_sha256"] == self.data_sha
                and m["sender_sha256"] == plan["sender_sha256"] and m["runtime_identity"]["backend"] == "vllm-modelopt"
                and m["binding"] == canonical({k: m[k] for k in fields})
                and set(m["items"]) == set(plan["splits"][split]["pairs"]), "different original source capture")

    def pair(self, key):
        import torch
        desc = self.meta["items"][key]
        path = self.root / (key + ".pt")
        require(desc["file"] == path.name and desc["binding"] == self.meta["binding"]
                and file_sha(path) == desc["sha256"], "changed original source pair")
        old = torch.load(path, map_location="cpu", weights_only=True)
        raw = self.raw[key]
        require(old["binding"] == self.meta["binding"] and old["pair"] == key == raw["pair"]
                and old["events"] == [m["event"] for m in raw["members"]]
                and old["targets"] == [m["target"] for m in raw["members"]]
                and old["kind"] == raw["kind"] and old["family"] == raw["family"]
                and len(old["source_trace"]) == len(raw["members"]) == 2, "crossed original pair or members")
        from campaign_native_cache import check_trace
        for i, trace in enumerate(old["source_trace"]):
            member = raw["members"][i]
            check_trace(trace, self.meta, "right", member["event"], key, member["event"], member["target"])
            require(trace["png_sha256"] == member["png_sha256"] and trace["rgb_sha256"] == member["pixel_sha256"],
                    "original applied image does not belong to this member")
        return raw, old["source_trace"]
