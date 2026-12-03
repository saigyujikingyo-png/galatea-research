"""Freeze the public fit-12 order, physical members, presentations and ordinary anchors before use."""
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

from fixed_o300_records import KIT_SHA, REGISTRATIONS, require, sha, verified
from receiver_order_data import stem_order, utf8_sha

FIT12 = "5209aad9663b4836241ea04c545260d05d203289825809cb210dfda9ae647beb"
LEXICAL = "c3d826f10e5e45c02b3745e3959883ce6b8be21fdb859e79b19c3bca47503f62"
PROSPECTIVE = "ff9fb8bce041c41534633dd06e83763827bd96025ff27380cafb5d009e05c53f"
TRAIN = "948668c09c4cf91d3b14fbf76ea20a81f61b1e09e4788526a61ae2833948c59f"
CHECKPOINT = "7c62284724362a2482f07f81ce903d0cd6cfc52939035c0249ffbc3b414e04b3"
RUN_ID = "o300-fit12-teacher-cross-01"
PHYSICAL_ASSIGNMENT = {
    "host_sha256": "3188f573bb3c222a7bed1e7763629a02e58ecbc4f561a9f6b9519b0b4d9cc4fa",
    "gpu_uuid_sha256": "cb4da630878ae4bd25f497f70a7db07ef39e1149be83f3fbcac9106a38460077",
    "job_path_sha256": "e137ab6cfd4922d59585bb3f9a7485b410bd6815fc701769921c1d3bf7cebb91",
}
KINDS = ("detail", "environment", "preference", "revision", "spatial", "tracking")
MODES = ("original", "reversed", "mean", "stem")
TEACHERS = ("original", "reversed", "stem")
COUNTS = {"pairs": 12, "matched_members": 24, "native_teacher_calls": 72,
          "factorial_reads": 192, "mean_reads": 96, "stem_reads": 96,
          "receiver_pair_reads": 384, "ordinary_anchors": 8, "anchor_reads": 16}
PROGRAM = ("cross_panel.py", "cross_lexical.py", "teacher_cross.py", "cross_native.py", "cross_anchors.py", "cross_score.py",
           "fixed_o300.py", "fixed_o300_records.py", "receiver_order.py", "receiver_order_data.py",
           "receiver_order_score.py", "TEACHER-CROSS.md")


def source_hashes():
    return {name: sha(Path(__file__).with_name(name)) for name in PROGRAM}


def question(row, mode):
    require(mode in TEACHERS, "unknown native teacher layout")
    if mode == "stem":
        return row["left"]
    a, b = row["options"] if mode == "original" else row["options"][::-1]
    return f"{row['left']}\nA. {a}\nB. {b}\n请只答 A 或 B。"


def donor_text(row, member, mode):
    return member["history"] + "\n" + question(row, mode)


def panel_entries(plan, design, prospective, raw, anchors, images):
    from PIL import Image
    keys = design["pairs"]
    require(design["split"] == "fit" and design["plan_sha256"] == REGISTRATIONS["physical"]["plan"]
            and design["index_sha256"] == REGISTRATIONS["physical"]["index"]
            and plan["scope"] == "full_26b_research" and prospective["fit_selection_sha256"] == FIT12
            and prospective["plan_sha256"] == design["plan_sha256"] and [c["pair"] for c in prospective["cases"]] == keys
            and len(keys) == len(set(keys)) == 12 and set(keys) <= set(plan["splits"]["fit"]["pairs"]),
            "different fit registration, ordering or split")
    events = set()
    result = []
    for key, past in zip(keys, prospective["cases"], strict=True):
        row = raw[key]
        require(past["kind"] == row["kind"] and past["family"] == row["family"], "changed public task family")
        options, members = row["options"], row["members"]
        require(re.fullmatch("[0-9a-f]{24}", key) and len(options) == 2 and options[0] != options[1]
                and all(isinstance(opt, str) and opt and "\n" not in opt for opt in options)
                and stem_order(row["left"], options) == "none" and len(members) == 2
                and sorted(m["target"] for m in members) == [0, 1], "changed fit-12 question or truth")
        enrolled = []
        for i, m in enumerate(members):
            event = m["event"]
            blob = images.read(m["image_file"])
            require(re.fullmatch("[0-9a-f]{24}", event) and event not in events and
                    hashlib.sha256(blob).hexdigest() == m["png_sha256"], "duplicate event or different public PNG")
            with Image.open(io.BytesIO(blob)) as image:
                require(image.format == "PNG" and hashlib.sha256(image.convert("RGB").tobytes()).hexdigest() == m["pixel_sha256"],
                        "different registered public RGB pixels")
            events.add(event)
            enrolled.append({"member": i, "event": event, "history_sha256": utf8_sha(m["history"]),
                             "png_sha256": m["png_sha256"], "rgb_sha256": m["pixel_sha256"],
                             "history_mentions_both_options": all(opt in m["history"] for opt in options),
                             "original_target": m["target"], "gold_text_sha256": utf8_sha(options[m["target"]]),
                             "teacher_body_sha256": {t: utf8_sha(donor_text(row, m, t)) for t in TEACHERS}})
        historical = [{"event": m["event"], "png_sha256": m["png_sha256"], "pixel_sha256": m["rgb_sha256"],
                       "history_utf8_sha256": m["history_sha256"], "original_answer_index": m["original_target"]} for m in enrolled]
        require(historical == past["events"], "public members differ from prospective registration")
        for mode, mapping, prior in zip(("original", "reversed"), ([0, 1], [1, 0]), past["question_orders"], strict=True):
            body = question(row, mode)
            require(prior["display_to_original_index"] == mapping and prior["question_before_chat_template"] == body
                    and prior["question_text_sha256"] == utf8_sha(body)
                    and prior["target_by_physical_member"] == [mapping.index(m["target"]) for m in members],
                    "changed display, contextual answer or gold text")
        result.append({"pair": key, "kind": row["kind"], "family": row["family"], "members": enrolled,
                       "stem_sha256": utf8_sha(row["left"]), "option_sha256": [utf8_sha(opt) for opt in options]})
    require(Counter(r["kind"] for r in result) == {k: 2 for k in KINDS}, "wrong six-class registration")
    anchor_ids = [aid for batch in plan["batches"][:2] for aid in batch["anchors"]]
    require(len(anchor_ids) == len(set(anchor_ids)) == 8 and set(anchor_ids) <= set(plan["splits"]["fit"]["anchors"]),
            "changed registered ordinary anchor panel")
    ordinary = [{"anchor": aid, "prompt_sha256": utf8_sha(anchors[aid]["prompt"]),
                 "foreign_pair": keys[i], "member": 0, "foreign_event": result[i]["members"][0]["event"]}
                for i, aid in enumerate(anchor_ids)]
    return result, ordinary


def register(args):
    require(args.run == RUN_ID, "different issued run name")
    reg = REGISTRATIONS["physical"]
    plan = verified(args.plan, reg["plan"])
    design = verified(args.registration, FIT12)
    prospective = verified(args.prospective, PROSPECTIVE)
    require(sha(args.train) == TRAIN, "wrong public TRAIN ZIP")
    with zipfile.ZipFile(args.train) as archive:
        raw = {row["pair"]: row for row in json.loads(archive.read("pairs.json"))}
        anchors = {row["anchor"]: row for row in json.loads(archive.read("anchors.json"))}
        pairs, ordinary = panel_entries(plan, design, prospective, raw, anchors, archive)
    lexical = verified(args.lexical, LEXICAL)
    require(lexical["fit12_sha256"] == FIT12 and set(lexical["pairs"]) == set(design["pairs"]),
            "different official token panel")
    for row in pairs:
        row["tokens"] = lexical["pairs"][row["pair"]]
    return {"format": "galatea.o300.teacher-cross.input.v1", "run": args.run, "split": "fit",
            "plan_sha256": reg["plan"], "index_sha256": reg["index"], "train_sha256": TRAIN,
            "fit12_sha256": FIT12, "prospective_sha256": PROSPECTIVE, "lexical_sha256": LEXICAL,
            "kit_manifest_sha256": KIT_SHA, "checkpoint_sha256": CHECKPOINT, "program_sha256": source_hashes(),
            "pairs": pairs, "anchors": ordinary, "counts": COUNTS, "physical_assignment": PHYSICAL_ASSIGNMENT,
            "mean": "same member, FP32 arithmetic mean of the two RMS-matched BF16 eight-slot tensors, one BF16 cast",
            "anchor": "one unrelated original event wire, same ordinary tokens off/open, KL(off||open)"}
