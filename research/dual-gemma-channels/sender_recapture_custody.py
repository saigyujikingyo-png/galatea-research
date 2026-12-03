"""Authenticate a new native take against the original selected fit receipts and publish event-only inputs."""
import hashlib
import json
import re

import torch

from campaign_cache import Cache, json_new
from campaign_plan import REAL_SENDER, TRAIN, raw_index, read
from native_alignment import read_row, rows_by_case, tensor_metrics
from pilot_inputs import ASSETS, REV, SHARDS, file_sha, require
from pilot_worker import tensor_sha
from sender_distill import FULL_INDEX, FULL_PLAN
from sender_module import EventSender, RightEvent

PARAMS = "ee80254f13672af6e3a5e71f8c29666f8d3e6b20f27dea1a3ae01e435b3e1424"
RENDER = "93f934a7112eeb5233333880e5435bbaf8463669349b007e146455760a47b5f2"
DESIGN = "5209aad9663b4836241ea04c545260d05d203289825809cb210dfda9ae647beb"
SOURCE = "3ea5698f14233923fa8381af639e0f1bf3ecc532d5af7768f8db306903f76e12"
RECEIVER = "e58f20ac0e5c2cc6d12c929d997082b6c57490d73bf016a944a960e7a9b91a12"
INDEX_FILE = "ac5e677ed9f8d9b689170bbae0c88ce163e284d02b09100e14afddaa9ec4a15c"
COMMON = "galatea.sender-recapture.common.v1"


def artifact(path, digest):
    require(file_sha(path) == digest, "wrong source bytes: " + path.name)
    return json.loads(path.read_bytes())


def sha_text(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def originals(args):
    plan = read(args.plan, FULL_PLAN)
    design = artifact(args.intake / "registration.json", DESIGN)
    require((design["plan_sha256"], design["index_sha256"]) == (FULL_PLAN, FULL_INDEX)
            and design["split"] == "fit", "different registered fit")
    raw, _ = raw_index(args.train, TRAIN)
    cache = Cache(args.materials/"source", args.materials/"receiver", SOURCE, RECEIVER, plan, FULL_PLAN, "fit")
    return design, raw, cache


def capture(root, digest, run, events):
    manifest = artifact(root/"complete.json",digest)
    require(manifest["inputs_sha256"] == TRAIN and manifest["revision"] == REV and
            manifest["capture_parameters_sha256"] == PARAMS and manifest["actual_event_requests"] == len(events) == 24
            and manifest["weight_updates"] == 0 and manifest["stage"] == "returned",
            "different source-only take or panel")
    records = manifest["input_records"]
    require(len(records) == len(events) and all((a["pair"],a["member"],a["event"],a["kind"],a["original_uid"],
            a["original_tokens"],a["rendered_tokens"],a["png_sha256"],a["pixel_sha256"]) ==
            (e["pair"],e["member"],e["event"],"right",e["old"]["physical_uid"],e["old"]["tokens"],
             e["old"]["tokens"],e["input"]["png_sha256"],e["input"]["pixel_sha256"])
            for a,e in zip(records,events,strict=True)), "different source prompt registration or order")
    require(manifest["status"] == "COMPLETE" and manifest["backend"] == "vllm-modelopt"
            and manifest["run"] == run and run and manifest["role"] == "source", "wrong new native capture")
    require(manifest["verified_model_files"] == ASSETS | SHARDS | {"model.safetensors.index.json": INDEX_FILE},
            "different checkpoint or processor")
    worker = manifest["worker"]
    require(worker["model_class"] == "Gemma4ForConditionalGeneration" and worker["packed_methods"]
            and worker["global_sites"] == [6,12,18,24,30], "different native worker")
    rows = rows_by_case(manifest, {("right", e["event"]) for e in events})
    for a in records:
        row = rows["right",a["event"]]
        require((row["lexical_ids_sha256"],row["expanded_ids_sha256"]) ==
                (a["lexical_ids_sha256"],a["expanded_ids_sha256"]), "different processor IDs in source receipt")
    return rows,manifest


def event_record(e, render, raw_member, old, old_wire, new, raw_sha, run, base, width):
    event, pair, member = e["event"], e["pair"], e["member"]
    row, fields, spec, registered = new["row"], new["actual"], e["input"], e["old"]
    uid = row["physical_uid"]
    external = f"{run}-source-right-{event}-{row['nonce']}"
    require(bool(re.fullmatch(r"[0-9a-f]{32}",row["nonce"])) and fields["external_uid"] == external
            and (uid == external or bool(re.fullmatch(re.escape(external)+r"-[0-9a-f]{8}",uid)))
            and fields["batch"]["uid"] == uid and uid != old["uid"] == registered["physical_uid"],
            "second take needs a distinct, registered physical identity")
    require((row["kind"],row["pair"],row["key"],row["event"],row["target"]) ==
            ("right",pair,event,event,raw_member["target"]) and old["pair"] == pair and old["event"] == event
            and registered["wire_member"] == member == render["physical_member"]
            and render["pair"] == pair and render["event"] == event == raw_member["event"], "wrong event or physical member")
    checks = {
        "history": sha_text(raw_member["history"]) == spec["history_utf8_sha256"],
        "rendered": sha_text(new["rendered"]) == render["rendered_sha256"],
        "lexical_ids": old["lexical_sha256"] == row["lexical_ids_sha256"] == render["lexical_sha256"],
        "expanded_ids": old["expanded_ids_sha256"] == row["expanded_ids_sha256"] == render["expanded_ids_sha256"],
        "positions": row["length"] == registered["tokens"] == render["actual_processor_tokens"] == old["tokens"]
                     and old["last_position"] == row["last_position"] and old["last_token"] == row["last_token"],
        "image_rows": row["image_rows"] == old["image_rows"] and bool(old["image_rows"]),
        "png": old["png_sha256"] == spec["png_sha256"] == row["png_sha256"] == raw_member["png_sha256"],
        "rgb": old["rgb_sha256"] == spec["pixel_sha256"] == row["rgb_sha256"] == raw_member["pixel_sha256"],
        "applied_pixels": fields["pixels"] == old["applied_pixels"],
        "patch_positions": tensor_sha(fields["patch_positions"]) == old["patch_positions_sha256"],
    }
    require(all(checks.values()), "different source inputs: " + str([k for k,v in checks.items() if not v]))
    hidden = torch.stack([fields["layer_24"], fields["layer_30"]], dim=1).contiguous()
    require(hidden.dtype == torch.bfloat16 and list(hidden.shape) == [old["tokens"],2,width]
            and torch.isfinite(hidden).all().item(), "invalid native source hidden")
    h = {}
    for i, layer in enumerate(("24","30")):
        hs = tensor_sha(hidden[:,i])
        require(old["hidden_sha256"][layer] == registered["hidden_sha256"][layer]
                and list(hidden[:,i].shape) == registered["hidden_rows"][layer] == old["hidden_rows"][layer],
                "previous hidden commitments differ")
        h[layer] = {"old_sha256":old["hidden_sha256"][layer], "new_sha256":hs,
                    "matches":hs == old["hidden_sha256"][layer], "shape":list(hidden[:,i].shape)}
    state = RightEvent(event,pair,run,uid,raw_sha,REV,hidden)
    with torch.no_grad():
        new_wire, _ = base.encode(state)
    require(new_wire.dtype == old_wire.dtype == torch.bfloat16 and list(new_wire.shape) == [8,width]
            and old["sender_wire_sha256"] == tensor_sha(old_wire), "wrong frozen eight-slot commitment")
    metrics = tensor_metrics(old_wire,new_wire)
    wire = {"old_sha256":tensor_sha(old_wire), "new_sha256":tensor_sha(new_wire), "matches":metrics["byte_equal"],
            "each_slot_matches":[tensor_sha(a) == tensor_sha(b) for a,b in zip(old_wire,new_wire,strict=True)],
            "shape":list(new_wire.shape), "max_abs":metrics["max_abs"], "relative_l2":metrics["relative_l2"]}
    def commitment(a,b):
        return {"old_sha256":a,"new_sha256":b,"matches":a==b}
    return state,new_wire,{"pair":pair,"member":member,"old_uid":old["uid"],"new_uid":uid,
            "tokens":old["tokens"],"raw_file":e["case_file"],"raw_sha256":raw_sha,
            "old_source_pair_sha256":registered["source_pair_sha256"],"input_checks":checks,
            "input_sha256":{"history":spec["history_utf8_sha256"],"rendered":render["rendered_sha256"],
                "lexical":render["lexical_sha256"],"physical_ids":row["expanded_ids_sha256"],
                "png":row["png_sha256"],"rgb":row["rgb_sha256"],"applied_pixels":fields["pixels"]["sha256"],
                "patch_positions":old["patch_positions_sha256"]},
            "embedding":commitment(old["embeddings_sha256"],fields["embeddings_sha256"]),
            "projected_image":commitment(old["projected_image_sha256"],tensor_sha(fields["encoded_image"])),
            "layers":h,"wire":wire}


def prepare(args):
    design, raw, cache = originals(args)
    params = artifact(args.intake/"capture-parameters.json", PARAMS)
    render = artifact(args.intake/"parameters-cpu-render.json", RENDER)
    require(params["registration_sha256"] == DESIGN and render["parameter_sha256"] == PARAMS,
            "different source or processor registration")
    listed = params["events"]
    require([(e["pair"],e["member"]) for e in listed] == [(p,i) for p in design["pairs"] for i in range(2)]
            and len({e["event"] for e in listed}) == 24, "incomplete or reordered registration")
    old_run = cache.parts["source"][1]["run"]
    require(args.native_run != old_run, "expected distinct second run")
    native,manifest = capture(args.native,args.native_sha256,args.native_run,listed)
    rendered = {e["event"]:e for e in render["rows"]}
    require(len(rendered) == len(render["rows"]) == 24 and rendered.keys() == {e["event"] for e in listed},
            "incomplete processor registration")
    base = EventSender.from_original(args.sender,REAL_SENDER)
    rows = {p:cache.pair(p) for p in design["pairs"]}
    events = {}
    for e in listed:
        event,pair,i = e["event"],e["pair"],e["member"]
        r = rendered[event]
        desc = native["right",event]
        old = rows[pair]
        require(desc["file"] == e["case_file"] and cache.parts["source"][1]["items"][pair]["sha256"] ==
                e["old"]["source_pair_sha256"] and old["events"][i] == event, "wrong old or new source row")
        identity = (pair,event,r["lexical_sha256"],e["input"]["png_sha256"])
        body = read_row(args.native,desc,identity,"vllm-modelopt",2816)
        state, wire, rec = event_record(e,r,raw[pair]["members"][i],old["source_trace"][i],old["wires"][i],
                                        body,desc["sha256"],args.native_run,base,2816)
        path = args.out/("event-" + event + ".pt")
        with path.open("xb") as f:
            torch.save({"hidden":state.hidden,"frozen_wire":wire},f)
        events[event] = dict(rec,reduced_file=path.name,reduced_sha256=file_sha(path))
    old_uids,new_uids = ({e[k] for e in events.values()} for k in ("old_uid","new_uid"))
    require(len(old_uids) == len(new_uids) == len(events) and old_uids.isdisjoint(new_uids),"cross-event UID reuse")
    receipt = {"format":COMMON,"status":"CAPTURE_VERIFIED","registration_sha256":DESIGN,
               "plan_sha256":FULL_PLAN,"index_sha256":FULL_INDEX,"sender_sha256":REAL_SENDER,
               "old_source_receipt_sha256":SOURCE,"old_receiver_receipt_sha256":RECEIVER,"old_run":old_run,
               "native_run":args.native_run,"native_receipt_sha256":args.native_sha256,"event_count":len(events),
               "tokens":sum(e["tokens"] for e in events.values()),"events":events,"parameter_sha256":PARAMS,
               "render_sha256":RENDER,"teacher_rms_source":"original_fit_frozen_wires",
               "old_unpooled_layers":"signed hashes and shapes","new_encoder_revision":REV,
               "capture_device":manifest["device"],"engine_version":manifest["engine_version"],
               "native_calls_in_this_process":0}
    json_new(args.out/"complete.json",receipt)
    return receipt


def open_events(root,expected_sha):
    common = artifact(root/"complete.json",expected_sha)
    require(common["format"] == COMMON and common["status"] == "CAPTURE_VERIFIED" and
            (common["registration_sha256"],common["plan_sha256"],common["index_sha256"],
             common["old_source_receipt_sha256"],common["old_receiver_receipt_sha256"],
             common["sender_sha256"],common["parameter_sha256"],common["render_sha256"]) ==
            (DESIGN,FULL_PLAN,FULL_INDEX,SOURCE,RECEIVER,REAL_SENDER,PARAMS,RENDER) and
            common["old_run"] != common["native_run"] and common["new_encoder_revision"] == REV,
            "unrecognized two-run custody")
    states,wires = {},{}
    all_old = {rec["old_uid"] for rec in common["events"].values()}
    all_new = {rec["new_uid"] for rec in common["events"].values()}
    require(len(all_old) == len(all_new) == len(common["events"]) == common["event_count"] == 24
            and all_old.isdisjoint(all_new), "wrong capture population or overlapping physical UIDs")
    for event, rec in common["events"].items():
        require(re.fullmatch(r"[0-9a-f]{24}",event) and rec["reduced_file"] == "event-"+event+".pt"
                and rec["raw_file"] == "right-"+event+".pt" and rec["member"] in (0,1)
                and all(rec["input_checks"].values()), "wrong event-only record")
        path = root/rec["reduced_file"]
        require(file_sha(path) == rec["reduced_sha256"],"altered event-only tensors")
        tensors = torch.load(path,map_location="cpu",weights_only=True)
        require(set(tensors) == {"hidden","frozen_wire"}, "unexpected event payload")
        x,w = tensors["hidden"],tensors["frozen_wire"]
        require(x.dtype == w.dtype == torch.bfloat16 and list(x.shape) == [rec["tokens"],2,2816]
                and list(w.shape) == [8,2816] and torch.isfinite(x).all().item() and torch.isfinite(w).all().item()
                and tensor_sha(w) == rec["wire"]["new_sha256"] and all(tensor_sha(x[:,j]) ==
                    rec["layers"][k]["new_sha256"] for j,k in enumerate(("24","30"))), "wrong event or layer bytes")
        states[event] = RightEvent(event,rec["pair"],common["native_run"],rec["new_uid"],rec["raw_sha256"],REV,x)
        wires[event] = w
    return common,states,wires
