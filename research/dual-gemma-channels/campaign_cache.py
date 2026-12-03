"""Collect the frozen sender and teacher once per registered case, on independent role workers."""
import io
import json
from importlib import import_module
import zipfile
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image

from campaign_model import current_boundary
from campaign_plan import DEV, TRAIN, canonical, raw_index
from pilot_capture import cpu_prepare
from pilot_inputs import CHOICES, Prompt, file_sha, ids_sha, require, sha
from pilot_worker import tensor_sha
from sender_warmup import SharedSender


def read_sender(path, plan):
    require(file_sha(path) == plan["sender_sha256"], "wrong trained common sender")
    art = torch.load(path,map_location="cpu",weights_only=True)
    require(art["steps"] == 1, "wrong sender training step")
    weights = art["sender"]
    m = SharedSender(weights["center"],key_dim=weights["queries"].shape[1])
    m.load_state_dict(weights)
    return m.eval().requires_grad_(False), art["layer_scale"]


def json_new(path, obj):
    with path.open("x",encoding="utf-8") as f:
        json.dump(obj,f,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":"))


def render(tokenizer, kind, text, ident, member=None, image=None, pair=None):
    parts = ([{"type":"image"}] if image is not None else []) + [{"type":"text","text":text}]
    rendered = tokenizer.apply_chat_template([{"role":"user","content":parts}], tokenize=False,
                                             enable_thinking=False, add_generation_prompt=kind != "right")
    lexical = tokenizer(rendered,add_special_tokens=False).input_ids
    return Prompt(ident,kind,pair,member["event"] if member else None,member["target"] if member else None,
                  rendered,lexical,image,member["png_sha256"] if member else None,member["pixel_sha256"] if member else None)


def observed(net, proc, prompt, device, uid):
    from pilot_hf_check import run_step
    batch = cpu_prepare(proc,prompt)
    fields = run_step(net,batch,prompt.kind,uid,record_layers=False)
    ids = fields["embed_ids"]
    require(torch.equal(ids,batch.input_ids[0].cpu()) and torch.equal(fields["position_ids"],torch.arange(len(ids)))
            and fields["batch"]["uid"] == uid, "wrong observed physical tokens/positions")
    require(torch.equal(fields["positions_24"],fields["position_ids"]) and torch.equal(fields["positions_30"],fields["position_ids"]),
            "wrong hidden read positions")
    if prompt.image is not None:
        px = fields["pixels"]
        actual = batch.pixel_values.reshape(-1,batch.pixel_values.shape[-1]).to(getattr(torch,px["dtype"].split(".")[-1]))
        require(px["sha256"] == tensor_sha(actual) and torch.equal(batch.image_position_ids.reshape(-1,2),
                fields["patch_positions"]), "wrong applied image")
    logits = fields["native_logits"]
    h = torch.stack([fields["layer_24"],fields["layer_30"]], dim=1)
    require(logits.shape == (1,262144) and torch.isfinite(h).all().item() and torch.isfinite(logits).all().item(),
            "bad frozen teacher/source")
    trace = {"uid":uid,"kind":prompt.kind,"event":prompt.event,"tokens":len(ids),"expanded_ids_sha256":ids_sha(ids.tolist()),
             "last_position":int(fields["position_ids"][-1]),"lexical_sha256":ids_sha(prompt.lexical),
             "rgb_sha256":prompt.rgb_sha256,"applied_pixels":fields.get("pixels"),"logits_sha256":tensor_sha(logits)}
    return ids[None],h,logits,trace


def read_image(z, member):
    blob = z.read(member["image_file"])
    require(sha(blob) == member["png_sha256"], "wrong registered PNG")
    image = Image.open(io.BytesIO(blob)).convert("RGB")
    require(sha(image.tobytes()) == member["pixel_sha256"], "wrong registered RGB")
    return image


def collect_pair(args, row, z, net, proc, device, sender, binding, *, observe=observed):
    pid, members = row["pair"],row["members"]
    events = [m["event"] for m in members]
    targets = [m["target"] for m in members]
    require(len(set(events)) == 2 and sorted(targets)==[0,1], "invalid physical members")
    base = {"binding":binding,"pair":pid,"kind":row["kind"],"family":row["family"],"events":events,"targets":targets}
    traces,values,scores,full = [],[],[],[]
    question = f"{row['left']}\nA. {row['options'][0]}\nB. {row['options'][1]}\n请只答 A 或 B。"
    kind = "right" if args.role == "source" else "donor"
    for member in members:
        # Right-side rendering consumes only the event and image. The question and choices belong to the donor.
        history = member["history"] if kind=="right" else member["history"]+"\n"+question
        e = member["event"]
        p = render(proc.tokenizer,kind,history,e,member,read_image(z,member),pid)
        _,h,logits,trace = observe(net,proc,p,device,f"{args.run}/{args.split}/{kind}/{e}")
        traces.append(trace)
        if kind=="right":
            values.append(sender(h))
            if trace.get("backend") == "vllm-modelopt":
                trace["sender_wire_sha256"] = tensor_sha(values[-1])
        else:
            values.append(h[0])
            scores.append(logits[0,list(CHOICES)].clone())
            if args.split!="fit":
                full.append(logits[0].clone())
    if kind=="right":
        return base | {"wires":torch.stack(values),"source_trace":traces}
    p = render(proc.tokenizer,"question",question,pid,pair=pid)
    ids,_,bare,qtrace = observe(net,proc,p,device,f"{args.run}/{args.split}/question/{pid}")
    return base | {"ids":ids.long(),"boundary":current_boundary(proc.tokenizer,p.rendered,ids[0].tolist()),
                   "teacher_h":torch.stack(values),"donor_scores":torch.stack(scores),"donor_logits":full,
                   "question_scores":bare[0,list(CHOICES)].clone(),"donor_trace":traces,"question_trace":qtrace}


def collect(args, plan, net, proc, device, *, observe=observed, collector=None):
    data_sha = DEV if args.split=="dev" else TRAIN
    pairs, anchors = raw_index(args.data,data_sha)
    selected = plan["splits"][args.split]
    sender,_ = read_sender(args.sender,plan)
    if collector is None:
        names = ("campaign_cache","campaign_model","pilot_capture","pilot_inputs","pilot_hf_check",
                 "pilot_worker","sender_warmup","packed_gemma","transformers.models.gemma4.modeling_gemma4")
        collector = {n:file_sha(Path(import_module(n).__file__)) for n in names}
    binding = {"plan_sha256":args.plan_sha256,"split":args.split,"role":args.role,"run":args.run,
               "data_sha256":data_sha,"sender_sha256":plan["sender_sha256"],"scope":plan["scope"],
               "runtime_identity":args.runtime_identity,"collector":collector}
    label = canonical(binding)
    stamp = args.out/"binding.json"
    if stamp.exists():
        require(args.resume_cache and json.loads(stamp.read_bytes())==binding,"different or unapproved cache continuation")
    else:
        json_new(stamp,binding)
    work = [(k,False) for k in selected["pairs"]]
    if args.role=="receiver":
        work.extend((k,True) for k in selected["anchors"])
    results = {}
    started = perf_counter()
    with torch.no_grad(), zipfile.ZipFile(args.data) as z:
        for ident, is_anchor in work:
            name = ident+".pt"
            output = args.out/name
            active, done = args.out/(ident+".active"), args.out/(ident+".done.json")
            if done.exists():
                old = json.loads(done.read_bytes())
                require(args.resume_cache and old["binding"]==label and old["file"]==name and file_sha(output)==old["sha256"],
                        "existing record is not a committed row of this run")
                results[ident]=old
                continue
            require(not active.exists() and not output.exists(), f"unsettled capture {ident}; do not repeat automatically")
            json_new(active,{"id":ident,"binding":label})
            if is_anchor:
                p = render(proc.tokenizer,"anchor",anchors[ident]["prompt"],ident)
                ids,_,logits,trace = observe(net,proc,p,device,f"{args.run}/{args.split}/anchor/{ident}")
                obj = {"binding":label,"anchor":ident,"ids":ids.long(),"boundary":current_boundary(proc.tokenizer,p.rendered,ids[0].tolist()),
                       "logits":logits,"anchor_trace":trace}
            else:
                obj = collect_pair(args,pairs[ident],z,net,proc,device,sender,label,observe=observe)
            with output.open("xb") as f:
                torch.save(obj,f)
            record = {"binding":label,"file":name,"sha256":file_sha(output)}
            json_new(done,record)
            active.unlink()
            results[ident]=record
    return binding | {"binding":label,"items":results,"work_units":len(work),"wall_seconds":perf_counter()-started}


def donor_panel(cache):
    """Read both members from the actual receiver vocabulary before any bridged dev output is evaluated."""
    entries = {}
    for pid in cache.pair_ids:
        case = cache._load("receiver",pid)
        require(case["pair"]==pid and len(case["donor_logits"])==2 and sorted(case["targets"])==[0,1],
                "incomplete physical donor")
        choices=[]
        digests=[]
        for i,row in enumerate(case["donor_logits"]):
            trace=case["donor_trace"][i]
            digest=tensor_sha(row[None])
            require(row.shape==(262144,) and torch.isfinite(row).all().item() and
                    torch.equal(row[list(CHOICES)],case["donor_scores"][i]) and
                    trace["event"]==case["events"][i] and trace["logits_sha256"]==digest,"wrong physical donor row")
            a,b=row[list(CHOICES)].tolist()
            choices.append(0 if a>b else 1 if b>a else None)
            digests.append(digest)
        entries[pid]={"events":case["events"],"targets":case["targets"],"donor":choices,"logits_sha256":digests}
    return entries


class Cache:
    def __init__(self, source, receiver, source_sha, receiver_sha, plan, plan_sha, split):
        self.source_sha256, self.receiver_sha256 = source_sha,receiver_sha
        self.manifest_sha256 = canonical([source_sha,receiver_sha,plan_sha,split])
        self.pair_ids = plan["splits"][split]["pairs"]
        self.anchor_ids = plan["splits"][split]["anchors"]
        self.parts = {}
        runs = set()
        for role,root,digest in (("source",source,source_sha),("receiver",receiver,receiver_sha)):
            root = Path(root)
            path = root/"complete.json"
            require(file_sha(path)==digest, "wrong cache receipt")
            m = json.loads(path.read_bytes())
            require(m["status"]=="COMPLETE" and m["plan_sha256"]==plan_sha and m["split"]==split and m["role"]==role
                    and m["scope"]==plan["scope"] and m["sender_sha256"]==plan["sender_sha256"],"wrong cache execution")
            wanted = set(self.pair_ids) | (set(self.anchor_ids) if role=="receiver" else set())
            require(set(m["items"])==wanted,"incomplete cache")
            binding = {k:m[k] for k in ("plan_sha256","split","role","run","data_sha256","sender_sha256","scope","runtime_identity","collector")}
            require(canonical(binding)==m["binding"] and m["data_sha256"]==(DEV if split=="dev" else TRAIN),"wrong cache binding")
            if plan.get("receiver_math"):
                require(m["runtime_identity"].get("backend") == "vllm-modelopt", "native cache required by this plan")
            self.parts[role] = (root,m)
            runs.add(m["run"])
        require(len(runs)==1 and self.parts["source"][1]["runtime_identity"]==self.parts["receiver"][1]["runtime_identity"]
                and self.parts["source"][1]["collector"]==self.parts["receiver"][1]["collector"],
                "source and receiver caches came from different campaigns or executable sources")

    def _load(self, role, ident):
        root, meta = self.parts[role]
        rec = meta["items"][ident]
        require(rec["binding"]==meta["binding"] and rec["file"]==ident+".pt" and file_sha(root/rec["file"])==rec["sha256"],
                "cache row differs from receipt")
        value = torch.load(root/rec["file"],map_location="cpu",weights_only=True)
        require(value["binding"]==meta["binding"],"different stored execution")
        return value

    def pair(self, pid):
        a,b = self._load("source",pid),self._load("receiver",pid)
        require(a["pair"]==pid and all(a[k]==b[k] for k in ("pair","events","targets","kind","family")),
                "source and receiver refer to different members")
        if self.parts["receiver"][1]["runtime_identity"].get("backend") == "vllm-modelopt":
            from campaign_native_cache import check_pair
            check_pair(a, b, self.parts["receiver"][1])
        return b | {"wires":a["wires"],"source_trace":a["source_trace"]}

    def anchor(self, aid):
        result = self._load("receiver",aid)
        require(result["anchor"]==aid,"wrong anchor")
        if self.parts["receiver"][1]["runtime_identity"].get("backend") == "vllm-modelopt":
            from campaign_native_cache import check_text
            check_text(result["anchor_trace"], self.parts["receiver"][1], "anchor", aid, result["ids"])
            require(tensor_sha(result["logits"]) == result["anchor_trace"]["logits_sha256"], "wrong native anchor logits")
        return result
