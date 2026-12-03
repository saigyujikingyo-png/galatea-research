"""Two actual receiver updates, with a distinct right-side history on an open-bridge anchor."""
from contextlib import ExitStack
import json
from types import SimpleNamespace
from time import perf_counter

import torch
from torch.nn import functional as F

from channels import ReadOnlySlots, SoftPrefix
from paired_objective import paired_objective
from pilot_inputs import CHOICES, file_sha, require
from pilot_worker import cpu, same, tensor_sha
from sender_warmup import SharedSender, load_batch
from shared_receiver import CONDITIONS, TextView, fresh_parameters, run_member, save


def on_cpu(obj):
    if isinstance(obj,torch.Tensor):
        return cpu(obj)
    if isinstance(obj,dict):
        return {k:on_cpu(v) for k,v in obj.items()}
    if isinstance(obj,(tuple,list)):
        return type(obj)(on_cpu(v) for v in obj)
    return obj


def original(args, processor, device):
    from packed_pilot import native_blob
    backend, batch = load_batch(args)
    require(backend == ("tiny-random-hf-cpu" if args.cpu_fixture else "vllm-modelopt"),
            "incorrect capture backend")
    require(file_sha(args.sender) == args.sender_sha256, "wrong common sender checkpoint")
    state = torch.load(args.sender, map_location="cpu", weights_only=True)
    require(state["steps"] == 1 and state["capture_hashes"] == [args.source_sha256,args.receiver_sha256]
            and state["input_backend"] == backend, "unbound common sender")
    center = state["sender"]["center"]
    model = SharedSender(center, key_dim=state["sender"]["queries"].shape[1])
    model.load_state_dict(state["sender"])
    model.requires_grad_(False).eval()
    # Compute once in a fixed one-thread CPU math path shared between independent A and B commands.
    with torch.no_grad():
        slots = torch.stack([model(h) for h in batch[0][0]])
        unrelated = model(batch[1][0][0])[None]
    width = center.numel()
    require(slots.shape == (2,8,width) and unrelated.shape == (1,8,width) and
            width == (16 if args.cpu_fixture else 2816), "wrong event wire")
    plan = json.loads(args.pilot.read_bytes())
    pair = plan["rows"][0]
    other = plan["rows"][1]["members"][0]["event"]
    events = [m["event"] for m in pair["members"]]
    require(other not in events, "anchor must use a different registered history")
    manifest = json.loads((args.receiver/"complete.json").read_bytes())
    index = {(r["kind"],r["key"]):r for r in manifest["rows"]}

    def blind(kind,key):
        obj = native_blob(args.receiver,index[kind,key])
        ids = obj["actual"]["embed_ids"]
        text = obj["rendered"]
        marker = "<|turn>user\n"
        require(text.startswith("<bos>"+marker) and text.count(marker) == 1 and not obj["row"]["image_rows"],
                "expected one blind current turn")
        enc = processor.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        require(enc.input_ids == obj["lexical_ids"] == ids.tolist(), "wrong physical blind tokens")
        offsets = [i for i,(a,b) in enumerate(enc.offset_mapping) if a == text.index(marker) and b>a]
        require(len(offsets) == 1, "missing current-turn insertion point")
        return SimpleNamespace(ids=ids[None].to(device), boundary=offsets[0], row=obj["row"],
                               native_logits=obj["actual"]["native_logits"].to(device))

    question = blind("question",pair["pair"])
    anchor_id = plan["anchors"][0]["anchor"]
    anchor = blind("anchor",anchor_id)
    donors = [index["donor",e] for e in events]
    require(question.row["candidate_ids"] == list(CHOICES) and all(row["candidate_ids"] == list(CHOICES)
            and row["last_token"] == question.row["last_token"] for row in donors), "wrong candidate read position")
    return SimpleNamespace(pair=pair["pair"], events=events, unrelated=other, targets=[r["target"] for r in donors],
                           anchor_id=anchor_id, question=question, anchor=anchor, wires=slots.to(device),
                           unrelated_wire=unrelated.to(device), teacher=batch[0][2].to(device),
                           scale=state["layer_scale"].to(device), width=width)


def forward(arm, adapter, view, prompt, wire, condition):
    layers = {}
    def tap(number):
        def observe(module,_args,kwargs,out):
            row = out[0,-1].detach()
            layers[number] = {"last_position":int(kwargs["position_ids"][0,-1]),"last_output_sha256":tensor_sha(row)}
            if getattr(module,"enable_moe_block",False):
                layers[number]["expert_indices_sha256"] = tensor_sha(module.experts.last_routes)
        return observe
    with ExitStack() as hooks:
        for i,block in enumerate(view.model.layers,1):
            hooks.callback(block.register_forward_hook(tap(i),with_kwargs=True).remove)
        row, hidden, trace = run_member(arm,adapter,view,prompt.ids,wire,prompt.boundary,condition)
    require(set(layers) == set(range(1,31)) and all(d["last_position"] == trace["read_position"] for d in layers.values()),
            "incomplete decoder attribution")
    trace["decoder_layers"] = layers
    return row, hidden, trace


def pair_forward(arm,adapter,view,data,wire,condition):
    rows, hidden, records = [],[],[]
    for i in range(2):
        j = 1-i if condition == "swapped" else i
        r,h,record = forward(arm,adapter,view,data.question,wire[j:j+1],condition)
        rows.append(r)
        hidden.append(h)
        records.append(record)
    return torch.stack(rows), torch.stack(hidden), records


@torch.no_grad()
def panel(arm,adapter,view,data):
    result = {}
    for c in CONDITIONS:
        row, h, records = pair_forward(arm,adapter,view,data,data.wires,c)
        result[c] = on_cpu({"logits":row,"hidden":h,"physical":records})
    a,h,trace = forward(arm,adapter,view,data.anchor,data.unrelated_wire,"matched")
    result["unrelated_anchor"] = on_cpu({"logits":a[None],"hidden":h,"physical":trace})
    return result


def training_step(arm,adapter,view,data,masters,opt,anchor_teacher):
    opt.zero_grad(set_to_none=True)
    adapter.zero_grad(set_to_none=True)
    wires = data.wires.detach().requires_grad_(True)
    unrelated = data.unrelated_wire.detach().requires_grad_(True)
    rows, h, records = pair_forward(arm,adapter,view,data,wires,"matched")
    a,_,anchor_trace = forward(arm,adapter,view,data.anchor,unrelated,"matched")
    device = rows.device
    loss, parts = paired_objective(h[None,:,None],data.teacher[None,:,None],
                 torch.ones(1,1,device=device,dtype=torch.bool),data.scale,rows[None],
                 torch.tensor([CHOICES],device=device),torch.tensor([data.targets],device=device),
                 a[None],anchor_teacher,stage="behavior")
    vocab = parts["answer_ce"] + .25*parts["paired_margin_loss"]
    local = parts["difference"] + .10*parts["center"]
    gv = torch.autograd.grad(vocab,wires,retain_graph=True)[0]
    gl = torch.autograd.grad(local,wires,retain_graph=True)[0]
    ga = torch.autograd.grad(parts["anchor_kl"],unrelated,retain_graph=True)[0]
    loss.backward()
    grads = {n:p.grad for n,p in adapter.named_parameters()}
    for n,g in grads.items():
        require(g is not None and torch.isfinite(g).all().item(), "missing or nonfinite adapter gradient "+n)
        masters[n].grad = g.float().clone()
    require(all(v is not None and torch.isfinite(v).all().item() for v in (gv,gl,ga,wires.grad,unrelated.grad)),
            "nonfinite/missing component input gradient")
    norm = torch.nn.utils.clip_grad_norm_(masters.values(),1.0,error_if_nonfinite=True)
    opt.step()
    with torch.no_grad():
        for name,p in adapter.named_parameters():
            p.copy_(masters[name])
    return on_cpu({"matched_logits":rows,"matched_hidden":h,"physical":records,"loss":loss,"terms":parts,
              "vocabulary_wire_gradient":gv,"local_wire_gradient":gl,"total_wire_gradient":wires.grad,
              "anchor_logits":a[None],"anchor_teacher_logits":anchor_teacher,"anchor_physical":anchor_trace,
              "anchor_kl_wire_gradient":ga,"anchor_total_wire_gradient":unrelated.grad,
              "unclipped_adapter_gradients":grads,"gradient_norm_before_clip":norm})


def execute(args,receipt,network,processor,device):
    from packed_pilot import memory
    require(all(not p.requires_grad for p in network.parameters()),"base weights must be frozen")
    versions = [(p, p._version) for p in network.parameters()]
    if not args.cpu_fixture:
        for root in (args.source,args.receiver):
            doc = json.loads((root/"complete.json").read_bytes())
            require(doc["status"] == "COMPLETE" and doc["verified_model_files"] == receipt["verified_model_files"],
                    "original role did not complete on the loaded checkpoint")
    data = original(args,processor,device)
    view = TextView(network)
    torch.manual_seed(20261129)
    adapter = (SoftPrefix(data.width,data.width) if args.arm=="A" else ReadOnlySlots(view,source_width=data.width))
    adapter.to(device=device,dtype=torch.bfloat16)
    binding = {"arm":args.arm, "source_sha256":args.source_sha256, "receiver_sha256":args.receiver_sha256,
               "sender_sha256":args.sender_sha256, "events":data.events,"pair":data.pair,"targets":data.targets,
               "candidate_ids":list(CHOICES),"unrelated_anchor":data.anchor_id,"unrelated_event":data.unrelated,
               "wire_sha256":[tensor_sha(w) for w in data.wires],"anchor_wire_sha256":tensor_sha(data.unrelated_wire),
               "backend":receipt["backend"],"run":args.run}
    receipt.update(binding)
    receipt["trainable"] = {n:list(p.shape) for n,p in adapter.named_parameters()}
    receipt["parameters"] = sum(p.numel() for p in adapter.parameters())
    require(len(view.model.layers)==30 and (args.arm=="A" or
            [int(x)+1 for x in adapter.sites]==[6,12,18,24,30]),"wrong receiver depth")
    ledger = {}
    def store(name, obj):
        path = args.out/(name+".pt")
        save(path,on_cpu(obj))
        ledger[name] = {"file":path.name,"sha256":file_sha(path)}
        receipt["artifacts"] = ledger
    with torch.no_grad():
        off_anchor = forward(args.arm,adapter,view,data.anchor,data.unrelated_wire,"off")[0][None]
    # Anchor KL is measured on this frozen local decoder with the same input and no memory.
    # Native-versus-reference differences are separately available for this very anchor.
    store("inputs",{"wires":data.wires,"anchor_wire":data.unrelated_wire,"question_ids":data.question.ids,
                    "anchor_ids":data.anchor.ids,"question_boundary":data.question.boundary,"anchor_boundary":data.anchor.boundary,
                    "question_native_logits":data.question.native_logits,"anchor_native_logits":data.anchor.native_logits,
                    "anchor_closed_reference":off_anchor,"donor_hidden":data.teacher,"layer_scale":data.scale})
    if args.action == "fit":
        init = on_cpu(adapter.state_dict())
        store("initial",init)
        masters,opt = fresh_parameters(adapter)
        receipt["optimizer"] = {"type":"AdamW","lr":opt.param_groups[0]["lr"],"weight_decay":0.0,
                                "clip":1., "master_dtype":"float32","steps":0}
        with torch.no_grad():
            initial_off = forward(args.arm,adapter,view,data.question,data.wires[:1],"off")[0]
            initial_match = forward(args.arm,adapter,view,data.question,data.wires[:1],"matched")[0]
        store("initial-rows",{"off":initial_off,"matched":initial_match})
        for i in (1,2):
            receipt["stage"] = f"fit_step_{i}"
            start = perf_counter()
            step = training_step(args.arm,adapter,view,data,masters,opt,off_anchor)
            store(f"step-{i}",step)
            receipt["optimizer"]["steps"] = i
            receipt[f"memory_after_step_{i}"] = memory(device)
            receipt[f"step_{i}_seconds_including_save"] = perf_counter()-start
            print(args.arm,i,float(step["loss"]),flush=True)
        receipt["stage"] = "final_readouts"
        final = panel(args.arm,adapter,view,data)
        store("final",{"binding":binding,"adapter":adapter.state_dict(),"master":{k:p.detach() for k,p in masters.items()},
                       "optimizer":opt.state_dict(),"updates":2,"panel":final})
        receipt["changed_parameters"] = {k:int((init[k].reshape(-1).view(torch.int16)!=
              cpu(v).reshape(-1).view(torch.int16)).sum()) for k,v in adapter.state_dict().items()}
    else:
        require(file_sha(args.fit)==args.fit_sha256,"wrong fit file")
        fitted = torch.load(args.fit,map_location="cpu",weights_only=True)
        require(fitted["binding"]==binding and fitted["updates"]==2,"wrong fitted receiver")
        adapter.load_state_dict(fitted["adapter"])
        final = panel(args.arm,adapter,view,data)
        store("reopened",final)
        receipt["fit_sha256"] = args.fit_sha256
        receipt["exact_reopened"] = {c:{k:same(v, fitted["panel"][c][k]) for k,v in obj.items()
                   if isinstance(v,torch.Tensor)} for c,obj in final.items()}
    receipt["final_candidate_logits"] = {c:final[c]["logits"][:,list(CHOICES)].float().tolist() for c in CONDITIONS}
    receipt["frozen_parameters"] = len(versions)
    require(all(p.grad is None and not p.requires_grad and version==p._version for p,version in versions),
            "frozen base model was updated")
