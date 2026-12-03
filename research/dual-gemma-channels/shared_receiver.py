"""One registered training pair through the trained common sender and two tiny official Gemma receivers."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from transformers import AutoTokenizer

from channels import Event, ReadOnlySlots, SoftPrefix
from paired_objective import paired_objective
from pilot_hf_check import small_model
from pilot_inputs import CHOICES
from pilot_worker import same, tensor_sha
from sender_warmup import SharedSender, check, frozen_statistics, load_batch, sha


SOURCE = "3d4599bca224908ab3117f127e565243919f06be80ead68e85561c95c049b45b"
RECEIVER = "7d589581a77aeee9ad3d4593b2fffd2b586144f23c5b61e692ca5e1ed6463a78"
SENDER = "ccf6ee24a79431d166b083779a3f20b7c2933aaf3e97debd86ad343fb5b29ca5"
CONDITIONS = ("off", "matched", "swapped", "zero")


def copied(module):
    return {name:t.detach().clone() for name,t in module.state_dict().items()}


def save(path, value):
    with path.open("xb") as f:
        torch.save(value, f)


def write(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def material(args):
    source = args.capture/"source"
    receiver = args.capture/"receiver"
    backend,batch = load_batch(SimpleNamespace(source=source, receiver=receiver, source_sha256=SOURCE,
                               receiver_sha256=RECEIVER, train=args.train, pilot=args.pilot, cpu_fixture=True))
    check(backend=="tiny-random-hf-cpu" and sha(args.sender)==SENDER, "wrong CPU fixture or trained sender")
    state = torch.load(args.sender, weights_only=True, map_location="cpu")
    check(state["steps"]==1 and state["capture_hashes"]==[SOURCE,RECEIVER] and state["input_backend"]==backend,
          "sender update provenance")
    center,scale = frozen_statistics(batch)
    sender = SharedSender(center)
    sender.load_state_dict(state["sender"])
    sender.eval().requires_grad_(False)
    check(same(center, sender.center) and same(scale,state["layer_scale"]), "different train statistics")
    # Scope of the sender ends at the original event. No question or teacher is an argument.
    with torch.no_grad():
        slots = torch.stack([sender(h) for h in batch[0][0]])
    plan = json.loads(args.pilot.read_bytes())["rows"][0]
    key = plan["pair"]
    manifest = json.loads((receiver/"complete.json").read_bytes())
    index = {(r["kind"],r["key"]):r for r in manifest["rows"]}
    def observed(kind,ident):
        row=index[kind,ident]
        f=receiver/row["file"]
        check(sha(f)==row["sha256"],"capture file changed")
        return torch.load(f,weights_only=True)
    question=observed("question",key)
    anchors=[observed("anchor",r["key"]) for r in manifest["rows"] if r["kind"]=="anchor"]
    donors=[observed("donor",m["event"]) for m in plan["members"]]
    check(len(anchors)==4 and slots.shape==(2,8,16) and slots.dtype==torch.bfloat16,"unexpected panel or wire")
    check(question["row"]["candidate_ids"]==list(CHOICES) and
          all(d["row"]["candidate_ids"]==list(CHOICES) and d["row"]["last_token"]==question["row"]["last_token"]
              for d in donors),"last contextual candidate or prefix token")
    # Locate the opening marker of the single current user turn in the final registered rendering.
    tok=AutoTokenizer.from_pretrained(str(args.assets),local_files_only=True,trust_remote_code=False)
    text=question["rendered"]
    check(text.startswith("<bos><|turn>user\n") and text.count("<|turn>user\n")==1,"current turn boundary")
    encoded=tok(text,return_offsets_mapping=True,add_special_tokens=False)
    check(encoded["input_ids"]==question["lexical_ids"] and question["lexical_ids"]==question["actual"]["embed_ids"].tolist(),
          "physical blind question IDs")
    marker=text.index("<|turn>user\n")
    starts=[i for i,(a,b) in enumerate(encoded["offset_mapping"]) if a==marker and b>a]
    check(len(starts)==1,"cannot locate opening user marker")
    return SimpleNamespace(slots=slots,boundary=starts[0],question=question,anchor=anchors[0],donors=donors,
                           teachers=batch[0][2],scale=scale,key=key,events=[m["event"] for m in plan["members"]],
                           targets=[d["row"]["target"] for d in donors])


class TextView:
    """Keep the official multimodal model's head and score transform even on bare text."""
    def __init__(self, network):
        self.network=network
        self.model=network.model.language_model
        self.config=network.config.text_config

    def get_input_embeddings(self):
        return self.network.get_input_embeddings()

    def __call__(self, *, input_ids=None, inputs_embeds=None, position_ids=None, attention_mask=None,
                 logits_to_keep=1, use_cache=False):
        ref = input_ids if input_ids is not None else inputs_embeds[...,0]
        b,n = ref.shape
        check(b==1 and not use_cache,"this fixture uses an exclusive cold prefill")
        if attention_mask is None:
            attention_mask=torch.ones((1,n),dtype=torch.long,device=ref.device)
        row = int(logits_to_keep[-1]) if isinstance(logits_to_keep,torch.Tensor) else n-1
        seen = {}
        def tap(depth):
            def observe(_module,_args,kwargs,out):
                pos=kwargs["position_ids"][0]
                check(torch.equal(pos,torch.arange(n,device=pos.device)),"unexpected native text coordinates")
                seen[depth]=out[0,row]
            return observe
        with ExitStack() as hooks:
            for depth in (24,30):
                hooks.callback(self.model.layers[depth-1].register_forward_hook(tap(depth),with_kwargs=True).remove)
            out=self.network(input_ids=input_ids,inputs_embeds=inputs_embeds,position_ids=position_ids,
                             attention_mask=attention_mask.long(),mm_token_type_ids=torch.zeros_like(ref,dtype=torch.long),
                             use_cache=False,logits_to_keep=logits_to_keep)
        self.hidden=torch.stack([seen[d] for d in (24,30)])
        self.position=row
        return out


def create_view():
    torch.set_num_threads(1)
    torch.manual_seed(20261129)
    return TextView(small_model())


def make_arm(arm, view):
    torch.manual_seed(20261129)
    if arm=="A":
        return SoftPrefix(16,16).to(torch.bfloat16)
    return ReadOnlySlots(view,source_width=16).to(torch.bfloat16)


def run_member(arm, adapter, view, ids, wire, boundary, condition):
    if condition=="off":
        event=None
    else:
        valid=torch.ones((1,8),dtype=torch.bool,device=ids.device)
        features=wire if condition!="zero" else torch.zeros_like(wire)
        raw={int(k):features for k in adapter.sites} if arm=="B" else {}
        event=Event(features,raw,torch.arange(8,device=ids.device).reshape(1,-1),valid)
    n=ids.shape[-1]
    consumed=[]
    def before(_module,args):
        consumed.append(tensor_sha(args[0]))
    with ExitStack() as hooks:
        modules=[adapter.project] if arm=="A" else [s.map for s in adapter.sites.values()]
        for module in modules:
            hooks.callback(module.register_forward_pre_hook(before).remove)
        if arm=="A":
            logits,positions=adapter(view,ids,boundary,event,last_only=True)
        else:
            permit=(torch.arange(n,device=ids.device)>=boundary).reshape(1,n)
            logits=adapter(view,ids,event,query_allowed=permit)
            positions=torch.arange(n,device=ids.device)
    expected=[] if event is None else [tensor_sha(event.hidden)]*len(modules)
    check(consumed==expected and int(positions[-1])==view.position,"adapter input or LM-head row differs")
    return logits[0,-1],view.hidden,{"read_by_projections":consumed,"text_positions":positions,"read_position":view.position}


def run_pair(arm, adapter, view, data, condition, wires):
    ids=data.question["actual"]["embed_ids"].reshape(1,-1)
    rows,hidden,traces=[],[],[]
    for i in range(2):
        j=1-i if condition=="swapped" else i
        row,h,trace=run_member(arm,adapter,view,ids,wires[j:j+1],data.boundary,condition)
        rows.append(row); hidden.append(h); traces.append(trace)
    return torch.stack(rows),torch.stack(hidden),traces


@torch.no_grad()
def measure(arm,adapter,view,data):
    table={}
    for condition in CONDITIONS:
        r,h,trace=run_pair(arm,adapter,view,data,condition,data.slots)
        table[condition]={"logits":r,"hidden":h,"trace":trace}
    observed=data.question["actual"]
    for row in table["off"]["logits"]:
        check(same(row,observed["native_logits"][0]),"off differs from the original 262144-way question")
    teacher_off=torch.stack([observed[f"layer_{d}"][0] for d in (24,30)])
    check(all(same(h,teacher_off) for h in table["off"]["hidden"]),"off differs from original layer boundary")
    for name in ("logits","hidden"):
        check(same(table["matched"][name],table["swapped"][name].flip(0)),"member swap does not follow the wire")
    return table


def fresh_parameters(adapter):
    masters={name:nn.Parameter(p.detach().float().clone()) for name,p in adapter.named_parameters()}
    opt=torch.optim.AdamW(masters.values(),lr=0.03,weight_decay=0.0)
    return masters,opt


def train_step(arm,adapter,view,data,anchor_logits,masters,opt):
    adapter.zero_grad(set_to_none=True)
    opt.zero_grad(set_to_none=True)
    wire=data.slots.clone().requires_grad_()
    r,h,trace=run_pair(arm,adapter,view,data,"matched",wire)
    loss,terms=paired_objective(h[None,:,None],data.teachers[None,:,None],torch.ones((1,1),dtype=torch.bool),
              data.scale,r[None],torch.tensor([CHOICES]),torch.tensor([data.targets]),
              anchor_logits,data.anchor["actual"]["native_logits"],stage="behavior")
    vocabulary_loss = terms["answer_ce"] + 0.25 * terms["paired_margin_loss"]
    local_loss = terms["difference"] + 0.10 * terms["center"] + 0.10 * terms["anchor_kl"]
    vocabulary_grad = torch.autograd.grad(vocabulary_loss,wire,retain_graph=True)[0].detach().clone()
    local_grad = torch.autograd.grad(local_loss,wire,retain_graph=True)[0].detach().clone()
    check(torch.isfinite(vocabulary_grad).all().item() and torch.isfinite(local_grad).all().item(),
          "nonfinite component gradient")
    loss.backward()
    check(wire.grad is not None and torch.isfinite(wire.grad).all().item(),"missing or nonfinite wire gradient")
    actual_grads={n:p.grad.detach().clone() for n,p in adapter.named_parameters()}
    for n,g in actual_grads.items():
        check(torch.isfinite(g).all().item(),"nonfinite receiver gradient")
        masters[n].grad=g.float().clone()
    norm=float(torch.nn.utils.clip_grad_norm_(masters.values(),1.0,error_if_nonfinite=True))
    before=copied(adapter)
    master_before={k:p.detach().clone() for k,p in masters.items()}
    opt.step()
    with torch.no_grad():
        for n,p in adapter.named_parameters():
            p.copy_(masters[n])
    after=copied(adapter)
    check(any(not same(after[k].reshape(-1),v.reshape(-1)) for k,v in before.items()),"no BF16 receiver update")
    return {"loss":float(loss.detach()),"terms":{k:float(v.detach()) for k,v in terms.items()},"logits":r.detach(),
            "hidden":h.detach(),"trace":trace,"wire_gradient":wire.grad.clone(),
            "vocabulary_wire_gradient":vocabulary_grad,"local_wire_gradient":local_grad,"gradients":actual_grads,
            "gradient_norm_before_clip":norm,"before":before,"after":after,"master_before":master_before,
            "master_after":{k:p.detach().clone() for k,p in masters.items()}}


def candidate_table(table):
    return {name:piece["logits"][:,list(CHOICES)].float().tolist() for name,piece in table.items()}


def fit(args,data):
    view=create_view()
    with torch.no_grad():
        anch=view(input_ids=data.anchor["actual"]["embed_ids"].reshape(1,-1)).logits[0]
        check(same(anch,data.anchor["actual"]["native_logits"]),"unconditioned anchor differs")
    result={}
    for arm in ("A","B"):
        adapter=make_arm(arm,view)
        masters,opt=fresh_parameters(adapter)
        initial=measure(arm,adapter,view,data)
        if arm=="B":
            check(same(initial["matched"]["logits"],initial["off"]["logits"]),"zero gate must preserve original row")
        steps=[train_step(arm,adapter,view,data,anch,masters,opt)]
        if arm=="B":
            check(steps[0]["wire_gradient"].count_nonzero()==0 and steps[0]["vocabulary_wire_gradient"].count_nonzero()==0 and
                  all(g.count_nonzero()==0 for n,g in steps[0]["gradients"].items() if n.endswith("map.weight")),
                  "zero gate leaked mapping or payload gradients")
            check(any(g.count_nonzero()>0 for n,g in steps[0]["gradients"].items() if n.endswith("gate")),
                  "no first-step gate signal")
            steps.append(train_step(arm,adapter,view,data,anch,masters,opt))
            check(any(g.count_nonzero()>0 for n,g in steps[-1]["gradients"].items() if n.endswith("map.weight")),
                  "missing open-gate mapping gradient")
        check(all(g.count_nonzero()>0 for g in steps[-1]["wire_gradient"]),"an event has zero input gradient")
        check(all(g.count_nonzero()>0 for g in steps[-1]["vocabulary_wire_gradient"]),"no vocabulary-to-wire gradient")
        final=measure(arm,adapter,view,data)
        params=sum(p.numel() for p in adapter.parameters())
        state={"arm":arm,"adapter":copied(adapter),"optimizer":opt.state_dict(),"steps":steps,
               "initial":initial,"final":final,"sender_sha256":SENDER,"trained_pair":data.key,
               "wires":data.slots,"event_ids":data.events}
        path=args.out/f"arm-{arm}.pt"
        save(path,state)
        result[arm]={"parameters":params,"updates":len(steps),"checkpoint_sha256":sha(path),
                     "wire_gradient_nonzero":[[int(g.count_nonzero()) for g in s["wire_gradient"]] for s in steps],
                     "vocabulary_wire_gradient_norm":[[float(g.float().norm()) for g in s["vocabulary_wire_gradient"]] for s in steps],
                     "local_wire_gradient_norm":[[float(g.float().norm()) for g in s["local_wire_gradient"]] for s in steps],
                     "loss":[s["loss"] for s in steps],"final_candidate_logits":candidate_table(final),
                     "changed_matched_vs_swapped_words":int((final["matched"]["logits"][0].view(torch.int16)!=
                                                              final["swapped"]["logits"][0].view(torch.int16)).sum())}
    return result


def reopen(args,data):
    report=json.loads((args.fit/"result.json").read_bytes())
    check(report["pair"]==data.key and report["sender_sha256"]==SENDER,"wrong fit")
    result={}
    for arm in ("A","B"):
        path=args.fit/f"arm-{arm}.pt"
        check(sha(path)==report["arms"][arm]["checkpoint_sha256"],"different receiver version")
        old=torch.load(path,weights_only=True,map_location="cpu")
        check(old["event_ids"]==data.events and same(old["wires"],data.slots),"different recreated sender payload")
        view=create_view()
        adapter=make_arm(arm,view)
        adapter.load_state_dict(old["adapter"])
        final=measure(arm,adapter,view,data)
        for condition in CONDITIONS:
            for name in ("logits","hidden"):
                check(same(final[condition][name],old["final"][condition][name]),f"changed cold {arm}/{condition}/{name}")
        save(args.out/f"cold-{arm}.pt",final)
        result[arm]={"exact_vocabulary_rows":8,"exact_hidden_rows_per_site":8,
                     "sha256":sha(args.out/f"cold-{arm}.pt")}
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("fit","reopen"))
    for name in ("assets","train","pilot","capture","sender","out"):
        ap.add_argument("--"+name,type=Path,required=True)
    ap.add_argument("--fit",type=Path)
    args=ap.parse_args()
    check(args.action=="fit" or args.fit is not None,"reopen needs the fit result")
    args.out.mkdir(parents=True,exist_ok=False)
    try:
        torch.set_num_threads(2)
        data=material(args)
        result=(fit if args.action=="fit" else reopen)(args,data)
        write(args.out/"result.json",{"action":args.action,"pair":data.key,"events":data.events,
              "targets":data.targets,"candidate_ids":CHOICES,"source_manifest":SOURCE,"receiver_manifest":RECEIVER,
              "sender_sha256":SENDER,"wire_sha256":[tensor_sha(x) for x in data.slots],"wire_shape":[8,16],
              "turn_boundary":data.boundary,"language_tokens":data.question["row"]["length"],
              "arms":result,"backend":"tiny-random-hf-cpu","target_gpu_forwards":0})
    except BaseException as exc:
        write(args.out/"failed.json",{"action":args.action,"error":repr(exc)})
        raise


if __name__=="__main__":
    main()
