"""Integration primitives for a physically captured L24/L30 source and the original O300 reader."""
import argparse
from contextlib import contextmanager
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import platform
from uuid import uuid4

import torch


O300 = "7c62284724362a2482f07f81ce903d0cd6cfc52939035c0249ffbc3b414e04b3"
TRAIN_CODE = "544c9ebbf4c23bc9a4ef0e073ea508fcece601a8ee2c9d4c52d50438248ac7ec"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def signed_json(raw, expected):
    require(digest(raw) == expected, "different signed record")
    return json.loads(raw)


def canonical(doc):
    return digest(json.dumps(doc, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",",":")).encode())


def tensor_hash(t):
    return digest(t.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())


PLAN_SHA="51c6faefc2e17b25ff2c08409f5505df117069400793e2b761f00101aaa9eccb"
INDEX_SHA="64b77580425febdc79f478a17c11e172857a92f4e53511b79682c741248e4298"
PAIRED_RUN_SHA="48d32d452833e86fb86d32316fed6fd7e16d26e906149651ccb60e8fc34a4930"


def frozen_loss(research):
    import ast
    path=research/"dual-gemma-paired-sender"/"paired_run.py"
    data=path.read_bytes().replace(b"\r\n",b"\n")
    # sha belongs to the immutable 246482f0 checkout; read the actual original objective.
    require(digest(data)==PAIRED_RUN_SHA,"different original paired training objective source")
    body=ast.parse(data).body
    found=[node.value for node in body if isinstance(node,ast.Assign) and any(
        isinstance(target,ast.Name) and target.id=="LOSS" for target in node.targets)]
    require(len(found)==1,"ambiguous declared objective")
    return ast.literal_eval(found[0])


def valid_witness(witness):
    def tensor(record,shape,types):
        return (isinstance(record,dict) and record.get("shape")==shape and record.get("dtype") in types and
                isinstance(record.get("sha256"),str) and len(record["sha256"])==64 and
                all(c in "0123456789abcdef" for c in record["sha256"]))
    if not isinstance(witness,dict):
        return False
    if (witness.get("candidate_ids") != [236776,236799] or not witness.get("pair") or
            len(witness.get("events",[]))!=2 or len(set(witness["events"]))!=2 or
            not tensor(witness.get("wires"),[2,8,2816],{"torch.bfloat16"})):
        return False
    types={"torch.bfloat16","torch.float32"}
    for name in ("off","matched","swapped","zero","unrelated"):
        row=witness.get(name)
        n=1 if name=="unrelated" else 2
        if not isinstance(row,dict) or not tensor(row.get("logits"),[262144] if n==1 else [2,262144],types):
            return False
        if not tensor(row.get("hidden"),[2,2816] if n==1 else [2,2,2816],types):
            return False
        physical=[row.get("physical")] if n==1 else row.get("physical")
        if not isinstance(physical,list) or len(physical)!=n or any(
                not isinstance(x,dict) or x.get("condition")!=name or x.get("stock")!=(name=="off") or
                x.get("sites")!=([] if name=="off" else [6,12,18,24,30]) for x in physical):
            return False
    return True


def scheduled_lineage(weights,training,prepared,expected_loss):
    from statistics import median

    binding=weights["binding"]
    steps=training["last_step"]
    require(training["condition"] in ("task","task_dense") and binding["loss"]==prepared["loss"]==expected_loss and
            training["prepared_sha256"]==binding["prepared_sha256"] and prepared["run"]==training["run"] and
            prepared["fixture"] is False and prepared["format"]=="galatea.paired-sender.prepared.v1" and
            prepared["status"]=="PREPARED" and prepared["purpose"]=="train" and prepared["panel"]=="full" and
            prepared["source_id"]==TRAIN_CODE and prepared["o_sha256"]==O300 and
            prepared["plan_sha256"]==PLAN_SHA and prepared["index_sha256"]==INDEX_SHA and
            set(prepared["splits"])=={"fit","calibration"} and
            prepared["splits"]["fit"]["count"]==10800 and prepared["splits"]["calibration"]["count"]==144 and
            isinstance(steps,int) and 0<=training["start_after"]<steps<=prepared["max_steps"] and
            training["checkpoint"]==f"step-{steps:06d}.pt" and
            ((training["start_after"]==0 and training["parent_sha256"] is None) or
             (training["start_after"]>0 and isinstance(training["parent_sha256"],str) and len(training["parent_sha256"])==64)) and
            set(weights["looks"])=={str(s) for s in prepared["look_steps"] if s<=steps} and
            training["actual_updates"]==steps-training["start_after"] and
            set(weights["step_receipts"])=={str(i) for i in range(1,steps+1)} and
            set(weights["calibration_rows"])==set(weights["looks"]), "original source, schedule or observation lineage")
    for key,cal in weights["calibration_rows"].items():
        look=weights["looks"][key]
        panel=cal["rows"]
        require(all(cal[k]==v for k,v in look.items() if k not in ("sha256","split")) and
                len(panel)==cal["pairs"] and len({x["pair"] for x in panel})==len(panel) and
                cal["median_advantage"]==median(x["matched_minus_swapped_half_margin"] for x in panel) and
                cal["strict_flips"]==sum(bool(x["strict_flip"]) for x in panel),"different stored calibration")


@contextmanager
def versioned_receiver(site):
    # The paired runtime reads the real parameter version counters during assembly and before exit.
    with torch.inference_mode(False),torch.no_grad(),site.receiver() as role:
        yield role


def candidate(raw, expected, training, cold, max_steps, prepared, prepared_sha256, expected_loss):
    require(digest(raw) == expected and training["checkpoint_sha256"] == expected, "different candidate bytes")
    weights = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    binding = weights["binding"]
    terminal = training["status"]
    steps = training["last_step"]
    require(training["format"] == "galatea.paired-sender.training.v1" and training["panel"] == "full"
            and training["fixture"] is False and binding == training["binding"] and
            training["condition"] == binding["condition"] and binding["run"] == training["run"] and
            training["o_sha256"] == binding["o_sha256"] == O300 and
            training["source_id"] == binding["source_id"] == TRAIN_CODE and
            weights["step"] == steps and weights["status"] == terminal and
            weights["looks"] == training["looks"] and weights["step_receipts"] == training["steps"] and
            binding["prepared_sha256"] == training["prepared_sha256"] and
            set(weights["step_receipts"]) == {str(i) for i in range(1,steps+1)} and
            training["actual_updates"] == steps-training["start_after"] and
            training["receiver_updates"] == training["backbone_updates"] == 0, "sender training lineage")
    require(prepared_sha256==training["prepared_sha256"] and prepared["max_steps"]==max_steps,"different input preparation")
    scheduled_lineage(weights,training,prepared,expected_loss)
    eligible = terminal == "TRAINING_COMPLETE" and steps == max_steps
    if terminal == "EARLY_STOP" and steps == 300:
        eligible = all(weights["looks"][str(i)]["median_advantage"] <= 0 and
                       weights["looks"][str(i)]["strict_flips"] == 0 for i in (50,300))
    require(eligible, "checkpoint is not the original terminal evaluation endpoint")
    require(cold["status"] == "EXACT_REOPEN" and cold["all_bitwise"] is True and
            valid_witness(weights["witness"]) and cold["expected"] == cold["observed"] == weights["witness"] and cold["step"] == steps and
            cold["condition"] == training["condition"] and cold["run"] == training["run"] and
            cold["actual_updates"] == 0, "different cold reopen")
    state = weights["sender"]
    keys = {"base.center","base.queries","base.keys.weight","base.value_down.weight","base.value_up.weight"}
    require(set(state) == keys and state["base.center"].shape == (2816,) and
            state["base.queries"].shape[0] == 8 and all(t.is_floating_point() and torch.isfinite(t).all().item()
            for t in state.values()), "target sender state")
    values = {k:tensor_hash(v) for k,v in state.items()}
    require(values == weights["parameter_sha256"] and canonical(values) == training["sender_sha256"],
            "actual sender differs from the signed endpoint")
    return state


class MountedTarget:
    """Site source() and receiver() are real, separately provisioned contexts. No fixture fallback."""
    vocab = 262144
    choices = (236776, 236799)

    def __init__(self, site, raw, panel, expected):
        from sender_module import EventSender, SenderOptions
        from sender_warmup import SharedSender

        require(site.panel == panel and site.checkpoint == expected, "wrong issued site identity")
        training = signed_json(site.training_bytes, site.training_sha256)
        cold = signed_json(site.cold_bytes, site.cold_sha256)
        require(cold["parent_sha256"] == site.training_sha256, "different reopened terminal")
        plan = signed_json(site.plan_bytes, "51c6faefc2e17b25ff2c08409f5505df117069400793e2b761f00101aaa9eccb")
        prepared=signed_json(site.prepared_bytes,site.prepared_sha256)
        state = candidate(raw,expected,training,cold,plan["max_steps"],prepared,site.prepared_sha256,frozen_loss(site.a.research))
        base = SharedSender(state["base.center"], key_dim=state["base.queries"].shape[1])
        self.model = EventSender(base, SenderOptions(), trainable=False).eval()
        self.model.load_state_dict(state, strict=True)
        require(torch.get_num_threads() == training["binding"]["sender_threads"] and
                str(torch.__version__)==training["binding"]["torch"] and
                str(self.model.base.center.device)==training["binding"]["sender_device"]=="cpu",
                "sender execution differs from its registered host CPU, thread count or torch build")
        self.revision = training["sender_sha256"]
        self.binding = training["binding"]
        require(site.a.reserve_mib==self.binding["reserve_mib"] and
                site.a.expert_cache_mib==self.binding["expert_cache_mib"],"different receiver memory configuration")
        self.site = site
        self.session = uuid4().hex

    @contextmanager
    def source(self):
        from pilot_inputs import REV
        from sender_module import RightEvent
        from fixed_o300 import board

        # The original fit ran the sender on the assigned receiver host CPU with one thread.
        # Verify that physical assignment before consuming any event for this implementation.
        require(board(self.site.a)==self.binding["board"], "different receiver host for CPU sender")
        with self.site.native_events(self.session) as capture:
            def encode(pair,event,history,rgb,png_sha):
                hidden,meta=capture(pair,event,history,rgb,png_sha)
                origin=canonical(meta)
                h=RightEvent(event,pair,self.session,meta["physical_uid"],origin,REV,hidden)
                slots,_=self.model.encode(h)
                require(slots.shape==(8,2816) and slots.dtype==torch.bfloat16 and torch.isfinite(slots).all().item(),
                        "wrong target wire")
                return event,slots[None].cpu()
            yield encode

    @contextmanager
    def receiver(self):
        from campaign_cache import render
        from campaign_eval import run_read
        from campaign_model import current_boundary
        from campaign_score import check_use
        from campaign_slots import Grant, SlotExchange
        from pilot_capture import cpu_prepare
        from pilot_inputs import REV

        with versioned_receiver(self.site) as left:
            ctx = left.ctx
            require(left.o_sha256 == O300 and ctx.board == self.binding["board"] and
                    ctx.runtime == self.binding["runtime"] and not ctx.fixture, "different registered O receiver")
            scope = SlotExchange(2816)
            grant = Grant(self.session,frozenset({"public_synthetic"}),REV,self.revision)
            def read(text, condition, selected):
                uid = self.session + "-left-" + uuid4().hex
                kind = "anchor" if condition in ("off","unrelated") else "question"
                p = render(left.processor.tokenizer,kind,text,uid)
                batch = cpu_prepare(left.processor,p)
                q = {"ids":batch["input_ids"],"boundary":current_boundary(left.processor.tokenizer,p.rendered,p.lexical)}
                event, wire = (None,None) if selected is None else selected
                logits, physical, use = run_read(SimpleNamespace(arm="B"),ctx.adapter,ctx.view,ctx.device,
                                                  scope,grant,q,uid,event,wire,condition)
                check_use({"physical":physical,"use":use,"uid":uid},wire,event,uid,"B",condition,q,self.session,self.revision)
                require(logits.shape==(262144,) and torch.isfinite(logits).all().item(), "wrong target full vocabulary")
                return logits.double().log_softmax(-1) if condition in ("matched","swapped") else logits
            yield read


def main():
    p=argparse.ArgumentParser(description="CPU-only binding check for an independently returned final sender")
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--checkpoint-sha256",required=True)
    for name in ("training","cold","plan","prepared","research"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--training-sha256",required=True)
    p.add_argument("--cold-sha256",required=True)
    p.add_argument("--prepared-sha256",required=True)
    a=p.parse_args()
    train=signed_json(a.training.read_bytes(),a.training_sha256)
    cold=signed_json(a.cold.read_bytes(),a.cold_sha256)
    require(cold["parent_sha256"] == a.training_sha256,"cold parent")
    plan=signed_json(a.plan.read_bytes(),"51c6faefc2e17b25ff2c08409f5505df117069400793e2b761f00101aaa9eccb")
    prepared=signed_json(a.prepared.read_bytes(),a.prepared_sha256)
    state=candidate(a.checkpoint.read_bytes(),a.checkpoint_sha256,train,cold,plan["max_steps"],prepared,a.prepared_sha256,frozen_loss(a.research))
    print(json.dumps({"status":"TARGET_CHECKPOINT_BINDING_VERIFIED","checkpoint":a.checkpoint_sha256,
        "sender_state_tensors":len(state),"o_sha256":O300,"model_requests":0,"panel_evaluation":False}))


if __name__ == "__main__":
    main()
