"""Train or consume an event sender on the signed native 6-pair, 4-anchor pilot."""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path

from contextlib import ExitStack, contextmanager
import hashlib
import importlib
import sys
from tempfile import TemporaryDirectory


# Original cfcc6fb0 files that differ in the research serving receiver.
FITTED_RECEIVER_FILES = {
    "channels": "344ad6979afd5acd2be47a079ceb80e0f528138e3045bbdb58d056efeb4eb50b",
    "shared_receiver": "055b681752c81f5bf82d6e4e9a782830a35ad57a2665159d2eb58767e336314b",
    "language_math_ops": "7729c8204f9ae547d55714974bfc17afd423934996a73265bf9008a13be713f9",
}


@contextmanager
def fitted_receiver_source(source):
    """Use only the signed fitted receiver files in a fresh, single-job CLI process."""
    if any(name in sys.modules for name in FITTED_RECEIVER_FILES):
        raise ValueError("select the fitted receiver before importing a receiver module")
    with TemporaryDirectory(prefix="gemma-fitted-receiver-") as scratch:
        private = Path(scratch)
        for name, digest in FITTED_RECEIVER_FILES.items():
            filename = name + ".py"
            data = (source / filename).read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"wrong fitted receiver source: {name}")
            (private / filename).write_bytes(data)
        # Never import arbitrary modules from the source supplied by the operator.
        sys.path.insert(0, scratch)
        try:
            for name in FITTED_RECEIVER_FILES:
                module = importlib.import_module(name)
                if Path(module.__file__).resolve() != (private / (name + ".py")).resolve():
                    raise ValueError(f"unexpected loaded receiver file: {name}")
            yield
        finally:
            sys.path.remove(scratch)


def consume(args, model, view, adapter, cache, inputs, device):
    import torch
    from bridge_fit import write_atomic
    from campaign_model import forward
    from campaign_slots import Grant, SlotExchange
    from pilot_inputs import file_sha, require
    from pilot_worker import tensor_sha

    case = cache.pair(args.pair)
    member = args.member
    source_member = 1-member if args.condition == "swapped" else member
    event = case["events"][source_member]
    right = inputs.right(event)
    require(right.event == event and right.pair == args.pair, "wrong registered event or pair")
    ids = case["ids"].to(device)
    query = {}
    if model.module.options.question_selector:
        query = {"prompt":inputs.prompt("question",args.pair),"ids":ids}
    exchange = SlotExchange(view.config.hidden_size)
    revision = model.request_revision(args.uid,**query)
    grant = Grant(args.run,frozenset({"original-right"}),right.encoder,revision)
    publication = model.publish(exchange,right,session=args.run,version=1,source="original-right",
                                visible_ns=0,expires_ns=2,third_party=False,uid=args.uid,**query,
                                embedding=view.get_input_embeddings() if query else None)
    require(publication["status"] == "PUBLISHED","event publication refused")

    def execute(wire, actual_grant):
        row,_,physical = forward(args.arm,adapter,view,ids,case["boundary"],
                                wire.to(device) if wire is not None else None,
                                args.condition if wire is not None else "off",caps=actual_grant.caps,observe=True)
        return row,physical

    with torch.no_grad():
        row,physical,use = model.read_at_boundary(exchange,lambda:grant,lambda:1,args.uid,execute,expected_handle=publication["handle"],**query)
    require(use["commit"] and use.get("event") == right.event and physical["wire_sha256"] == publication["handle"].sha256,
            "Core did not commit the expected event and slot revision")
    write_atomic(args.out/"logits.pt", row.detach().cpu(),tensor=True)
    return {"status":"READ","publication":{**publication,"handle":asdict(publication["handle"])},
            "physical":physical,"consumption":use,"vocabulary":row.numel(),"logits_sha256":tensor_sha(row),
            "logits_file_sha256":file_sha(args.out/"logits.pt")}


def run(args):
    import torch
    import bridge_campaign as campaign
    from bridge_fit import cache_identity, load_adapter, load_file, write_atomic
    from campaign_import_pilot import check_plan
    from campaign_plan import read
    from packed_pilot import runtime
    from pilot_inputs import PILOT, file_sha, require
    from sender_inputs import PilotSenderInputs
    from sender_module import DeployedSender, EventSender, SenderOptions
    from sender_training import adam_for_sender, update
    from shared_receiver import TextView

    args.cpu_fixture = False
    torch.set_num_threads(1)
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    require(file_sha(args.pilot) == PILOT,"different capture pilot")
    plan = read(args.plan,args.plan_sha256)
    check_plan(plan,json.loads(args.pilot.read_bytes()))
    cache = campaign.indexed(args.index,args.index_sha256,plan,args.plan_sha256,"fit")
    inputs = PilotSenderInputs(args)
    inputs.bind_cache(cache)
    old = load_file(args.checkpoint,args.checkpoint_sha256,args.arm,args.plan_sha256)
    require(old["binding"]["fit_cache"] == cache_identity(cache),"fixed suffix and signed input cache differ")
    binding = {"arm":args.arm,"run":args.run,"plan_sha256":args.plan_sha256,"source_sha256":args.source_sha256,
               "receiver_sha256":args.receiver_sha256,"index_sha256":args.index_sha256,
               "original_sender_sha256":plan["sender_sha256"],"receiver_checkpoint_sha256":args.checkpoint_sha256}
    args.out.mkdir(parents=True,exist_ok=False)
    evidence = {}
    try:
        with runtime(args,evidence) as (network,_,device):
            with campaign.receiver_context(args,plan,network,device,evidence) as identity:
                campaign.check_cache_runtime(cache,identity)
                require(old["binding"].get("runtime_identity") == identity,"fixed suffix math or device differs")
                view = TextView(network.eval())
                adapter = load_adapter(args.arm,view,device,args.checkpoint,args.checkpoint_sha256,args.plan_sha256)
                adapter.eval().requires_grad_(False)
                if args.action == "read":
                    deployment = DeployedSender.open(args.sender,plan["sender_sha256"],
                                      learned=args.learned_sender,learned_sha=args.learned_sender_sha256,
                                      expected_training={k:v for k,v in binding.items() if k != "run"})
                    result = consume(args,deployment,view,adapter,cache,inputs,device)
                else:
                    options = SenderOptions(args.question_selector,args.expanded_values,args.diversity_weight)
                    sender = EventSender.from_original(args.sender,plan["sender_sha256"],options,trainable=args.train_sender)
                    scale = torch.load(args.sender,map_location="cpu",weights_only=True)["layer_scale"]
                    optimizer = adam_for_sender(sender,args.lr)
                    packets = []
                    for number,batch in enumerate(plan["batches"],1):
                        stage = "local" if number <= plan["local_steps"] else "behavior"
                        packet = update(sender,optimizer,args.arm,adapter,view,device,cache,inputs,batch,
                                        scale.to(device),stage,gradients=args.group_gradients)
                        path = args.out/f"step-{number:06d}.json"
                        write_atomic(path,packet)
                        packets.append(file_sha(path))
                    digest = sender.save(args.out/"event-sender.pt",original_sha=plan["sender_sha256"],
                                         training={**binding,"steps":packets,"trainable":args.train_sender},optimizer=optimizer)
                    result = {"status":"MEASURED","options":asdict(options),"steps":packets,"export_sha256":digest,
                              "trainable_parameters":sum(p.numel() for g in sender.parameter_groups() for p in g["params"]),
                              "actual_updates":len(packets) if optimizer is not None else 0}
        write_atomic(args.out/"complete.json",{**binding,**result})
    except Exception as exc:
        write_atomic(args.out/"failed.json",{**binding,"error":repr(exc)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action",required=True)
    for action in ("train","read"):
        p = subs.add_parser(action)
        for field in ("plan","index","model","train","sender","pilot","decoder","source","receiver","checkpoint","out"):
            p.add_argument("--"+field,type=Path,required=True)
        for field in ("plan","index","source","receiver","checkpoint"):
            p.add_argument("--"+field+"-sha256",required=True)
        p.add_argument("--run",required=True)
        p.add_argument("--fitted-receiver-source", type=Path, help="original signed Stage 1 receiver and arithmetic sources")
        p.add_argument("--transformers-wheel", type=Path, help="pinned training wheel for a native collection host")
        p.add_argument("--arm",choices=("A","B"),required=True)
        p.add_argument("--reserve-mib",type=int,default=12288)
        p.add_argument("--expert-cache-mib",type=int,default=512)
        if action == "train":
            p.add_argument("--train-sender",action="store_true")
            p.add_argument("--question-selector",action="store_true")
            p.add_argument("--expanded-values",action="store_true")
            p.add_argument("--diversity-weight",type=float,default=0.)
            p.add_argument("--lr",type=float,default=3e-4)
            p.add_argument("--group-gradients",action="store_true")
        else:
            p.add_argument("--learned-sender",type=Path)
            p.add_argument("--learned-sender-sha256")
            p.add_argument("--pair",required=True)
            p.add_argument("--member",type=int,choices=(0,1),required=True)
            p.add_argument("--condition",choices=("matched","swapped"),required=True)
            p.add_argument("--uid",required=True)
    args = parser.parse_args()
    from campaign_overlay import training_transformers
    with ExitStack() as stack:
        if args.transformers_wheel:
            stack.enter_context(training_transformers(args.transformers_wheel))
        if args.fitted_receiver_source:
            stack.enter_context(fitted_receiver_source(args.fitted_receiver_source))
        run(args)


if __name__ == "__main__":
    main()
