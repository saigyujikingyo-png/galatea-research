"""A one-pair experiment replaying a frozen native vision result into a differentiable Gemma."""
import argparse
import json
import os
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import torch
from torch.nn import functional as F

from campaign_model import build_arm, current_boundary, forward
from native_alignment import measure, score_logits, tensor_metrics
from native_expert_math import correction
from native_pair_cache import NativePair, canonical_payload, common, save_json
from packed_pilot import memory, runtime
from pilot_capture import cpu_prepare
from pilot_hf_check import run_step
from pilot_inputs import CHOICES, IMAGE, REV, file_sha, prepared, require
from pilot_worker import tensor_sha
from shared_receiver import TextView


@contextmanager
def projected_image(connector, frozen, receipt):
    """Use one specific captured embedding in the existing model's regular image scatter."""
    def replace(_mod, _arg, output):
        require(not receipt, "more than one projected image in a single-image request")
        flat = output.reshape(-1, output.shape[-1])
        require(frozen.shape == flat.shape and frozen.dtype == output.dtype == torch.bfloat16,
                "native image/differentiable connector geometry or dtype differs")
        receipt.update(hf_encoded_sha256=tensor_sha(flat), native_encoded_sha256=tensor_sha(frozen))
        return frozen.to(output.device).reshape_as(output)
    handle = connector.register_forward_hook(replace) if frozen is not None else None
    try:
        yield
    finally:
        if handle is not None:
            handle.remove()


def check_input(prompt, batch, native):
    row, a = native["row"], native["actual"]
    ids = batch.input_ids[0]
    require(native["rendered"] == prompt.rendered and native["lexical_ids"] == list(prompt.lexical)
            and torch.equal(a["embed_ids"], ids) and row["pair"] == prompt.pair and row["event"] == prompt.event
            and row["target"] == prompt.target, "native identity differs from actual processor input")
    positions = (ids == IMAGE).nonzero().flatten().tolist()
    require(positions == row["image_rows"], "different physical image positions")
    if positions:
        dtype = {"torch.float32":torch.float32, "torch.bfloat16":torch.bfloat16}[a["pixels"]["dtype"]]
        x = batch.pixel_values.reshape(-1, batch.pixel_values.shape[-1]).to(dtype)
        require(row["rgb_sha256"] == prompt.rgb_sha256 and row["png_sha256"] == prompt.png_sha256
                and list(x.shape) == a["pixels"]["shape"] and tensor_sha(x) == a["pixels"]["sha256"]
                and torch.equal(batch.image_position_ids.reshape(-1,2), a["patch_positions"]),
                "mismatched source image, pixel tensor or patch coordinates")


def record(path, item):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
        f.flush()


def capture(net, device, native, prompt, batch, source, mode, use_native, root):
    check_input(prompt, batch, native)
    visual = native["actual"].get("encoded_image")
    replacement = visual if use_native else None
    audit = {}
    uid = uuid4().hex
    memory(device)
    started = perf_counter()
    with projected_image(net.model.embed_vision, replacement, audit):
        fields = run_step(net, batch, prompt.kind, uid, record_layers=False)
    memory(device)
    elapsed = perf_counter() - started
    require(fields["batch"]["uid"] == uid and fields["batch"]["bounds"] == [0, native["row"]["length"]],
            "wrong actual execution receipt")
    require((not use_native) or (bool(audit) and torch.equal(fields["encoded_image"],visual)),
            "registered native image was not actually used")
    ref = dict(native, actual=fields)
    comparison = measure(native, ref)
    # Keep complete raw numerical results without making every condition a second capture manifest.
    result_file = root / f"{mode}-{int(use_native)}-{prompt.kind}-{prompt.key}.pt"
    selected = {k:v for k,v in fields.items() if k in ("native_logits","sampled_hidden","layer_24","layer_30",
                "encoded_image","embed_ids","position_ids","embeddings_sha256","batch","pixels","patch_positions")}
    with result_file.open("xb") as f:
        torch.save(dict(inputs=source,execution_uid=uid,mode=mode,returned_vision=use_native,actual=selected),f)
    return dict(mode=mode, returned_vision=use_native, uid=uid, origin=source, first_text_input_sha256=fields["embeddings_sha256"],
                native_first_text_input_sha256=native["actual"]["embeddings_sha256"], hook=audit,
                seconds=elapsed, result_file=result_file.name, result_sha256=file_sha(result_file), **comparison)


def vjp(net, processor, device, material, arm, mode):
    ids = material["question_ids"].to(device)
    boundary = current_boundary(processor.tokenizer,material["question_rendered"],ids[0].tolist())
    torch.manual_seed(20261129)
    view = TextView(net)
    adapter = build_arm(arm,view,device).eval()
    gates = {key:p for key,p in adapter.named_parameters() if key.endswith("gate")}
    require(len(gates) == (5 if arm=="B" else 1),"wrong receiver gate count")
    for member in range(2):
        # No optimizer or parameter mutation. The two independently differentiated full-row losses use the same question.
        wire = material["wire"][member:member+1].to(device)
        target = CHOICES[material["targets"][member]]
        uid = uuid4().hex
        memory(device)
        started = perf_counter()
        logits, hidden, reads = forward(arm,adapter,view,ids,boundary,wire,"matched",observe=True)
        require(logits.shape == (262144,) and reads["wire_sha256"] == tensor_sha(wire), "receiver lost source or vocabulary")
        ce = F.cross_entropy(logits.float()[None],torch.tensor([target],device=device))
        teacher = material["teacher_h"][member].to(device)
        scale = torch.as_tensor(material["teacher_layer_scale"],device=device).float().reshape(-1,1)
        require(teacher.shape == hidden.shape and scale.shape == (2,1) and (scale>0).all().item(), "native teacher geometry")
        local = ((hidden.float() - teacher.float()).square().mean(dim=-1) / scale.flatten().square()).mean()
        outputs = {}
        for k,loss in (("vocabulary_ce",ce),("teacher_hidden_mse",local)):
            g = torch.autograd.grad(loss, tuple(gates.values()),retain_graph=k=="vocabulary_ce", allow_unused=False)
            require(all(v.numel()==1 and torch.isfinite(v).all().item() for v in g), "missing or invalid gate gradient")
            outputs[k] = dict(loss=loss.detach().item(),gate_d={(key):v.float().item() for key,v in zip(gates,g,strict=True)})
        duration = perf_counter()-started if device.type=="cpu" else None
        memory(device)
        row=dict(arm=arm,mode=mode,physical_member=member,event=material["events"][member],question=material["pair"],
                 uid=uid,source_origins=[s for s in material["origins"] if s["key"] in (material["pair"],material["events"][member])],
                 target=target,teacher_h_sha256=tensor_sha(teacher),native_wire_sha256=tensor_sha(wire),
                 logits_vs_native_question=score_logits(material["question_logits"],logits.detach().cpu()[None],True),
                 hidden_vs_native_donor=tensor_metrics(teacher.cpu(),hidden.detach().cpu()),reads=reads,
                 diagnostics=outputs,seconds=duration if duration is not None else perf_counter()-started,optimizer_updates=0)
        del logits, hidden, local, ce, loss
        yield row


def run(args):
    args.out.mkdir(parents=True,exist_ok=False)
    args.cpu_fixture = False
    report = dict(run=args.run,job_id=args.job_id,pair=args.pair,status="RUNNING",revision=REV,
                  modes=args.modes,receiver_arm=args.arm,forward_rows=0,vjp_rows=0,
                  original_vllm_calls=0,optimizer_updates=0)
    started=perf_counter()
    try:
        require(args.job_id.strip() and len(set(args.modes))==len(args.modes), "duplicate mode or missing run identity")
        pair=NativePair(args)
        require(args.run==pair.run and args.job_id!=pair.run,"frozen source and new job need distinct, bound identities")
        torch.set_num_threads(1)
        with torch.no_grad():
            payload=canonical_payload(pair,args.sender,args.sender_sha256)
        report["native_origins"]=payload["origins"]
        report["sender_fit_sha256"]=payload["sender_fit_sha256"]
        report["sender_fit_native_manifests"]=payload["sender_fit_native_manifests"]
        with runtime(args,report) as (net,proc,device):
            cases={(p.kind,p.key):p for p in prepared(proc.tokenizer,args.train,args.pilot) if p.pair==args.pair}
            require(set(cases)==set(pair.rows),"different native pair panel")
            batches={key:cpu_prepare(proc,p) for key,p in cases.items()}
            for mode in args.modes:
                with correction(net,mode) as scales:
                    report.setdefault("scales",{})[mode]=scales
                    for key,p in cases.items():
                        # Baseline isolates image replacement on four multimodal rows. Subsequent
                        # language ablations hold all five input embeddings fixed at the native boundary.
                        visual=p.image is not None
                        variants=([False,True] if mode=="baseline" else [True]) if visual else [False]
                        for replace in variants:
                            report["active"]=[mode,*key,replace]
                            item=capture(net,device,pair.rows[key],p,batches[key],pair.origins[key],mode,replace,args.out)
                            record(args.out/"rows.jsonl",item)
                            report["forward_rows"]+=1
                            if replace or not visual:
                                require(item["embeddings_byte_equal"], "actual language input differs despite fixed native boundary")
                    if args.arm and mode in (args.modes[0],args.modes[-1]):
                        for r in vjp(net,proc,device,payload,args.arm,mode):
                            record(args.out/"vjp.jsonl",r)
                            report["vjp_rows"]+=1
            report["after_execution"]=memory(device)
        del report["active"]
        report["rows_sha256"]=file_sha(args.out/"rows.jsonl")
        report["vjp_sha256"]=file_sha(args.out/"vjp.jsonl") if args.arm else None
        require(report["forward_rows"] == sum(9 if m=="baseline" else 5 for m in args.modes),"missing native comparison")
        n_vjp=2*len({args.modes[0],args.modes[-1]}) if args.arm else 0
        require(report["vjp_rows"] == n_vjp,"incomplete real receiver comparison")
    except BaseException as exc:
        save_json(args.out/"failed.json",dict(report,status="INCOMPLETE",error=repr(exc),elapsed=perf_counter()-started))
        raise
    save_json(args.out/"complete.json",dict(report,status="MEASURED",elapsed=perf_counter()-started))


if __name__ == "__main__":
    os.environ["HF_HUB_OFFLINE"]="1"
    ap=argparse.ArgumentParser(description=__doc__)
    common(ap)
    for k in ("model","decoder","sender"):
        ap.add_argument("--"+k,type=Path,required=True)
    for k in ("run","job-id","sender-sha256"):
        ap.add_argument("--"+k,required=True)
    ap.add_argument("--reserve-mib",type=int,default=12288)
    ap.add_argument("--expert-cache-mib",type=int,default=512)
    ap.add_argument("--modes",nargs="+",choices=("baseline","shared-w13","w4a4-ste"),
                    default=["baseline","shared-w13","w4a4-ste"])
    ap.add_argument("--arm",choices=("A","B"))
    run(ap.parse_args())
