"""Reverse only the left question's A/B display. The same loaded O receiver reads both orders."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter

from fixed_o300 import forward_backend, loaded_receiver
from fixed_o300_records import KIT_SHA, prepare, require, sha, source_kit, wire_data, write
from receiver_order_data import CONDITIONS, ORDERS, WIRES, presentations, utf8_sha


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    for command in ("verify","run"):
        q = subs.add_parser(command)
        for arg in ("source-kit","plan","index","train","o","s","model","out"):
            q.add_argument("--"+arg,type=Path,required=True)
        q.add_argument("--transformers-wheel",type=Path)
        q.add_argument("--cpu-fixture",action="store_true")
        if command == "run":
            q.add_argument("--run",required=True)
            q.add_argument("--decoder",type=Path)
            q.add_argument("--pilot",type=Path,required=True)
            q.add_argument("--device-class",choices=("gb10",))
            q.add_argument("--expected-uuid")
            q.add_argument("--reserve-mib",type=int,default=12288)
            q.add_argument("--expert-cache-mib",type=int,default=512)
    q = subs.add_parser("score")
    q.add_argument("--receipt",type=Path,required=True)
    q.add_argument("--receipt-sha256",required=True)
    q.add_argument("--out",type=Path,required=True)
    return parser.parse_args()


def write_line(stream, value):
    stream.write(json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")


def source_for(d, wires, donors, roots, raw, name, member):
    from pilot_worker import tensor_sha
    if name == "real":
        case = d["pair"]
        trace = d["source_trace"][member]
        event, uid, layers = d["events"][member], trace["uid"], trace.get("hidden_sha256")
    else:
        case = roots[name]["map"][d["pair"]]
        trace = donors[name][member]
        event, uid, layers = trace["teacher_event"], trace["teacher_uid"], trace["layer_sha256"]
    actual = raw[case]["members"][member]
    require(actual["event"] == event, "wrong physical history")
    return {"member":member, "pair":case, "event":event, "uid":uid, "layer_sha256":layers,
            "wire_sha256":tensor_sha(wires[name][member]),"history_sha256":utf8_sha(actual["history"])}


def single_call(network, adapter, view, device, ids, prompt, wire, condition, source):
    import torch
    from campaign_model import forward
    from pilot_worker import tensor_sha
    observed = []
    def receive(_net, _args, kwargs):
        actual = kwargs.get("input_ids")
        require(actual is not None and kwargs.get("inputs_embeds") is None and kwargs.get("pixel_values") is None
                and kwargs.get("use_cache") is False and not kwargs["mm_token_type_ids"].any().item(),
                "language model did not consume a fresh text-only input")
        require(torch.equal(actual.detach().cpu(), ids), "executing model did not receive requested word order")
        observed.append(tensor_sha(actual))
    with network.register_forward_pre_hook(receive,with_kwargs=True):
        row, hidden, physical = forward("B",adapter,view,ids.to(device),prompt["boundary"],wire,
                                       condition,observe=True)
    require(observed == [prompt["input_ids_sha256"]] and row.dtype == torch.bfloat16 and row.shape == (262144,)
            and torch.isfinite(row).all().item() and hidden.shape == (2,view.config.hidden_size),
            "missing model input, vocabulary, or read position")
    require(physical["read_position"] == prompt["last_position"] and physical["first_affected"] == prompt["boundary"]
            and physical["sites"] == [6,12,18,24,30] and not physical["stock"] and physical["wire_sha256"] == source["wire_sha256"]
            and physical["observed_maps"] == [(i,source["wire_sha256"]) for i in physical["sites"]],
            "wrong actual receiver location or external slot")
    return row,observed[0],physical


def perform(a):
    from campaign_plan import TRAIN, canonical, raw_index
    from pilot_inputs import CHOICES, inputs_identity
    from pilot_worker import tensor_sha
    import torch

    a.panel = "all"
    plan,reg,roots,fit,cal,kinds,keys = prepare(a)
    require(keys == plan["calibration_pairs"], "wrong panel order")
    raw,_ = raw_index(a.train,TRAIN)
    checkpoint = roots["O"]["terminal"]["checkpoint_sha256"]
    output = {"format":"galatea.fixed-o300.receiver-order.v1", "cpu_fixture":a.cpu_fixture,"selected":keys,
              "plan_sha256":reg["plan"],"index_sha256":reg["index"],"source_manifest_sha256":KIT_SHA,
              "original_o_sha256":reg["O"][0],"original_s_sha256":reg["S"][0],"calibration_sha256":{"O":reg["O"][1],"S":reg["S"][1]},
              "checkpoint_sha256":checkpoint,"native_teacher_calls":0,"actual_updates":0,"actual_forwards":0,
              "sources":{Path(__file__).name:sha(__file__),**{n:sha(Path(__file__).with_name(n)) for n in
                 ("fixed_o300_records.py","fixed_o300.py","receiver_order_data.py","receiver_order_score.py")}}}
    if not a.cpu_fixture:
        require(checkpoint == "7c62284724362a2482f07f81ce903d0cd6cfc52939035c0249ffbc3b414e04b3"
                and len(keys)==72, "wrong physical O300 or calibration")
    runs = a.action=="run"
    evidence = {}
    start = perf_counter()
    counts = {"none":0,"one":0,"original_first":0,"original_second":0}
    with ExitStack() as stack:
        questions = stack.enter_context((a.out/"inputs.jsonl").open("x",encoding="utf-8",buffering=1))
        if runs:
            require(a.run.strip() and (a.cpu_fixture or (a.decoder and a.device_class == "gb10")), "missing assigned GB10 or decoder")
            net,proc,device,view,adapter,board,identity,same=stack.enter_context(loaded_receiver(a,plan,reg,roots,fit,cal,evidence))
            output.update(run=a.run,actual_device=board,runtime_identity=identity,same_original_runtime=same,
                          reserve_mib=a.reserve_mib,expert_cache_mib=a.expert_cache_mib)
            def weights():
                return canonical({n:tensor_sha(v.detach().reshape(-1)) for n,v in adapter.named_parameters()})
            output["adapter_before"] = weights()
            rows = stack.enter_context((a.out/"rows.jsonl").open("x",encoding="utf-8",buffering=1))
            stack.enter_context(torch.no_grad())
            audit = stack.enter_context(forward_backend(net,a.cpu_fixture))
        else:
            from transformers import AutoProcessor
            evidence["verified_model_files"] = inputs_identity(a.model,weights=not a.cpu_fixture)
            proc = AutoProcessor.from_pretrained(str(a.model),local_files_only=True,trust_remote_code=False)
        width = 16 if a.cpu_fixture else 2816
        for i,key in enumerate(keys):
            d,wires,donors = wire_data(cal,roots,key,width,not a.cpu_fixture)
            inp,ids = presentations(proc.tokenizer,raw[key],d)
            registered = {name:[source_for(d,wires,donors,roots,raw,name,j) for j in (0,1)] for name in WIRES}
            inp["registered_sources"] = registered
            counts[inp["stem_option_order"]] = counts.get(inp["stem_option_order"],0) + 1
            write_line(questions,inp)
            if not runs:
                continue
            # Alternate the first layout by pair. Each member's two cold prefills are adjacent.
            order_sequence = ORDERS if i % 2 == 0 else ORDERS[::-1]
            for name in WIRES:
                device_wires = wires[name].to(device)
                for condition in CONDITIONS:
                    for member in (0,1):
                        j = member if condition=="matched" else 1-member
                        source = registered[name][j]
                        wire = device_wires[j:j+1]
                        for order in order_sequence:
                            prompt = inp["orders"][order]
                            row,actual_ids,physical = single_call(net,adapter,view,device,ids[order],prompt,wire,condition,source)
                            candidate = row[list(CHOICES)].detach().float().cpu().tolist()
                            old = roots["O"]["cal_rows"][key]["logits"][condition][member] if order=="original" and name=="O" else None
                            record = {"pair":key,"wire":name,"condition":condition,"member":member,"order":order,
                                      "call_id":"/".join((a.run,key,name,condition,str(member),order)),
                                      "historical_question_uid":inp["historical_question_uid"],"target_event":d["events"][member],
                                      "target_text_sha256":utf8_sha(inp["gold_text"][member]),"expected_letter":prompt["expected_letters"][member],
                                      "input_ids_sha256":actual_ids,"candidate_ids":list(CHOICES),"candidate":candidate,
                                      "logits_dtype":str(row.dtype),"vocab_size":row.numel(),"logits_sha256":tensor_sha(row),
                                      "checkpoint_sha256":checkpoint,"source":source,"physical":physical,
                                      "archived_original_O_candidate":old}
                            write_line(rows,record)
                            output["actual_forwards"] += 1
        if runs:
            output["adapter_after"] = weights()
            require(output["adapter_after"] == output["adapter_before"] and output["actual_forwards"]==24*len(keys),
                    "weights or call denominator changed")
            output["arithmetic"] = audit
    require(a.cpu_fixture or counts == {"none":60,"one":0,"original_first":8,"original_second":4},
            "unregistered stem distribution")
    output.update(status="COMPLETE" if runs else "VERIFIED_INPUTS",stem_counts=counts,
                  verified_model_files=evidence["verified_model_files"],elapsed_seconds=perf_counter()-start,
                  inputs_sha256=sha(a.out/"inputs.jsonl"))
    if runs:
        output["rows_sha256"] = sha(a.out/"rows.jsonl")
    return output


def main():
    a = options()
    a.out.mkdir(parents=True,exist_ok=False)
    try:
        if a.action == "score":
            from receiver_order_score import score
            result = score(a.receipt,a.receipt_sha256)
        else:
            source_kit(a.source_kit)
            with ExitStack() as stack:
                if a.transformers_wheel:
                    from campaign_overlay import training_transformers
                    stack.enter_context(training_transformers(a.transformers_wheel))
                result = perform(a)
        write(a.out/"complete.json",result)
    except BaseException as error:
        write(a.out/"failed.json",{"status":"INCOMPLETE","error":repr(error)})
        raise


if __name__ == "__main__":
    main()
