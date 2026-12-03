"""Offline same-prompt reference and two-update A/B entry on one visible GPU."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import torch
import transformers
from transformers import AutoProcessor

from packed_gemma import materialize, open_shards, pinned_config
from pilot_capture import cpu_prepare, save_row, select, write_json
from pilot_hf_check import run_step, small_model
from pilot_inputs import PILOT, REV, TRAIN, file_sha, inputs_identity, prepared, require
from sender_warmup import load_run


def memory(device):
    if device.type == "cpu":
        return {"device": "cpu"}
    torch.cuda.synchronize(device)
    free, total = torch.cuda.mem_get_info(device)
    return {"device": str(device), "allocated": torch.cuda.memory_allocated(device),
            "reserved": torch.cuda.memory_reserved(device), "peak_allocated": torch.cuda.max_memory_allocated(device),
            "peak_reserved": torch.cuda.max_memory_reserved(device), "free": free, "total": total}


@contextmanager
def runtime(args, receipt):
    require(transformers.__version__ == "5.22.2", "this official eager adapter targets Transformers 5.22.2")
    require(args.run.strip() and len(args.run) <= 128, "invalid run identity")
    require(file_sha(args.pilot) == PILOT and file_sha(args.train) == TRAIN, "unregistered pilot or train ZIP")
    start = perf_counter()
    files = inputs_identity(args.model,weights=not args.cpu_fixture)
    device = torch.device("cpu" if args.cpu_fixture else "cuda:0")
    if device.type == "cuda":
        require(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "select one BF16 CUDA device")
        free,total = torch.cuda.mem_get_info(device)
        permitted = free - args.reserve_mib * 1024**2
        require(args.reserve_mib >= 0 and permitted > 0, "no usable memory after requested CUDA headroom")
        if args.reserve_mib:
            torch.cuda.set_per_process_memory_fraction(permitted/total,device)
        receipt["cuda_headroom"] = {"requested_mib":args.reserve_mib,"free_at_admission":free,"total":total,
                                    "torch_allocator_cap_bytes":permitted if args.reserve_mib else None}
        torch.cuda.reset_peak_memory_stats(device)
    require(args.expert_cache_mib >= 0, "invalid expert cache")
    receipt.update(verified_model_files=files, worker={"gpu": None if args.cpu_fixture else torch.cuda.get_device_name(device),
                   "torch":str(torch.__version__), "cuda":torch.version.cuda,"transformers":transformers.__version__},
                   budget_expert_cache_mib=args.expert_cache_mib, before_load=memory(device))
    processor = AutoProcessor.from_pretrained(str(args.model), local_files_only=True, trust_remote_code=False)
    reader = None
    try:
        if args.cpu_fixture:
            torch.manual_seed(20261129)
            network = small_model()
            receipt["reference"] = {"fixture":"seeded official architecture, dense, width 16", "text_layers":30}
        else:
            require(args.decoder is not None, "supply tools/reference_decoder.py from the registered pilot bundle")
            reader = open_shards(args.decoder, args.model, device, args.expert_cache_mib)
            network, receipt["reference"] = materialize(pinned_config(args.model), reader, device)
        receipt["after_load"] = memory(device)
        receipt["verify_and_load_seconds"] = perf_counter()-start
        yield network, processor, device
    finally:
        if reader is not None:
            receipt["expert_matrix_decodes"] = reader.decode_count
            reader.close()


def native_blob(root, row):
    path = root / (row["kind"] + "-" + row["key"] + ".pt")
    require(row["file"] == path.name and file_sha(path) == row["sha256"], "unbound original capture")
    item = torch.load(path, map_location="cpu", weights_only=True)
    require(item["row"] == {k:v for k,v in row.items() if k not in ("file","sha256")}, "changed embedded row")
    fields = item["actual"]
    require(fields["batch"]["uid"] == row["physical_uid"] and fields["batch"]["bounds"] == [0,row["length"]]
            and fields["batch"]["computed"] == 0, "original physical request layout")
    return item


def parity(args, receipt, network, processor, device):
    cases = select(prepared(processor.tokenizer,args.train,args.pilot),args.role)
    doc, rows = load_run(args.native,args.native_sha256,args.role,{(p.kind,p.key) for p in cases})
    expected = "tiny-random-hf-cpu" if args.cpu_fixture else "vllm-modelopt"
    require(doc["backend"] == expected, "wrong captured backend")
    if not args.cpu_fixture:
        require(doc["run"] == args.run and doc["status"] == "COMPLETE" and
                doc["verified_model_files"] == receipt["verified_model_files"], "different run or checkpoint")
    receipt.update(role=args.role, native_manifest_sha256=args.native_sha256, stage="parity_prefills")
    for prompt in cases:
        row = rows[prompt.kind,prompt.key]
        original = native_blob(args.native,row)
        uid = f"reference-{uuid4().hex}"
        batch = cpu_prepare(processor,prompt)
        require(original["rendered"] == prompt.rendered and original["lexical_ids"] == list(prompt.lexical)
                and torch.equal(original["actual"]["embed_ids"],batch.input_ids[0])
                and row["pair"] == prompt.pair and row["event"] == prompt.event and row["target"] == prompt.target,
                "registered prompt and original expanded tokens differ")
        receipt["active"] = {"kind":prompt.kind,"key":prompt.key,"uid":uid,"native_file_sha256":row["sha256"]}
        memory(device)
        start = perf_counter()
        fields = run_step(network,batch,prompt.kind,uid,record_layers=True)
        fields.update(native_manifest_sha256=args.native_sha256, native_file_sha256=row["sha256"],
                      native_physical_uid=row["physical_uid"])
        usage = memory(device)
        fields["forward_seconds"] = perf_counter()-start
        fields["memory"] = usage
        actual = save_row(args.out,prompt,receipt["backend"],fields,batch,uid,
                          width=network.config.text_config.hidden_size,native_file_sha256=row["sha256"])
        receipt["rows"].append(actual)
        print(prompt.kind,prompt.key,fields["forward_seconds"],flush=True)
        del receipt["active"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action",required=True)
    for name in ("parity","fit","reopen"):
        command = modes.add_parser(name)
        for key in ("model","train","pilot","out"):
            command.add_argument("--"+key,type=Path,required=True)
        command.add_argument("--run",required=True,help="same campaign name as the signed native capture")
        command.add_argument("--decoder",type=Path)
        command.add_argument("--expert-cache-mib",type=int,default=512)
        command.add_argument("--reserve-mib",type=int,default=0,help="free CUDA memory to retain using a cap on the PyTorch allocator")
        command.add_argument("--cpu-fixture",action="store_true",help="run the distinct seed-fixed tiny model")
        if name == "parity":
            command.add_argument("--role",choices=("source","receiver"),required=True)
            command.add_argument("--native",type=Path,required=True)
            command.add_argument("--native-sha256",required=True)
        else:
            command.add_argument("--arm",choices=("A","B"),required=True)
            for field in ("source","receiver","sender"):
                command.add_argument("--"+field,type=Path,required=True)
                command.add_argument("--"+field+"-sha256",required=True)
            if name == "reopen":
                command.add_argument("--fit",type=Path,required=True,help="saved final checkpoint")
                command.add_argument("--fit-sha256",required=True)
    args = parser.parse_args()
    started = perf_counter()
    args.out.mkdir(parents=True,exist_ok=False)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    torch.set_num_threads(1)
    receipt = {"action":args.action,"revision":REV,"inputs_sha256":TRAIN,"pilot_sha256":PILOT,
               "backend":"tiny-hf-reference" if args.cpu_fixture else "packed-hf-reference",
               "run":args.run,"stage":"load","rows":[]}
    try:
        with runtime(args,receipt) as (network,processor,device):
            if args.action == "parity":
                parity(args,receipt,network,processor,device)
            else:
                from packed_receiver import execute
                execute(args,receipt,network,processor,device)
            receipt["after_execution"] = memory(device)
    except BaseException as error:
        write_json(args.out/"failed.json",{**receipt,"status":"INCOMPLETE","error":repr(error)})
        raise
    write_json(args.out/"complete.json",{**receipt,"stage":"returned","elapsed_seconds":perf_counter()-started,"status":"COMPLETE"})


if __name__ == "__main__":
    main()
