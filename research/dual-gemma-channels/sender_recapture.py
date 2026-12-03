"""Prepare a shared second take, fit event-only O or S, or cold-open individual publications on CPU."""
import argparse
from pathlib import Path

import torch

from campaign_cache import json_new
from campaign_plan import REAL_SENDER
from pilot_inputs import file_sha, require
from pilot_worker import tensor_sha
from sender_distill import FitPanel, fit, oracle_module
from sender_module import DeployedSender
from sender_recapture_custody import DESIGN, FULL_INDEX, FULL_PLAN, RECEIVER, SOURCE, artifact, open_events, originals, prepare


class RecapturedPanel(FitPanel):
    """The original fit row supplies the teacher and RMS. Only the student's right take is replaced."""
    def __init__(self,cache,raw,design,common,states,wires,width=2816):
        super().__init__(cache,raw,None,design,oracle_module(),width,common["native_run"])
        self.common, self.states, self.wires = common,states,wires
        self.verified_rows = {key:super(RecapturedPanel,self).row(key) for key in self.kinds}
        for key,row in self.verified_rows.items():
            for i,event in enumerate(row["events"]):
                r = common["events"][event]
                st = states[event]
                require(r["pair"] == key == st.pair and r["member"] == i and st.event == event and
                        st.uid == r["new_uid"] and st.run == self.run and st.source_sha256 == r["raw_sha256"] and
                        row["source_trace"][i]["uid"] == r["old_uid"] and
                        tensor_sha(row["wires"][i]) == r["wire"]["old_sha256"]
                        and tensor_sha(wires[event]) == r["wire"]["new_sha256"], "crossed fit/student member or wire")

    def row(self,key):
        return self.verified_rows[key]

    def rights(self,row):
        return [self.states[event] for event in row["events"]]

    def initial_wire(self,row,member):
        return self.wires[row["events"][member]]


def training_scope(run,common_sha,common):
    return {"run":run,"plan_sha256":FULL_PLAN,"index_sha256":FULL_INDEX,
            "registration_file_sha256":DESIGN,"source_receipt_sha256":SOURCE,"receiver_receipt_sha256":RECEIVER,
            "native_run":common["native_run"],"new_source_receipt_sha256":common["native_receipt_sha256"],
            "common_sha256":common_sha,"material_origin":"separate_second_take_against_original_fit",
            "teacher_rms_source":"original_fit_frozen_wires"}


def train(args):
    design,raw,cache = originals(args)
    common,states,wires = open_events(args.common,args.common_sha256)
    panel = RecapturedPanel(cache,raw,design,common,states,wires)
    scope = training_scope(args.run,args.common_sha256,common)
    return fit(panel,args.sender,REAL_SENDER,args.condition,scope,args.out)


def publication(deployed,state,expected,path):
    handle,payload,readout = deployed.build_publication(state,session="registered-fit12-readout",version=1,
             source="second-native-right",visible_ns=0,expires_ns=100,third_party=False)
    digest = tensor_sha(payload)
    require(readout["query"] is None and readout["source_uid"] == state.uid and
            handle.event == state.event and digest == expected["payload_sha256"] and
            expected["right_uid"] == state.uid and expected["pair"] == state.pair, "cold publication or owner changed")
    require(payload.ndim == 3 and payload.shape[:2] == (1,8) and payload.dtype == torch.bfloat16
            and torch.isfinite(payload).all().item(), "invalid publication")
    with path.open("xb") as f:
        torch.save({"wire":payload[0].contiguous()},f)
    return {"event":state.event,"pair":state.pair,"new_uid":state.uid,"native_run":state.run,
            "source_sha256":state.source_sha256,"slot_sha256":digest,"file":path.name,"file_sha256":file_sha(path)}


def publish(args):
    common,states,_ = open_events(args.common,args.common_sha256)
    complete = artifact(args.fit/"complete.json",args.fit_sha256)
    scope = training_scope(args.run,args.common_sha256,common)
    require(all(complete[k] == v for k,v in scope.items()) and complete["condition"] == args.condition
            and complete["status"] == "MEASURED" and complete["updates"] == len(complete["steps"]) == 200
            and complete["actual_train_members"] == 2400 and complete["receiver_updates"] == 0,
            "wrong fitted sender dose, condition or custody")
    require(all(file_sha(args.fit/f"step-{j:06d}.json") == digest for j,digest in enumerate(complete["steps"],1))
            and file_sha(args.fit/"targets.json") == complete["targets_sha256"],"missing or changed fit evidence")
    expected = {x["event"]:x for x in complete["cold_publications"]}
    require(len(expected) == len(complete["cold_publications"]) == 24 and expected.keys() == states.keys(),
            "incomplete fitted publications")
    deployed = DeployedSender.open(args.sender,REAL_SENDER,learned=args.fit/"event-sender.pt",
            learned_sha=complete["export_sha256"],expected_training=dict(scope,condition=args.condition,
            steps=complete["steps"],targets_sha256=complete["targets_sha256"],registration_sha256=complete["registration_sha256"]))
    rows = {}
    for event,state in states.items():
        info = common["events"][event]
        row = publication(deployed,state,expected[event],args.out/("wire-"+event+".pt"))
        rows[event] = dict(row,old_uid=info["old_uid"],member=info["member"])
    receipt = {"format":"galatea.sender-recapture.publications.v1","status":"MEASURED","condition":args.condition,
               **scope,"fit_complete_sha256":args.fit_sha256,"fitted_sender_sha256":complete["export_sha256"],
               "events":rows,"work_units":len(rows),"receiver_calls":0,
               "publication_inputs":["event","pair","run","uid","source_sha256","encoder","hidden"]}
    json_new(args.out/"complete.json",receipt)
    return receipt


def pair_wires(root, expected_sha, condition, common_sha, pair, physical_events):
    """Return two independently published [8,D] payloads in the caller's registered physical order."""
    receipt = artifact(root/"complete.json",expected_sha)
    require(receipt["format"] == "galatea.sender-recapture.publications.v1" and receipt["status"] == "MEASURED"
            and receipt["condition"] == condition and receipt["common_sha256"] == common_sha
            and len(physical_events) == len(set(physical_events)) == 2,"wrong sender or physical pair")
    values = []
    for i,event in enumerate(physical_events):
        row = receipt["events"][event]
        require((row["event"],row["pair"],row["member"],row["file"]) == (event,pair,i,"wire-"+event+".pt"),
                "wrong physical member")
        path = root/row["file"]
        require(file_sha(path) == row["file_sha256"],"changed publication file")
        body = torch.load(path,map_location="cpu",weights_only=True)
        require(set(body) == {"wire"} and body["wire"].dtype == torch.bfloat16 and list(body["wire"].shape) == [8,2816]
                and tensor_sha(body["wire"]) == row["slot_sha256"],"wrong published slots")
        values.append(body["wire"])
    return torch.stack(values)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(dest="action",required=True)
    for action in ("prepare","train","publish"):
        p = commands.add_parser(action)
        for key in ("out","sender"):
            p.add_argument("--"+key,type=Path,required=True)
        if action in ("prepare","train"):
            for key in ("plan","train","intake","materials"):
                p.add_argument("--"+key,type=Path,required=True)
        if action == "prepare":
            p.add_argument("--native",type=Path,required=True)
            p.add_argument("--native-sha256",required=True)
            p.add_argument("--native-run",required=True)
        else:
            p.add_argument("--run",required=True)
            p.add_argument("--condition",choices=("O","S"),required=True)
            p.add_argument("--common",type=Path,required=True)
            p.add_argument("--common-sha256",required=True)
        if action == "publish":
            p.add_argument("--fit",type=Path,required=True)
            p.add_argument("--fit-sha256",required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    # fit() owns its exclusive destination and retains partial per-step rows on failure.
    if args.action == "train":
        require(not args.out.exists(),"output directory already exists")
        try:
            return train(args)
        except Exception as exc:
            if not args.out.exists():
                args.out.mkdir(parents=True,exist_ok=False)
                json_new(args.out/"failed.json",{"action":"train","error":repr(exc),"updates":0})
            raise
    args.out.mkdir(parents=True,exist_ok=False)
    try:
        return (prepare if args.action == "prepare" else publish)(args)
    except Exception as exc:
        json_new(args.out/"failed.json",{"action":args.action,"error":repr(exc)})
        raise


if __name__ == "__main__":
    main()
