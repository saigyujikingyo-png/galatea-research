"""Second-capture attribution, numerical drift, historical teacher RMS and blind publication controls."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import torch

from pilot_inputs import file_sha
from pilot_worker import same, tensor_sha
from sender_distill import fit, preflight
from sender_module import DeployedSender, RightEvent
from sender_recapture import RecapturedPanel, publication
from sender_recapture_custody import INDEX_FILE, PARAMS, capture, event_record, sha_text
from pilot_inputs import ASSETS, REV, SHARDS, TRAIN
from test_sender_distill import Fixture


def synthetic_case(f, run, p, m, *, drift=False):
    previous = f.pairs[p]
    event = previous["events"][m]
    first = f.states[event]
    old = deepcopy(previous["source_trace"][m])
    generator = torch.Generator().manual_seed(812)
    h = first.hidden.clone()
    if drift:
        h[:,0] = (h[:,0].float()+0.5).bfloat16()
    embedding = torch.randn(2,16,generator=generator).bfloat16()
    patch = torch.tensor([[0,0],[0,1]])
    digits = sha_text("digest")
    pixels = {"dtype":"torch.float32","shape":[2,12],"sha256":digits}
    n = len(h)
    old.update(last_position=n-1,last_token=21,lexical_sha256=digits,expanded_ids_sha256=digits,
               image_rows=[2,3],png_sha256=digits,rgb_sha256=digits,applied_pixels=pixels,
               patch_positions_sha256=tensor_sha(patch),projected_image_sha256=tensor_sha(embedding),embeddings_sha256=digits)
    e = {"event":event,"pair":p,"member":m,"case_file":"right-"+event+".pt",
            "input":{"history_utf8_sha256":sha_text("one synthetic history"),"png_sha256":digits,"pixel_sha256":digits},
            "old":{"physical_uid":first.uid,"wire_member":m,"tokens":n,"hidden_rows":old["hidden_rows"],
                   "hidden_sha256":old["hidden_sha256"],"source_pair_sha256":sha_text("pair")}}
    rendered = {"pair":p,"event":event,"physical_member":m,"actual_processor_tokens":n,"lexical_sha256":digits,
                "expanded_ids_sha256":digits,"rendered_sha256":sha_text("synthetic right")}
    raw = {"target":previous["targets"][m],"history":"one synthetic history","event":event,
           "png_sha256":digits,"pixel_sha256":digits}
    nonce = sha_text(event)[:32]
    ext = f"{run}-source-right-{event}-{nonce}"
    uid = ext+"-12345678"
    meta = {"nonce":nonce,"kind":"right","key":event,"pair":p,"event":event,"target":raw["target"],
            "physical_uid":uid,"lexical_ids_sha256":digits,"expanded_ids_sha256":digits,"length":n,
            "last_position":n-1,"last_token":21,"image_rows":[2,3],"png_sha256":digits,"rgb_sha256":digits}
    fields = {"layer_24":h[:,0],"layer_30":h[:,1],"batch":{"uid":uid},"external_uid":ext,
              "encoded_image":embedding,"embeddings_sha256":digits,"pixels":pixels,"patch_positions":patch}
    return [e,rendered,raw,old,previous["wires"][m],{"rendered":"synthetic right","row":meta,"actual":fields},
            sha_text(uid),run,f.base,16]


class RecaptureTest(unittest.TestCase):
    def test_actual_source_only_header_requires_its_own_panel_and_prompt_ids(self):
        run = "synthetic-second"
        events, records, rows = [], [], []
        for j in range(24):
            event,pair,uid = f"{j:024x}",f"{(j//2):024x}","old-"+str(j)
            img, ids = sha_text("image"+str(j)),sha_text("token"+str(j))
            events.append({"pair":pair,"event":event,"member":j%2,"input":{"png_sha256":img,"pixel_sha256":img},
                           "old":{"physical_uid":uid,"tokens":10}})
            records.append({"pair":pair,"event":event,"member":j%2,"original_uid":uid,"kind":"right","original_tokens":10,
                            "rendered_tokens":10,"png_sha256":img,"pixel_sha256":img,"lexical_ids_sha256":ids,
                            "expanded_ids_sha256":ids})
            rows.append({"kind":"right","key":event,"physical_uid":"new-"+str(j),
                         "lexical_ids_sha256":ids,"expanded_ids_sha256":ids})
        doc = {"inputs_sha256":TRAIN,"revision":REV,"status":"COMPLETE","backend":"vllm-modelopt","role":"source",
               "run":run,"capture_parameters_sha256":PARAMS,"actual_event_requests":24,"weight_updates":0,
               "stage":"returned","input_records":records,"rows":rows,
               "verified_model_files":ASSETS|SHARDS|{"model.safetensors.index.json":INDEX_FILE},
               "worker":{"model_class":"Gemma4ForConditionalGeneration","packed_methods":["synthetic"],"global_sites":[6,12,18,24,30]}}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder/"complete.json"
            for case in ("correct","wrong_panel","cross_case","changed_ids","unfinished"):
                data = deepcopy(doc)
                if case == "wrong_panel": data["capture_parameters_sha256"] = sha_text("other panel")
                if case == "cross_case": data["input_records"].reverse()
                if case == "changed_ids": data["rows"][1]["expanded_ids_sha256"] = sha_text("other tokens")
                if case == "unfinished": data["status"] = "INCOMPLETE"
                path.write_text(json.dumps(data),encoding="utf8")
                if case == "correct":
                    checked,_ = capture(folder,file_sha(path),run,events)
                    self.assertEqual(len(checked),24)
                else:
                    with self.subTest(case=case), self.assertRaises(ValueError):
                        capture(folder,file_sha(path),run,events)

    def test_same_bytes_and_new_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Fixture(Path(tmp))
            args = synthetic_case(f,"new","p0",0)
            state,wire,row = event_record(*args)
            self.assertNotEqual(state.uid,row["old_uid"])
            self.assertEqual(state.uid,row["new_uid"])
            self.assertTrue(all(x["matches"] for x in row["layers"].values()))
            self.assertTrue(all(row["wire"]["each_slot_matches"]))
            self.assertTrue(all(row["input_checks"].values()))
            self.assertTrue(same(wire,args[4]))

    def test_input_mismatch_wrong_uid_duplicate_frame_or_corrupt_commit_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Fixture(Path(tmp))
            for what in ("uid","member","pixels","rendered","word","nonfinite","old_sha","old_wire"):
                with self.subTest(what=what):
                    a = synthetic_case(f,"new","p0",1)
                    if what == "uid": a[5]["row"]["physical_uid"] = a[3]["uid"]
                    if what == "member": a[0]["member"] = 0
                    if what == "pixels": a[5]["actual"]["patch_positions"] = torch.tensor([[0,1],[0,1]])
                    if what == "rendered": a[5]["rendered"] += "x"
                    if what == "word": a[5]["row"]["expanded_ids_sha256"] = sha_text("other")
                    if what == "nonfinite": a[5]["actual"]["layer_30"][0,0] = float("nan")
                    if what == "old_sha": a[0]["old"]["hidden_sha256"] = {"24":sha_text("bad"),"30":sha_text("bad")}
                    if what == "old_wire": a[4] = torch.zeros_like(a[4])
                    with self.assertRaises(ValueError):
                        event_record(*a)

    def test_numerical_drift_allowed_teacher_and_scale_remain_original(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = Fixture(root)
            states,wires,events = {},{},{}
            for key in f.design["pairs"]:
                for i,e in enumerate(f.pairs[key]["events"]):
                    state,w,record = event_record(*synthetic_case(f,"second",key,i,drift=True))
                    self.assertFalse(record["layers"]["24"]["matches"])
                    self.assertTrue(record["layers"]["30"]["matches"])
                    self.assertFalse(record["wire"]["matches"])
                    states[e],wires[e],events[e] = state,w,record
            common = {"native_run":"second","events":events}
            panel = RecapturedPanel(f.cache,f.raw,f.design,common,states,wires,16)
            original = f.panel()
            for condition in ("O","S"):
                mapping = panel.mapping(condition)
                self.assertEqual(mapping,original.mapping(condition))
                old_scales,_ = preflight(original,f.base,mapping)
                scales,_ = preflight(panel,f.base,mapping)
                self.assertEqual(scales,old_scales)
                for key in panel.keys:
                    a,_ = panel.target(panel.row(key),mapping[key])
                    b,_ = original.target(original.row(key),mapping[key])
                    self.assertTrue(same(a,b))
                out = root/condition
                result = fit(panel,f.original,f.parent_sha,condition,{"common_sha256":"fixture"},out)
                self.assertEqual(result["updates"],2)
                self.assertEqual(result["receiver_updates"],0)
                independent = DeployedSender.open(f.original,f.parent_sha,learned=out/"event-sender.pt",
                        learned_sha=result["export_sha256"],expected_training={"common_sha256":"fixture","condition":condition})
                for expected in result["cold_publications"]:
                    state = states[expected["event"]]
                    p = out/(state.event+".pt")
                    info = publication(independent,state,expected,p)
                    wire = torch.load(p,weights_only=True)["wire"]
                    self.assertEqual(info["new_uid"],state.uid)
                    self.assertEqual(tensor_sha(wire),expected["payload_sha256"])
                    self.assertEqual(set(torch.load(p,weights_only=True)),{"wire"})
            swapped = dict(states)
            es = f.pairs["p0"]["events"]
            swapped[es[0]] = states[es[1]]
            with self.assertRaises(ValueError):
                RecapturedPanel(f.cache,f.raw,f.design,common,swapped,wires,16)


if __name__ == "__main__":
    unittest.main()
